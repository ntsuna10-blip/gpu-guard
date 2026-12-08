"""Admission and measurements for the existing local GPU guard (MiB, device 0)."""
from contextlib import ExitStack, contextmanager
import ctypes
from datetime import datetime, timezone
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from gpu_guard import headless
from gpu_guard._support import GuardError, _lock_guard

DEFAULT_WAIT = 900
# Default admission: wait as long as a live process holds the guard (a normal queue);
# only waits for memory or telemetry are bounded by DEFAULT_WAIT.
PATIENT = -1.0


class GPUQueueTimeout(GuardError):
    def __init__(self, reason, detail, wait_s, owner=None):
        self.owner = owner
        self.reason, self.detail, self.wait_s = reason, detail, wait_s
        super().__init__(f"GPU lease is {detail}; queue timed out after {wait_s:.3f}s ({reason})")

    def as_record(self):
        record = {"reason": self.reason, "detail": self.detail, "wait_s": self.wait_s}
        if self.owner is not None:
            record["owner"] = self.owner
        return record


def device_fingerprint():
    """Identify the driver and visible device ordering without starting CUDA."""
    try:
        report = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,driver_version",
                                 "--format=csv,noheader,nounits"], check=True, capture_output=True,
                                encoding="ascii", timeout=3, **headless.options())
        rows = [tuple(value.strip() for value in line.split(",")) for line in report.stdout.splitlines()]
        if not rows or not all(len(row) == 3 and row[0].isdigit() and row[1].startswith("GPU-")
                               and row[2][:1].isdigit() for row in rows):
            return None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return {"devices": sorted(rows), "visibility": [os.getenv(name) for name in
            ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")]}


# Bytes 0 and 1 fence the worker tree. Each holder writes only its own slot.
_OWNER_SIZE = 4096
_PRIMARY = 2
_RECOVERY = _PRIMARY + _OWNER_SIZE
_CLAIM = _RECOVERY + _OWNER_SIZE
_CONTENDED = {errno.EACCES, errno.EAGAIN, errno.EDEADLK}


def _write_owner(info, offset, owner):
    data = json.dumps(owner, ensure_ascii=False).encode("utf-8") + b"\n"
    if len(data) > _OWNER_SIZE:
        raise ValueError("GPU owner record exceeds its lock-file slot")
    info.seek(offset)
    info.write(data.ljust(_OWNER_SIZE))


@contextmanager
def _owner_slot(path, offset, owner):
    with Path(path).open("r+b", buffering=0) as info:
        _write_owner(info, offset, owner)
        try:
            yield lambda: _write_owner(info, offset, owner)
        finally:
            info.seek(offset)
            info.write(b" " * _OWNER_SIZE)


def _owner_identity(engine, requester_pid):
    pid = os.getpid()
    return {"guard_pid": pid, "engine": engine, "requester_pid": requester_pid,
            "pid": pid, "process_name": Path(sys.executable).name, "process_instance": _process_instance(pid)}


def stamp_reservation(guard):
    # Publish the UTC of the nonblocking native request before issuing it.
    # Readers only promote this intent after verifying the kernel reservation.
    with Path(guard.name).open("r+b", buffering=0) as info:
        info.seek(_CLAIM)
        data = info.read(_OWNER_SIZE).split(b"\n", 1)[0].strip(b" \0")
        claim = json.loads(data) if data else None
        stamp = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        if claim and claim["pid"] == os.getpid():
            _write_owner(info, _CLAIM, claim | {"reservation_at": stamp})
        return stamp


def _held_owner(claim):
    return {key: value for key, value in claim.items() if key not in ("claim_started_at", "reservation_at")} | {
        "state": "held", "acquired_at": claim["reservation_at"]}


@contextmanager
def prepare_owner(path, engine, requester_pid, *, recovery=False):
    claim = _owner_identity(engine, requester_pid) | {
        "state": "acquiring", "acquired_at": None,
        "claim_started_at": datetime.now(timezone.utc).isoformat(timespec="microseconds")}
    if recovery:
        claim["role"] = "recovery"
    with _owner_slot(path, _CLAIM, claim) as refresh:
        image = _process_name(claim["pid"])
        if image and image != claim["process_name"]:
            claim["process_name"] = image
            refresh()
        yield claim


@contextmanager
def publish_owner(path, claim, *, recovery=False):
    owner = _held_owner(claim)
    with _owner_slot(path, _RECOVERY if recovery else _PRIMARY, owner):
        yield owner


def release_owner(path, held, owner):
    # Preserve the original acquisition receipt until the last native handle
    # for this owner has closed. Other processes may observe a stalled handoff.
    with _publication(path), _owner_slot(path, _CLAIM, owner | {"state": "releasing"}):
        held.close()


def _guard_pids(guard):
    if os.name == "nt":
        from gpu_guard._win_job import guard_processes
        return guard_processes(guard) - {os.getpid()}
    stat = os.fstat(guard.fileno())
    key = f"{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}:{stat.st_ino}"
    return {int(fields[4]) for line in Path("/proc/locks").read_text().splitlines()
            if len(fields := line.split()) > 5 and fields[5] == key}


def _process_instance(pid):
    if os.name == "nt":
        from gpu_guard._win_job import process_instance
        return process_instance(pid)
    try:
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
        return None if fields[0] == b"Z" else int(fields[19])
    except (OSError, IndexError, ValueError):
        return None


def _process_name(pid):
    try:
        if os.name == "nt":
            from gpu_guard._win_job import process_image_name
            return process_image_name(pid)
        return Path(os.readlink(f"/proc/{pid}/exe")).name
    except OSError:
        return None


@contextmanager
def _publication(path, *, observing=None):
    """Serialize kernel lock changes with their receipt, including release.

    The short journal mutex carries no resource lease. A stopped publisher is
    observable without waiting for it, and process death releases the mutex.
    """
    if os.name == "nt":
        from gpu_guard._win_job import lock_publication, owns_publication, publication_pid
    else:
        lock_publication = _lock_guard

        def publication_pid(gate):
            return next(iter(_guard_pids(gate)), None)

        def owns_publication(gate, pid):
            return publication_pid(gate) == pid

    until = time.monotonic() + 0.05
    observation_deadline = until + 0.25
    with Path(str(path) + ".publication").open("a+b", buffering=0) as gate:
        while True:
            try:
                lock_publication(gate)
            except OSError as exc:
                if exc.errno not in _CONTENDED:
                    raise
                if observing is not None:
                    active = _busy_owner(observing, registered_only=True)
                    if active is not None:
                        yield active
                        return
                if observing is not None and time.monotonic() >= until:
                    pid = publication_pid(gate)
                    if pid:
                        snapshot = _busy_owner(observing, pid)
                        if snapshot.get("state") == "acquiring":
                            # A wave of short transactions can span the observation
                            # budget. Only report a transition still in progress.
                            time.sleep(0.005)
                            if not owns_publication(gate, pid) and time.monotonic() < observation_deadline:
                                continue
                        yield snapshot
                        return
                    if time.monotonic() >= observation_deadline:
                        latest = _busy_owner(observing)
                        if latest.get("acquired_at"):
                            yield latest
                            return
                        raise GuardError("Cannot identify the GPU ownership transaction in the kernel") from exc
                time.sleep(0.001)
            else:
                yield None
                return


def _busy_owner(guard, publisher=None, *, registered_only=False):
    legacy = []
    claiming = None
    for offset in (_CLAIM, _PRIMARY, _RECOVERY):
        try:
            guard.seek(offset)
            record = json.loads(guard.read(_OWNER_SIZE).split(b"\n", 1)[0])
            pid = record["guard_pid"]
            if offset == _CLAIM and record.get("state") != "releasing" and pid != publisher:
                continue
            if record.get("process_instance"):
                if _process_instance(pid) == record["process_instance"]:
                    if record.get("state") == "acquiring":
                        claiming = record
                    else:
                        return record
            else:
                legacy.append(record)
        except (OSError, KeyError, ValueError, TypeError):
            continue
    if claiming and claiming.get("reservation_at"):
        if os.name == "nt":
            from gpu_guard._win_job import native_reservation
            reserved = native_reservation(guard, recovery=claiming.get("role") == "recovery")
        else:
            reserved = claiming["pid"] in _guard_pids(guard)
        if reserved:
            return _held_owner(claiming)
    if claiming or registered_only:
        return claiming
    try:
        pids = _guard_pids(guard)
    except OSError:
        pids = set()
    for record in legacy:
        pid = record["guard_pid"]
        if pid in pids:
            return record | {"pid": pid, "process_name": record.get("process_name") or _process_name(pid),
                             "acquired_at": record.get("acquired_at")}
    if publisher:
        return {"state": "acquiring", "pid": publisher, "process_name": _process_name(publisher),
                "acquired_at": None}
    # The OS can identify openers of an unmanaged file lock, but does not
    # retain the time they acquired it. Never assign a stale lease timestamp.
    pid = next(iter(pids)) if len(pids) == 1 else None
    return {"pid": pid, "process_name": _process_name(pid) if pid else None,
            "acquired_at": None, "open_pids": sorted(pids)}


def _busy_detail(owner):
    label = owner.get("engine", "unregistered")
    if owner.get("state") in ("acquiring", "releasing"):
        label = owner["state"] + (" " + owner["engine"] if "engine" in owner else "")
    fields = [f"holder {label}", f"PID {owner['pid'] or 'unavailable'}",
              f"process {owner['process_name'] or 'unavailable'}",
              f"acquired_at {owner['acquired_at'] or 'unavailable'}"]
    if owner.get("requester_pid"):
        fields.append(f"requester PID {owner['requester_pid']}")
    if owner.get("open_pids") and not owner["pid"]:
        fields.append("guard open by PID " + ", ".join(map(str, owner["open_pids"])))
    return "busy (" + ", ".join(fields) + ")"


def memory_sample():
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                (name, ctypes.c_uint64) for name in (
                    "total", "available", "total_page", "available_page", "total_virtual",
                    "available_virtual", "available_extended")]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError()
        ram_total, ram_free = status.total >> 20, status.available >> 20
    else:
        rows = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        ram_total, ram_free = (int(rows[k].split()[0]) // 1024 for k in ("MemTotal", "MemAvailable"))
    report = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.free,memory.used",
                             "--format=csv,noheader,nounits"], check=True, capture_output=True,
                            encoding="ascii", timeout=3, **headless.options())
    free, used = map(int, report.stdout.strip().split(","))
    return {"vram_free_mib": free, "vram_used_mib": used,
            "ram_free_mib": ram_free, "ram_used_mib": ram_total - ram_free}


@contextmanager
def _reservation(path, engine, requester_pid):
    if os.name == "nt":
        from gpu_guard._win_job import reserve_guard
    else:
        def reserve_guard(guard):
            stamp = stamp_reservation(guard)
            _lock_guard(guard)
            return stamp
    with ExitStack() as held:
        guard = held.enter_context(Path(path).open("a+b", buffering=0))
        with _publication(path, observing=guard) as busy:
            if busy is None:
                with prepare_owner(path, engine, requester_pid) as claim:
                    try:
                        claim["reservation_at"] = reserve_guard(guard)
                    except OSError as exc:
                        if exc.errno not in _CONTENDED:
                            raise
                        busy = _busy_owner(guard)
                        held.close()
                    else:
                        holder = held.enter_context(publish_owner(path, claim))
                        busy = None
        if busy is not None:
            yield None, busy
            return
        try:
            yield holder, None
        finally:
            release_owner(path, held, holder)


@contextmanager
def admit(path, engine, limits, timeout, stopped, on_wait=None, *, requester_pid=None, metrics=None):
    start = time.monotonic()
    previous = None
    patient = timeout == PATIENT
    budget, blocked, last = (DEFAULT_WAIT if patient else timeout), 0.0, start
    while not stopped.is_set():
        with _reservation(path, engine, requester_pid or os.getpid()) as (holder, owner):
            if owner is not None:
                reason, detail = "busy", _busy_detail(owner)
            else:
                try:
                    sample = memory_sample()
                except (OSError, ValueError, subprocess.SubprocessError, KeyError) as exc:
                    reason, detail = "probe", f"waiting for memory telemetry ({exc})"
                else:
                    for name, need in zip(("vram", "ram"), limits):
                        free = sample[f"{name}_free_mib"]
                        if free < need:
                            reason = name
                            detail = f"waiting for {name.upper()} ({free} MiB free, {need} MiB required)"
                            break
                    else:
                        if metrics is not None:
                            metrics["owner"] = holder
                        yield time.monotonic() - start, sample
                        return
        now = time.monotonic()
        elapsed = now - start
        if not (patient and reason == "busy"):  # a live lease holder is a normal queue, not a failure
            blocked += now - last
        last = now
        state = (reason, detail if reason == "busy" else None)
        if previous != state:
            if on_wait:
                event = {"reason": reason, "detail": detail, "wait_s": round(elapsed, 3)}
                if owner is not None:
                    event["owner"] = owner
                on_wait(event)
            previous = state
        if (blocked if patient else elapsed) >= budget:
            raise GPUQueueTimeout(reason, detail, elapsed, owner)
        stopped.wait(0.5 if patient else min(0.5, budget - elapsed))
    raise BrokenPipeError("Lease requester exited")
