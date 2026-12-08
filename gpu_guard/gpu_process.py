"""Keep the existing GPU guard through worker-tree exit, even if its caller dies."""
from contextlib import ExitStack, contextmanager, nullcontext
import errno
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import signal
import subprocess
import sys
from threading import Event, Lock, Thread
import time
from uuid import uuid4

from gpu_guard import gpu, headless
from gpu_guard._support import GuardError

GPUBusy = gpu.GPUQueueTimeout


def _command(role, *args):
    # A Windows venv redirector can spawn its interpreter before job assignment.
    # Register the base interpreter itself; the actual engine keeps its selected venv.
    python = sys._base_executable if os.name == "nt" else sys.executable
    root = str(Path(__file__).resolve().parents[1])
    bootstrap = f"import runpy,sys; sys.path.insert(0,{root!r}); runpy.run_module('gpu_guard.gpu_process',run_name='__main__')"
    return [python, "-B", "-c", bootstrap, role, *args]


def _line(value):
    return json.dumps(value, ensure_ascii=True).encode("ascii") + b"\n"


def _send(pipe, value):
    pipe.write(_line(value))
    pipe.flush()


def _send_reply(value):
    # A hard-stopped requester's read pipe is gone. Do not leave a buffered reply
    # that Python will try to flush again at exit.
    pending = memoryview(_line(value))
    fd = sys.stdout.fileno()
    while pending:
        try:
            pending = pending[os.write(fd, pending):]
        except OSError as exc:
            # The Windows CRT can report a closed anonymous pipe as EINVAL.
            if os.name == "nt" and exc.errno == errno.EINVAL:
                raise BrokenPipeError(errno.EPIPE, "GPU requester closed its reply pipe") from exc
            raise


def _reply(owner, on_wait=None):
    line = owner.stdout.readline()
    if not line:
        raise GuardError("GPU lease owner exited before acknowledging the request")
    reply = json.loads(line)
    while "waiting" in reply:
        waiting = reply["waiting"]
        print(waiting["detail"], file=sys.stderr, flush=True)
        if on_wait:
            on_wait(waiting)
        line = owner.stdout.readline()
        if not line:
            raise GuardError("GPU lease owner exited while queued")
        reply = json.loads(line)
    if "reason" in reply:
        raise gpu.GPUQueueTimeout(**reply)
    if "error" in reply:
        raise GuardError(reply["error"])
    return reply


def _kill_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


class _LeaseProcess(subprocess.Popen):
    _stop_tree = None

    def register_tree(self, lease):
        self._tree_lock = lease._lock
        if os.name == "nt":
            from gpu_guard._win_job import ProcessJob
            # Nest within the lease job while the launcher is still gated.
            # On requester death the outer job must pin live members before killing them.
            job = lease._worker_resources.enter_context(ProcessJob(kill_on_close=False))
            job.assign(self.pid)
            self._stop_tree = job.stop
        else:
            self._stop_tree = lambda: _kill_group(self.pid)
        lease._worker_resources.callback(setattr, self, "_stop_tree", None)

    def __exit__(self, exc_type, exc, traceback):
        if isinstance(exc, subprocess.TimeoutExpired):
            with self._tree_lock:
                if self._stop_tree is not None:
                    # A communicate() reader may hold a pipe lock until the last writer exits.
                    self._stop_tree()
        return super().__exit__(exc_type, exc, traceback)


class Lease:
    def __init__(self, owner, metrics):
        self.owner, self.metrics = owner, metrics
        self._lock = Lock()
        self.children = []
        self._worker_resources = ExitStack()

    def popen(self, argv, **options):
        """Register the launch gate in the job before allowing the engine to execute."""
        if isinstance(argv, (bytes, str)) or options.get("shell") or "executable" in options:
            raise ValueError("GPU worker launch requires an argv sequence")
        argv = list(map(os.fsdecode, argv))
        cwd = os.path.abspath(options.pop("cwd", None) or os.curdir)
        env = options.pop("env", None)
        with self._lock, _launch_gate() as (reader, writer):
            if self.owner.stdin.closed:
                raise GuardError("GPU lease has ended")
            fd = reader.fileno()
            if os.name == "nt":
                import msvcrt
                handle = msvcrt.get_osfhandle(fd)
                os.set_handle_inheritable(handle, True)
                startup = options.pop("startupinfo", None)
                startup = startup.copy() if startup else subprocess.STARTUPINFO()
                attrs = dict(startup.lpAttributeList or {})
                attrs["handle_list"] = [*attrs.get("handle_list", ()), handle]
                startup.lpAttributeList = attrs
                options["startupinfo"] = startup
            else:
                handle = fd
                options["pass_fds"] = (*options.get("pass_fds", ()), fd)
                options["start_new_session"] = True
            # The bootstrap uses this checkout. The engine gets its requested cwd/environment.
            proc = _LeaseProcess(_command("launch", str(handle)), cwd=Path(__file__).resolve().parents[1],
                                 **(headless.options() | options))
            self.children.append(proc)
            try:
                _send(self.owner.stdin, proc.pid)
                _reply(self.owner)
                proc.register_tree(self)
                _send(writer, [argv, cwd, env])
            except BaseException:
                writer.close()
                proc.wait()
                raise
            return proc


@contextmanager
def _launch_gate():
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb") as reader, os.fdopen(write_fd, "wb") as writer:
        yield reader, writer


@contextmanager
def _session(path, engine, limits, timeout, *, on_wait=None):
    command = _command("supervise", path, engine, json.dumps(limits), str(timeout), str(os.getpid()))
    with subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, **headless.options()) as owner:
        try:
            initial = _reply(owner, on_wait)
            if os.name == "nt":
                from gpu_guard._win_job import recover_on_owner_exit
                recovery = recover_on_owner_exit(owner, path, initial.pop("job_name"), engine)
            else:
                recovery = nullcontext()
            lease = Lease(owner, initial)
            acknowledged = False
            try:
                with recovery:
                    try:
                        yield lease
                    finally:
                        with lease._lock, lease._worker_resources:
                            owner.stdin.close()  # EOF also triggers cleanup on abrupt exit.
                            lease.metrics.update(_reply(owner))
                            acknowledged = True
            finally:
                if acknowledged or os.name == "nt":
                    for child in lease.children:
                        child.wait()
        finally:
            owner.stdin.close()
            owner.wait()


@contextmanager
def _engine_lease(engine, *, timeout=gpu.PATIENT, vram_mib=None, ram_mib=None, metrics=None, on_wait=None):
    """Wait for the host guard and measured headroom. Release after the worker tree exits."""
    limits = [vram_mib, ram_mib]
    if any(type(n) is not int or n < 1 for n in limits):
        raise ValueError("RAM and VRAM requirements must be positive MiB")
    if timeout != gpu.PATIENT and (not math.isfinite(timeout) or timeout < 0):
        raise ValueError("GPU queue timeout must be finite and nonnegative")
    root = Path(os.environ['LOCALAPPDATA']) / 'GPU Guard'
    root.mkdir(parents=True, exist_ok=True)
    path = str(root / 'device-0.guard')
    lease = None
    try:
        with _session(path, engine, limits, timeout, on_wait=on_wait) as lease:
            yield lease
    except gpu.GPUQueueTimeout as exc:
        if metrics is not None:
            if exc.owner is None:
                metrics.pop("owner", None)
            metrics.update(engine=engine, **exc.as_record())
        raise
    finally:
        if metrics is not None and lease is not None:
            metrics.update(lease.metrics)


def _read_caller(commands, stopped):
    try:
        with os.fdopen(sys.stdin.fileno(), "rb", closefd=False) as pipe:
            for line in pipe:
                commands.put(json.loads(line))
    finally:
        stopped.set()
        commands.put(None)


def _update_peak(metrics, sample):
    for name in ("vram", "ram"):
        key = f"peak_{name}_mib"
        metrics[key] = max(metrics.get(key, 0), sample[f"{name}_used_mib"])


def _record_sample(metrics):
    try:
        _update_peak(metrics, gpu.memory_sample())
    except (OSError, ValueError, subprocess.SubprocessError, KeyError) as exc:
        metrics["sampling_error"] = str(exc)


def _serve(guard_path, engine, limits, timeout, caller_pid):
    stopped, commands = Event(), Queue()
    Thread(target=_read_caller, args=(commands, stopped), daemon=True).start()
    if os.name == "nt":
        from gpu_guard._win_job import watch_parent
        Thread(target=watch_parent, args=(caller_pid, stopped), daemon=True).start()
    def waiting(detail):
        _send_reply({"waiting": detail})

    metrics = {"engine": engine, "guard_pid": os.getpid(), "requester_pid": caller_pid}
    with gpu.admit(guard_path, engine, limits, timeout, stopped, waiting,
                   requester_pid=caller_pid, metrics=metrics) as (wait_s, sample):
        admitted_at = time.monotonic()
        metrics.update({"wait_s": round(wait_s, 3), "scope": "device-0 and host used memory",
                        "initial_vram_mib": sample["vram_used_mib"], "initial_ram_mib": sample["ram_used_mib"],
                        "required_vram_mib": limits[0], "required_ram_mib": limits[1]})
        _update_peak(metrics, sample)
        groups = []
        if os.name == "nt":
            from gpu_guard._win_job import ProcessJob
            job_context = ProcessJob(f"Local\\ClapperboardGPU-{uuid4().hex}")
        else:
            job_context = nullcontext()
        with job_context as job:
            try:
                _send_reply(metrics | ({"job_name": job.name} if job is not None else {}))
                next_sample = time.monotonic() + 0.5
                while not stopped.is_set():
                    if time.monotonic() >= next_sample:
                        _record_sample(metrics)
                        next_sample = time.monotonic() + 0.5
                    try:
                        command = commands.get(timeout=max(0, next_sample - time.monotonic()))
                    except Empty:
                        continue
                    if command is None:
                        break
                    pid = command
                    if job is not None:
                        job.assign(pid)
                    else:
                        if os.getpgid(pid) != pid:
                            raise GuardError("GPU worker needs its own process group")
                        groups.append(pid)
                    _send_reply({"registered": pid})
            finally:
                if job is not None:
                    job.stop()
                for group in groups:
                    _kill_group(group)
        try:
            final = gpu.memory_sample()
            _update_peak(metrics, final)
            metrics.update(final_vram_mib=final["vram_used_mib"], final_ram_mib=final["ram_used_mib"])
        except (OSError, ValueError, subprocess.SubprocessError, KeyError) as exc:
            metrics["sampling_error"] = str(exc)
        metrics["gpu_seconds"] = round(time.monotonic() - admitted_at, 3)
        metrics["gpu_seconds_basis"] = "exclusive lease occupancy"
        metrics["elapsed_seconds"] = round(wait_s + metrics["gpu_seconds"], 3)
    _send_reply(metrics)


def _launch(handle):
    if os.name == "nt":
        import msvcrt
        handle = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    with os.fdopen(handle, "rb") as gate:
        line = gate.readline()
    if not line:
        return 1
    argv, cwd, env = json.loads(line)
    os.chdir(cwd)
    if os.name == "nt":
        return subprocess.call(argv, env=env, stdin=sys.stdin or subprocess.DEVNULL,
                               stdout=sys.stdout or subprocess.DEVNULL, stderr=sys.stderr or subprocess.DEVNULL,
                               **headless.options())
    os.execvpe(argv[0], argv, os.environ if env is None else env)


def _supervise(args):
    try:
        _serve(args[0], args[1], json.loads(args[2]), float(args[3]), int(args[4]))
    except gpu.GPUQueueTimeout as exc:
        _send_reply(exc.as_record())
    except BrokenPipeError:
        raise
    except Exception as exc:
        _send_reply({"error": str(exc)})


if __name__ == "__main__":
    role, *args = sys.argv[1:]
    if role == "launch":
        raise SystemExit(_launch(int(args[0])))
    if role != "supervise":
        raise SystemExit("Invalid managed GPU process role")
    try:
        _supervise(args)
    except BrokenPipeError:
        pass
