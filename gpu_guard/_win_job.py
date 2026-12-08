"""Windows job object used by the GPU lease owner."""
import ctypes as c
from ctypes import wintypes as w
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from pathlib import Path
import os
import msvcrt
from threading import Thread
import time


class _Limits(c.Structure):
    _fields_ = [("process_time", c.c_int64), ("job_time", c.c_int64), ("flags", w.DWORD),
                ("min_working_set", c.c_size_t), ("max_working_set", c.c_size_t),
                ("process_limit", w.DWORD), ("affinity", c.c_size_t),
                ("priority", w.DWORD), ("scheduling", w.DWORD)]


class _ExtendedLimits(c.Structure):
    _fields_ = [("basic", _Limits), ("io", c.c_uint64 * 6), ("memory", c.c_size_t * 4)]


class _Accounting(c.Structure):
    _fields_ = [("times", c.c_int64 * 4), ("page_faults", w.DWORD), ("total_processes", w.DWORD),
                ("active_processes", w.DWORD), ("terminated_processes", w.DWORD)]


kernel = c.WinDLL("kernel32", use_last_error=True)


def _api(name, result, *arguments):
    function = getattr(kernel, name)
    function.restype = result
    function.argtypes = arguments
    return function


_create = _api("CreateJobObjectW", w.HANDLE, c.c_void_p, w.LPCWSTR)
_open_job = _api("OpenJobObjectW", w.HANDLE, w.DWORD, w.BOOL, w.LPCWSTR)
_set = _api("SetInformationJobObject", w.BOOL, w.HANDLE, c.c_int, c.c_void_p, w.DWORD)
_query = _api("QueryInformationJobObject", w.BOOL, w.HANDLE, c.c_int, c.c_void_p, w.DWORD, c.c_void_p)
_open = _api("OpenProcess", w.HANDLE, w.DWORD, w.BOOL, w.DWORD)
_image_name = _api("QueryFullProcessImageNameW", w.BOOL, w.HANDLE, w.DWORD, w.LPWSTR, c.POINTER(w.DWORD))
_times = _api("GetProcessTimes", w.BOOL, w.HANDLE, *(c.POINTER(w.FILETIME),) * 4)
_assign = _api("AssignProcessToJobObject", w.BOOL, w.HANDLE, w.HANDLE)
_terminate = _api("TerminateJobObject", w.BOOL, w.HANDLE, w.UINT)
_close = _api("CloseHandle", w.BOOL, w.HANDLE)
_wait = _api("WaitForSingleObject", w.DWORD, w.HANDLE, w.DWORD)
_in_job = _api("IsProcessInJob", w.BOOL, w.HANDLE, w.HANDLE, c.POINTER(w.BOOL))


class _Overlapped(c.Structure):
    _fields_ = [("internal", c.c_size_t), ("internal_high", c.c_size_t),
                ("offset", w.DWORD), ("offset_high", w.DWORD), ("event", w.HANDLE)]


_lock_file = _api("LockFileEx", w.BOOL, w.HANDLE, w.DWORD, w.DWORD, w.DWORD, w.DWORD, c.POINTER(_Overlapped))


def guard_processes(guard):
    """Return the PIDs with open handles to this guard, including recovery handles."""
    # FileProcessIdsUsingFileInformation (47) returns a count and pointer-sized PIDs.
    class ProcessIds(c.Structure):
        _fields_ = [("count", w.ULONG), ("pids", c.c_size_t * 1)]

    query = c.WinDLL("ntdll").NtQueryInformationFile
    query.argtypes = [w.HANDLE, c.c_void_p, c.c_void_p, w.ULONG, c.c_int]
    query.restype = c.c_long
    status = (c.c_size_t * 2)()
    size = 256
    while size <= 65536:
        buf = c.create_string_buffer(size)
        result = query(msvcrt.get_osfhandle(guard.fileno()), status, buf, size, 47)
        if result == 0:
            count = ProcessIds.from_buffer(buf).count
            return set((c.c_size_t * count).from_buffer(buf, ProcessIds.pids.offset))
        if result & 0xffffffff not in (0xc0000004, 0x80000005, 0xc0000023):
            break
        size *= 2
    return set()


def process_instance(pid):
    process = _open(0x101000, False, pid)  # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
    if not process:
        return None
    try:
        times = [w.FILETIME() for _ in range(4)]
        if _wait(process, 0) == 0x102 and _times(process, *(c.byref(t) for t in times)):
            return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
    finally:
        _close(process)
    return None


def process_image_name(pid):
    process = _open(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not process:
        raise c.WinError(c.get_last_error())
    try:
        size = w.DWORD(32768)
        image = c.create_unicode_buffer(size.value)
        if not _image_name(process, 0, image, c.byref(size)):
            raise c.WinError(c.get_last_error())
        return Path(image.value).name
    finally:
        _close(process)


def lock_publication(gate):
    # A prefix of PID+1 bytes is an exclusive mutex whose owner can be
    # identified from the kernel even before it has executed another instruction.
    gate.seek(0)
    msvcrt.locking(gate.fileno(), msvcrt.LK_NBLCK, os.getpid() + 1)


def owns_publication(gate, pid):
    def locked(offset):
        gate.seek(offset)
        try:
            msvcrt.locking(gate.fileno(), msvcrt.LK_NBLCK, 1)
        except PermissionError:
            return True
        gate.seek(offset)
        msvcrt.locking(gate.fileno(), msvcrt.LK_UNLCK, 1)
        return False

    return locked(pid) and not locked(pid + 1)


def publication_pid(gate):
    for pid in guard_processes(gate) - {os.getpid()}:
        if owns_publication(gate, pid):
            return pid
    return None  # The transaction finished during the observation.


def _share_guard(guard, length=1):
    # Shared locks on byte zero exclude every legacy exclusive GPU guard.
    if not _lock_file(msvcrt.get_osfhandle(guard.fileno()), 1, 0, length, 0, c.byref(_Overlapped())):
        raise c.WinError(c.get_last_error())


def reserve_guard(guard):
    from gpu_guard.gpu import stamp_reservation

    # Reserve both bytes in the same syscall. Raw owners hold only byte zero;
    # a surviving requester can still join the supervisor's shared lock.
    guard.seek(0)
    stamp = stamp_reservation(guard)
    msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 2)
    guard.seek(0)
    msvcrt.locking(guard.fileno(), msvcrt.LK_UNLCK, 2)
    _share_guard(guard, length=2)
    return stamp


def native_reservation(guard, *, recovery=False):
    # With the publication journal held by the identified claimant, a lock
    # on both bytes distinguishes its reservation from a raw byte-zero guard.
    def reserved(offset):
        guard.seek(offset)
        try:
            msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
        except PermissionError:
            return True
        guard.seek(offset)
        msvcrt.locking(guard.fileno(), msvcrt.LK_UNLCK, 1)
        return False

    if recovery:
        if reserved(1) or not reserved(0):
            return False
        # The recovery handle shares byte zero. A raw exclusive lock denies a read.
        guard.seek(0)
        try:
            guard.read(1)
        except PermissionError:
            return False
        return True
    return reserved(1) and reserved(0)


@contextmanager
def recover_on_owner_exit(owner, path, job_name, engine):
    from gpu_guard.gpu import _publication, prepare_owner, publish_owner, release_owner, stamp_reservation

    # The requester and supervisor hold the same job and lock byte. Whichever
    # survives a hard stop drains the job before releasing its share.
    with ProcessJob(job_name, existing=True) as job, ExitStack() as held:
        guard = held.enter_context(open(path, "a+b"))
        with _publication(path), prepare_owner(path, engine, os.getpid(), recovery=True) as claim:
            claim["reservation_at"] = stamp_reservation(guard)
            _share_guard(guard)
            recovery = held.enter_context(publish_owner(path, claim, recovery=True))
        drained = Future()

        def drain():
            try:
                owner.wait()
                job.stop()
                release_owner(path, held, recovery)
            except BaseException as exc:
                drained.set_exception(exc)
            else:
                drained.set_result(None)

        Thread(target=drain, name="GPU job recovery", daemon=True).start()
        try:
            yield
        finally:
            owner.stdin.close()
            drained.result()


def watch_parent(pid, stopped):
    # The process handle refers to this process instance even if its PID is reused.
    parent = _open(0x100000, False, pid)  # SYNCHRONIZE
    if not parent:
        stopped.set()
        return
    try:
        while not stopped.is_set():
            if _wait(parent, 250) != 0x102:  # WAIT_TIMEOUT
                stopped.set()
                return
    finally:
        _close(parent)


class ProcessJob:
    def __init__(self, name=None, *, existing=False, kill_on_close=True):
        self.name = name
        self.existing = existing
        self._close_flag = 0x2000 if kill_on_close else 0  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE

    def __enter__(self):
        # SET_ATTRIBUTES | QUERY | TERMINATE for the requester's recovery handle.
        self.handle = _open_job(0xE, False, self.name) if self.existing else _create(None, self.name)
        if not self.handle:
            raise c.WinError(c.get_last_error())
        if self.existing or not self._close_flag:
            return self
        limits = _ExtendedLimits()
        limits.basic.flags = self._close_flag
        if not _set(self.handle, 9, c.byref(limits), c.sizeof(limits)):
            error = c.WinError(c.get_last_error())
            _close(self.handle)
            raise error
        return self

    def __exit__(self, *exc):
        _close(self.handle)

    def assign(self, pid):
        process = _open(0x101, False, pid)  # PROCESS_SET_QUOTA | PROCESS_TERMINATE
        if not process:
            raise c.WinError(c.get_last_error())
        try:
            if not _assign(self.handle, process):
                raise c.WinError(c.get_last_error())
        finally:
            _close(process)

    def _members(self):
        capacity = 16
        while True:
            class ProcessIds(c.Structure):
                _fields_ = [("assigned", w.DWORD), ("count", w.DWORD), ("ids", c.c_size_t * capacity)]
            members = ProcessIds()
            if _query(self.handle, 3, c.byref(members), c.sizeof(members), None):
                return members.ids[:members.count]
            if c.get_last_error() != 234:  # ERROR_MORE_DATA
                raise c.WinError(c.get_last_error())
            capacity = max(2 * capacity, members.assigned)

    def stop(self):
        # Stop forks, then pin each process instance. Accounting may reach zero
        # before the process handles signal that teardown has completed.
        limits = _ExtendedLimits()
        limits.basic.flags = self._close_flag | 0x8  # JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        limits.basic.process_limit = 1
        if not _set(self.handle, 9, c.byref(limits), c.sizeof(limits)):
            raise c.WinError(c.get_last_error())
        handles = []
        try:
            for pid in self._members():
                process = _open(0x101000, False, pid)  # SYNCHRONIZE | QUERY_LIMITED_INFORMATION
                if not process:
                    if c.get_last_error() == 87:  # Already exited.
                        continue
                    raise c.WinError(c.get_last_error())
                handles.append(process)
                member = w.BOOL()
                if not _in_job(process, self.handle, c.byref(member)):
                    raise c.WinError(c.get_last_error())
                if not member.value:  # PID has already been reused.
                    _close(handles.pop())
            self._terminate_all()
            for process in handles:
                if _wait(process, 0xFFFFFFFF) != 0:
                    raise c.WinError(c.get_last_error())
        finally:
            for process in handles:
                _close(process)

    def _terminate_all(self):
        if not _terminate(self.handle, 1):
            raise c.WinError(c.get_last_error())
        info = _Accounting()
        while True:
            if not _query(self.handle, 1, c.byref(info), c.sizeof(info), None):
                raise c.WinError(c.get_last_error())
            if not info.active_processes:
                return
            time.sleep(0.02)
