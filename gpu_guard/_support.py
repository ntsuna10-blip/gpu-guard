import os

class GuardError(RuntimeError):
    pass

def _lock_guard(guard) -> None:
    if os.name == "nt":
        import msvcrt

        guard.seek(0)
        msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
