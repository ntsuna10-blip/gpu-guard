import subprocess
import sys

def options(*, group: bool = False) -> dict:
    if sys.platform == "win32":
        # A detached console program can allocate a visible console for its children.
        flags = subprocess.CREATE_NO_WINDOW
        if group:
            flags |= subprocess.CREATE_NEW_PROCESS_GROUP
        return {"creationflags": flags}
    return {"start_new_session": True} if group else {}
