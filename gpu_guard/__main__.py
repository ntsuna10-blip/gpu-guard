"""Standalone Windows GPU lease CLI."""
import argparse
import json
import math
import subprocess
import sys

from ._support import GuardError
from .gpu import GPUQueueTimeout, memory_sample, device_fingerprint
from .gpu_process import _engine_lease


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gpu-guard")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("status", help="Read GPU and host memory")
    run = commands.add_parser("run", help="Acquire a lease and run a command")
    run.add_argument("--vram-mib", type=int, required=True)
    run.add_argument("--ram-mib", type=int, required=True)
    run.add_argument("--wait", type=float, default=900, help="Queue deadline in seconds")
    run.add_argument("--run-timeout", type=float, help="Worker deadline in seconds")
    run.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if sys.platform != "win32":
        parser.exit(1, "GPU Guard currently supports Windows only.\n")
    try:
        if args.action == "status":
            print(json.dumps({"driver": device_fingerprint(), **memory_sample()}))
            return 0
        worker = args.command[1:] if args.command[:1] == ["--"] else args.command
        if not worker or min(args.vram_mib, args.ram_mib) < 1:
            run.error("Provide a command after -- and positive memory limits")
        if not math.isfinite(args.wait) or args.wait < 0:
            run.error("--wait must be finite and nonnegative")
        if args.run_timeout is not None and (not math.isfinite(args.run_timeout) or args.run_timeout <= 0):
            run.error("--run-timeout must be finite and positive")
        with _engine_lease("cli", timeout=args.wait, vram_mib=args.vram_mib, ram_mib=args.ram_mib) as lease:
            with lease.popen(worker) as process:
                return process.wait(timeout=args.run_timeout)
    except GPUQueueTimeout as exc:
        print(str(exc), file=sys.stderr)
        return 75
    except subprocess.TimeoutExpired:
        print("GPU worker timed out; its managed process tree was stopped.", file=sys.stderr)
        return 124
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, GuardError, subprocess.SubprocessError) as exc:
        print(f"GPU Guard: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
