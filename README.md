# GPU Guard

One-job-at-a-time GPU admission for cooperating Windows processes. Uses local
NVIDIA telemetry and Windows Job Objects; no daemon, service, driver changes,
or runtime Python packages. Not a VRAM quota: other applications can bypass
the lease. The guard is per Windows user and uses NVIDIA device index 0.

Install from the release wheel with Python 3.11+:

    py -m pip install .\lin_gpu_guard-0.1.0-py3-none-any.whl

Check free memory and run a trusted executable with explicit RAM and VRAM
requirements (MiB). Set thresholds for the actual workload.

    gpu-guard status
    gpu-guard run --vram-mib 4096 --ram-mib 8192 --wait 300 --run-timeout 900 -- your-program.exe arg1

Exit codes: 75 for admission timeout, 124 when the managed worker exceeds
its deadline, 130 for an interrupted CLI, otherwise the worker exit code
(or 1 for a guard error). Never use this to terminate unrelated GPU apps.
Always wrap workloads with the same GPU Guard installation to arbitrate
them. Sending jobs to an independently started server does not enter the
queue; reserve its lifetime or leave it unmanaged, never run both modes as
if they share a lock. The tool does not reset a GPU or unload someone else's
models. Tests are Windows-only; see tests/test_smoke.py.

GPL-3.0-only. Derived from Clapperboard by Lin Hong-Da and its contributors;
see PROVENANCE.md and the retained notices.
