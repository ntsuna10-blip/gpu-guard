import os, subprocess, sys, unittest
from pathlib import Path
from tempfile import TemporaryDirectory

class GuardSmoke(unittest.TestCase):
    def test_standalone(self):
        cmd = [sys.executable, "-m", "gpu_guard"]
        with TemporaryDirectory() as tmp:
            env = dict(os.environ, LOCALAPPDATA=tmp)
            def run(*args):
                return subprocess.run(cmd + list(args), env=env, capture_output=True, text=True, timeout=20)
            status = run("status")
            self.assertEqual(status.returncode, 0, status.stderr)
            self.assertIn("vram_free_mib", status.stdout)
            base = ("run", "--vram-mib", "1", "--ram-mib", "1")
            timeout = run(*base, "--run-timeout", "1", "--", sys.executable, "-c", "import time; time.sleep(10)")
            self.assertEqual(timeout.returncode, 124, timeout.stderr)
            marker = Path(tmp) / "worker-ok"
            result = run(*base, "--wait", "0", "--", sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).touch()")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(marker.exists())
    def test_queue(self):
        cmd = [sys.executable, "-m", "gpu_guard", "run", "--vram-mib", "1", "--ram-mib", "1"]
        with TemporaryDirectory() as tmp:
            env = dict(os.environ, LOCALAPPDATA=tmp)
            ready = Path(tmp) / "ready"
            done = Path(tmp) / "done"
            code = f"from pathlib import Path; import time; Path({str(ready)!r}).touch(); time.sleep(4); Path({str(done)!r}).touch()"
            with subprocess.Popen(cmd + ["--", sys.executable, "-c", code], env=env) as first:
                import time
                deadline = time.monotonic() + 10
                while not ready.exists() and first.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(ready.exists())
                second = subprocess.run(cmd + ["--wait", "0", "--", sys.executable, "-c", "raise SystemExit(9)"], env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(second.returncode, 75, second.stderr)
                self.assertEqual(first.wait(timeout=10), 0)
                self.assertTrue(done.exists())
                after = subprocess.run(cmd + ["--wait", "0", "--", sys.executable, "-c", "raise SystemExit(9)"], env=env, timeout=10)
                self.assertEqual(after.returncode, 9)
