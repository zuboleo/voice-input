import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from voice_input import asr_server, runtime


class _RuntimeTestCase(unittest.TestCase):
    """Common sandbox: temp RUNTIME_DIR + isolated config file."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.runtime_dir = root / "runtime"
        self.runtime_dir.mkdir()
        self.config_file = root / "config.toml"
        for p in (patch.object(runtime, "RUNTIME_DIR", self.runtime_dir),
                  patch("voice_input.config.CONFIG_FILE", self.config_file),
                  patch("voice_input.config.ensure_dirs")):
            p.start()
            self.addCleanup(p.stop)

    def make_fake_binary(self) -> Path:
        exe = self.runtime_dir / "crispasr-cli"
        exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        exe.chmod(0o755)
        return exe


class LidBuildBestEffortTests(_RuntimeTestCase):
    """FIX-PLAN 2.2: crispasr-lid failure must not abort install()."""

    def test_missing_lid_target_keeps_install_successful(self):
        fake_bin = self.make_fake_binary()
        calls: list[list[str]] = []

        def fake_run(cmd, cwd=None, *, log_path=None, env=None):
            cmds = [str(x) for x in cmd]
            calls.append(cmds)
            if "crispasr-lid" in cmds:
                raise RuntimeError("CUDA/runtime build failed: exit code 1")

        binary_calls = {"n": 0}

        def fake_binary(backend):
            binary_calls["n"] += 1
            # First call is the installed() probe; later calls find the binary.
            return None if binary_calls["n"] == 1 else fake_bin

        out = io.StringIO()
        with patch.object(runtime, "ensure_source"), \
             patch.object(runtime, "_run", side_effect=fake_run), \
             patch.object(runtime, "binary", side_effect=fake_binary):
            with contextlib.redirect_stdout(out):
                result = runtime.install("cpu")

        self.assertEqual(result, fake_bin)
        text = out.getvalue()
        self.assertIn("Warning", text)
        self.assertIn("crispasr-lid", text)
        # The main CLI target was still built; only the LID step failed.
        self.assertTrue(any("crispasr-cli" in c for c in calls), calls)
        self.assertTrue(any("crispasr-lid" in c for c in calls), calls)
        log = (self.runtime_dir / "build-cpu.log").read_text(encoding="utf-8")
        self.assertIn("crispasr-lid build failed", log)


class CudaCapabilityOnceTests(_RuntimeTestCase):
    """FIX-PLAN 2.2: _cuda_compute_capability() runs exactly once per install()."""

    def test_capability_probed_once_and_reused(self):
        fake_bin = self.make_fake_binary()
        calls: list[list[str]] = []
        capability_calls = {"n": 0}

        def fake_run(cmd, cwd=None, *, log_path=None, env=None):
            calls.append([str(x) for x in cmd])

        def fake_capability():
            capability_calls["n"] += 1
            return "NVIDIA GeForce RTX 5090", "120a-real"

        def fake_which(name):
            return "/usr/local/cuda/bin/nvcc" if name == "nvcc" else None

        binary_calls = {"n": 0}

        def fake_binary(backend):
            binary_calls["n"] += 1
            # Calls 1-2 are the installed() probe and the stale-tree check;
            # the final lookup must find the freshly built binary.
            return None if binary_calls["n"] < 3 else fake_bin

        with patch.object(runtime, "ensure_source"), \
             patch.object(runtime, "_run", side_effect=fake_run), \
             patch.object(runtime, "binary", side_effect=fake_binary), \
             patch.object(runtime, "cuda_build_valid", return_value=False), \
             patch.object(runtime, "_cuda_compute_capability", side_effect=fake_capability), \
             patch.object(runtime, "_cuda_host_compiler", return_value=("/usr/bin/g++", None)), \
             patch.object(runtime, "_compiled_backends", return_value={"cpu", "cuda"}), \
             patch.object(runtime.shutil, "which", side_effect=fake_which):
            result = runtime.install("cuda")

        self.assertEqual(result, fake_bin)
        self.assertEqual(capability_calls["n"], 1)
        cmake_args = next(c for c in calls if c[0] == "cmake" and "-S" in c)
        self.assertEqual(cmake_args.count("-DCMAKE_CUDA_ARCHITECTURES=120a-real"), 1)
        log = (self.runtime_dir / "build-cuda.log").read_text(encoding="utf-8")
        self.assertEqual(log.count("gpu: NVIDIA GeForce RTX 5090"), 1)
        self.assertEqual(log.count("cmake cuda architecture: 120a-real"), 1)


class AsrServerMainTests(unittest.TestCase):
    """FIX-PLAN 2.6: no SystemExit / restart loop on missing runtime or execv failure."""

    def make_cfg(self):
        return SimpleNamespace(model="whisper-large-v3", backend="cpu",
                               asr_port=18080, threads=4)

    def run_main(self, *, exe, execv=None):
        meta = SimpleNamespace(backend="auto", extra_args=None)
        out = io.StringIO()
        with patch.object(asr_server, "Config") as cfg_cls, \
             patch.object(asr_server, "model_info", return_value=meta), \
             patch.object(asr_server, "path_for", return_value=Path("/tmp/model.gguf")), \
             patch.object(asr_server, "model_installed", return_value=True), \
             patch.object(asr_server, "binary", return_value=exe):
            cfg_cls.load.return_value = self.make_cfg()
            target = patch.object(asr_server.os, "execv",
                                  side_effect=execv) if execv else contextlib.nullcontext()
            with target:
                with contextlib.redirect_stdout(out):
                    rc = asr_server.main()
        return rc, out.getvalue()

    def test_missing_runtime_returns_zero_without_system_exit(self):
        rc, text = self.run_main(exe=None)
        self.assertEqual(rc, 0)
        self.assertIn("Runtime is not installed", text)

    def test_execv_oserror_returns_zero_with_message(self):
        rc, text = self.run_main(exe=Path("/usr/bin/crispasr-cli"),
                                 execv=OSError(8, "Exec format error"))
        self.assertEqual(rc, 0)
        self.assertIn("Exec format error", text)


if __name__ == "__main__":
    unittest.main()
