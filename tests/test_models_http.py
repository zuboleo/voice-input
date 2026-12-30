import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from voice_input import __version__, models


def _header(req, name):
    """Case-insensitive header lookup on a urllib Request."""
    for key, value in req.headers.items():
        if key.lower() == name:
            return value
    return None


class RegistryTestCase(unittest.TestCase):
    """Shared temp registry/models dir wiring for the models tests."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.registry = root / "models.json"
        self.model_dir = root / "models"
        self.model_dir.mkdir()
        for p in (patch.object(models, "MODEL_REGISTRY_FILE", self.registry),
                  patch.object(models, "MODELS_DIR", self.model_dir),
                  patch.object(models, "ensure_dirs")):
            p.start()
            self.addCleanup(p.stop)

    def seed(self, mid, filename):
        raw = {
            "custom": {mid: {
                "title": mid,
                "filename": filename,
                "url": "https://example.com/m.gguf",
                "approx_size": "~1 MB",
                "size_bytes": 0,
            }},
            "overrides": {},
            "legacy_catalog_migrated": True,
        }
        self.registry.write_text(json.dumps(raw), encoding="utf-8")


class UserAgentTests(RegistryTestCase):
    def test_probe_size_sends_package_user_agent(self):
        captured = {}

        class FakeResp:
            headers = {"content-length": "123"}

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def fake_urlopen(req, timeout=None):
            captured["req"] = req
            return FakeResp()

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            size = models._probe_size("https://example.com/model.gguf")
        self.assertEqual(size, 123)
        self.assertEqual(_header(captured["req"], "user-agent"), f"voice-input/{__version__}")

    def test_discover_hf_files_sends_package_user_agent(self):
        captured = {}

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return json.dumps({"siblings": [{"rfilename": "m-q4_k.gguf"}]}).encode()

        def fake_urlopen(req, timeout=None):
            captured["req"] = req
            return FakeResp()

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            files = models.discover_hf_files("owner", "repo")
        self.assertEqual(files, ["m-q4_k.gguf"])
        self.assertEqual(_header(captured["req"], "user-agent"), f"voice-input/{__version__}")

    def test_no_hardcoded_version_left_in_source(self):
        source = Path(models.__file__).read_text(encoding="utf-8")
        self.assertNotIn("voice-input/0.9.7", source)
        self.assertIn("voice-input/{__version__}", source)


class MinModelBytesTests(RegistryTestCase):
    def test_constant_value(self):
        self.assertEqual(models.MIN_MODEL_BYTES, 1024 * 1024)

    def test_installed_boundary(self):
        mid, fname = "custom-boundary", "custom-boundary-m.gguf"
        self.seed(mid, fname)
        p = self.model_dir / fname
        p.write_bytes(b"\0" * models.MIN_MODEL_BYTES)
        self.assertFalse(models.installed(mid))
        p.write_bytes(b"\0" * (models.MIN_MODEL_BYTES + 1))
        self.assertTrue(models.installed(mid))

    def test_legacy_migration_boundary(self):
        mid = "qwen3-asr-0.6b-q4k"
        fname = models._LEGACY_MODELS[mid].filename
        p = self.model_dir / fname

        def fresh_registry():
            self.registry.write_text(json.dumps({"custom": {}, "overrides": {}}), encoding="utf-8")

        # Exactly MIN_MODEL_BYTES: not migrated.
        p.write_bytes(b"\0" * models.MIN_MODEL_BYTES)
        fresh_registry()
        with redirect_stdout(io.StringIO()):
            self.assertNotIn(mid, models.all_models())
        # One byte more: migrated. Reset the registry because the first load
        # already marked the legacy catalog as migrated.
        p.write_bytes(b"\0" * (models.MIN_MODEL_BYTES + 1))
        fresh_registry()
        with redirect_stdout(io.StringIO()):
            self.assertIn(mid, models.all_models())


class RemoveTests(RegistryTestCase):
    def test_remove_prints_fact(self):
        mid, fname = "custom-rm", "custom-rm-m.gguf"
        self.seed(mid, fname)
        p = self.model_dir / fname
        p.write_bytes(b"\0" * 10)

        out = io.StringIO()
        with redirect_stdout(out):
            models.remove(mid)
        text = out.getvalue()
        self.assertIn("Removed:", text)
        self.assertIn(str(p), text)
        self.assertFalse(p.exists())

        out = io.StringIO()
        with redirect_stdout(out):
            models.remove(mid)
        text = out.getvalue()
        self.assertIn("Nothing to remove", text)
        self.assertIn(str(p), text)
        self.assertNotIn("Removed:", text)

    def test_remove_missing_file_prints_nothing_to_remove(self):
        mid, fname = "custom-absent", "custom-absent-m.gguf"
        self.seed(mid, fname)
        out = io.StringIO()
        with redirect_stdout(out):
            models.remove(mid)
        self.assertIn("Nothing to remove", out.getvalue())


if __name__ == "__main__":
    unittest.main()
