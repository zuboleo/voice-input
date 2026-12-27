import contextlib
import io
import os
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from voice_input.config import Config


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.config_file = root / "config.toml"
        self.bak_file = root / "config.toml.bak"
        for p in (patch("voice_input.config.CONFIG_FILE", self.config_file),
                  patch("voice_input.config.ensure_dirs")):
            p.start()
            self.addCleanup(p.stop)

    def test_roundtrip_special_characters(self):
        value = 'a\nb"c\\d\te\x01f\x7fg'
        Config(whisper_terms=value).save()
        text = self.config_file.read_text(encoding="utf-8")
        self.assertIn('\\n', text)
        self.assertIn('\\"', text)
        self.assertIn('\\\\', text)
        self.assertIn('\\t', text)
        self.assertIn('\\u0001', text)
        self.assertIn('\\u007F', text)
        self.assertEqual(Config.load().whisper_terms, value)

    def test_roundtrip_all_named_escapes(self):
        value = "\n\r\t\b\f\\\""
        Config(whisper_terms=value).save()
        self.assertEqual(Config.load().whisper_terms, value)

    def test_missing_file_creates_defaults(self):
        cfg = Config.load()
        self.assertEqual(cfg.threads, min(12, os.cpu_count() or 8))
        self.assertTrue(self.config_file.exists())
        with self.config_file.open("rb") as f:
            tomllib.load(f)

    def test_broken_toml_moves_to_bak_and_starts_defaults(self):
        broken = "не toml [[\n"
        self.config_file.write_text(broken, encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cfg = Config.load()
        self.assertEqual(cfg.threads, min(12, os.cpu_count() or 8))
        self.assertEqual(cfg.backend, "cpu")
        self.assertIn("config.toml", out.getvalue())
        self.assertEqual(self.bak_file.read_text(encoding="utf-8"), broken)
        self.assertTrue(self.config_file.exists())
        with self.config_file.open("rb") as f:
            tomllib.load(f)

    def test_broken_file_overwrites_existing_bak(self):
        self.bak_file.write_text("старый бэкап", encoding="utf-8")
        self.config_file.write_text("второй [[\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            Config.load()
        self.assertEqual(self.bak_file.read_text(encoding="utf-8"), "второй [[\n")

    def test_invalid_utf8_moves_to_bak(self):
        self.config_file.write_bytes(b"\xff\xfe\x00 not utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            cfg = Config.load()
        self.assertEqual(cfg.threads, min(12, os.cpu_count() or 8))
        self.assertEqual(self.bak_file.read_bytes(), b"\xff\xfe\x00 not utf-8")
        with self.config_file.open("rb") as f:
            tomllib.load(f)

    def test_reload_after_recovery_keeps_data(self):
        self.config_file.write_text("не toml [[\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            first = Config.load()
        self.assertTrue(self.bak_file.exists())
        second = Config.load()
        self.assertEqual(second, first)
        cfg = Config(whisper_terms="после\nвосстановления")
        cfg.save()
        self.assertEqual(Config.load().whisper_terms, "после\nвосстановления")


if __name__ == "__main__":
    unittest.main()
