import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from voice_input import cli, models, services
from voice_input.config import Config


class CmdConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.config_file = root / "config.toml"
        for p in (patch("voice_input.config.CONFIG_FILE", self.config_file),
                  patch("voice_input.config.ensure_dirs"),
                  patch.object(services, "restart")):
            p.start()
            self.addCleanup(p.stop)

    def set_key(self, key, value, *extra):
        args = cli.build_parser().parse_args(["config", "set", key, value, *extra])
        out = io.StringIO()
        with redirect_stdout(out):
            cli.cmd_config(args)
        return out.getvalue()

    # --- key names ------------------------------------------------------

    def test_method_name_is_rejected_as_key(self):
        # hasattr(cfg, "save") is True, but save is a method, not a field.
        for key in ("save", "load"):
            with self.subTest(key=key):
                with self.assertRaises(SystemExit) as ctx:
                    self.set_key(key, "x")
                self.assertIn("Unknown config key", str(ctx.exception))

    def test_unknown_key_is_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            self.set_key("no_such_key", "1")
        self.assertIn("Unknown config key: no_such_key", str(ctx.exception))

    def test_field_keys_are_accepted(self):
        self.set_key("language", "en")
        self.assertEqual(Config.load().language, "en")

    # --- boolean parsing -------------------------------------------------

    def test_bool_checked_before_int(self):
        # bool is a subclass of int: "0" must become False, not 0.
        self.set_key("append_space", "0")
        self.assertIs(Config.load().append_space, False)
        self.set_key("append_space", "1")
        self.assertIs(Config.load().append_space, True)

    def test_bool_alias_values(self):
        cases = {
            "true": True, "TRUE": True, "yes": True, "on": True, "1": True,
            "false": False, "False": False, "no": False, "off": False, "0": False,
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.set_key("tray_visible", value)
                self.assertIs(Config.load().tray_visible, expected)

    def test_invalid_bool_is_rejected(self):
        for value in ("maybe", "", "2", "tru"):
            with self.subTest(value=value):
                with self.assertRaises(SystemExit) as ctx:
                    self.set_key("append_space", value)
                self.assertIn("Invalid boolean", str(ctx.exception))

    # --- threads bounds ---------------------------------------------------

    def test_threads_zero_is_rejected(self):
        with patch("os.cpu_count", return_value=8):
            with self.assertRaises(SystemExit) as ctx:
                self.set_key("threads", "0")
        message = str(ctx.exception)
        self.assertIn("threads", message)
        self.assertIn("1", message)
        self.assertIn("64", message)

    def test_threads_above_upper_bound_is_rejected(self):
        with patch("os.cpu_count", return_value=8):
            with self.assertRaises(SystemExit) as ctx:
                self.set_key("threads", "9999")
        self.assertIn("64", str(ctx.exception))
        # Boundary itself is accepted.
        self.set_key("threads", "64")
        self.assertEqual(Config.load().threads, 64)
        with self.assertRaises(SystemExit):
            self.set_key("threads", "65")

    def test_threads_valid_value_is_accepted(self):
        with patch("os.cpu_count", return_value=8):
            self.set_key("threads", "4")
        self.assertEqual(Config.load().threads, 4)

    def test_threads_upper_bound_follows_cpu_count(self):
        with patch("os.cpu_count", return_value=128):
            self.set_key("threads", "100")
            self.assertEqual(Config.load().threads, 100)
            with self.assertRaises(SystemExit):
                self.set_key("threads", "129")

    # --- other types keep working ------------------------------------------

    def test_int_and_float_keys(self):
        self.set_key("asr_port", "19090")
        self.assertEqual(Config.load().asr_port, 19090)
        self.set_key("paste_delay", "0.5")
        self.assertEqual(Config.load().paste_delay, 0.5)

    def test_invalid_int_is_rejected(self):
        with self.assertRaises(SystemExit) as ctx:
            self.set_key("asr_port", "abc")
        self.assertIn("Invalid integer", str(ctx.exception))


class CmdModelConfigureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.registry = root / "models.json"
        self.model_dir = root / "models"
        self.model_dir.mkdir()
        self.config_file = root / "config.toml"
        self.mid = "custom-test-abc123"
        for p in (patch.object(models, "MODEL_REGISTRY_FILE", self.registry),
                  patch.object(models, "MODELS_DIR", self.model_dir),
                  patch.object(models, "ensure_dirs"),
                  patch("voice_input.config.CONFIG_FILE", self.config_file),
                  patch("voice_input.config.ensure_dirs"),
                  patch.object(services, "active", return_value=True),
                  patch.object(services, "restart")):
            p.start()
            self.addCleanup(p.stop)
        self.registry.write_text(json.dumps({
            "custom": {self.mid: {
                "title": "Test",
                "filename": self.mid + "-m.gguf",
                "url": "https://example.com/m.gguf",
                "approx_size": "~10 MB",
                "size_bytes": 0,
            }},
            "overrides": {},
        }), encoding="utf-8")

    def configure(self):
        args = cli.build_parser().parse_args(
            ["model", "configure", self.mid, "--backend", "qwen3", "--extra-args=--flag"]
        )
        out = io.StringIO()
        with redirect_stdout(out):
            cli.cmd_model(args)
        return out.getvalue()

    def test_restarts_only_when_selected_and_service_active(self):
        Config(model=self.mid).save()
        out = self.configure()
        self.assertIn("Updated", out)
        services.restart.assert_called_once()

    def test_no_restart_when_service_inactive(self):
        Config(model=self.mid).save()
        services.active.return_value = False
        self.configure()
        services.restart.assert_not_called()

    def test_no_restart_when_model_not_selected(self):
        Config(model="").save()
        self.configure()
        services.restart.assert_not_called()

    def test_no_restart_when_selected_model_is_other(self):
        other = "custom-other-xyz789"
        self.registry.write_text(json.dumps({
            "custom": {
                self.mid: {"title": "Test", "filename": self.mid + "-m.gguf",
                           "url": "https://example.com/m.gguf", "approx_size": "~10 MB", "size_bytes": 0},
                other: {"title": "Other", "filename": other + "-m.gguf",
                        "url": "https://example.com/o.gguf", "approx_size": "~10 MB", "size_bytes": 0},
            },
            "overrides": {},
        }), encoding="utf-8")
        Config(model=other).save()
        self.configure()
        services.restart.assert_not_called()


if __name__ == "__main__":
    unittest.main()
