import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from voice_input import models, services, cli
from voice_input.config import Config


class ModelSelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.registry = root / "models.json"
        self.model_dir = root / "models"
        self.model_dir.mkdir()
        for p in (patch.object(models, "MODEL_REGISTRY_FILE", self.registry),
                  patch.object(models, "MODELS_DIR", self.model_dir),
                  patch.object(models, "ensure_dirs"),
                  patch("voice_input.config.CONFIG_FILE", root / "config.toml"),
                  patch("voice_input.config.ensure_dirs")):
            p.start()
            self.addCleanup(p.stop)

    def test_fresh_install(self):
        self.assertEqual(Config.load().model, "")
        self.assertEqual(models.all_models(), {})
        self.assertFalse(services.ready())

    def test_migration_preserves_installed_and_overrides(self):
        mid = "qwen3-asr-0.6b-q4k"
        path = self.model_dir / models._LEGACY_MODELS[mid].filename
        with path.open("wb") as out:
            out.truncate(2 * 1024 * 1024)
        self.registry.write_text(json.dumps({"custom": {}, "overrides": {mid: {"extra_args": "--test"}}}))
        cfg = Config(model=mid)
        cfg.save()
        self.assertEqual(Config.load().model, mid)
        self.assertEqual(set(models.all_models()), {mid})
        self.assertEqual(models.info(mid).extra_args, "--test")
        models.unregister_custom(mid)
        self.assertEqual(models.all_models(), {})
        self.assertTrue(path.exists())

    def test_missing_old_default_is_not_selected(self):
        Config(model="qwen3-asr-1.7b-q4k").save()
        self.assertEqual(Config.load().model, "")

    def test_no_model_no_service_start(self):
        with patch.object(services, "run_systemctl") as ctl:
            with self.assertRaises(RuntimeError):
                services.start()
            ctl.assert_not_called()


if __name__ == "__main__":
    unittest.main()
