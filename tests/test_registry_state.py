import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from voice_input import models, state


class RegistryStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.registry = root / "models.json"
        self.bak = root / "models.json.bak"
        self.model_dir = root / "models"
        self.model_dir.mkdir()
        self.state_dir = root / "state"
        self.state_dir.mkdir()
        self.state_file = self.state_dir / "state.json"
        for p in (patch.object(models, "MODEL_REGISTRY_FILE", self.registry),
                  patch.object(models, "MODELS_DIR", self.model_dir),
                  patch.object(models, "ensure_dirs"),
                  patch.object(state, "STATE_FILE", self.state_file),
                  patch.object(state, "STATE_DIR", self.state_dir),
                  patch.object(state, "ensure_dirs")):
            p.start()
            self.addCleanup(p.stop)

    # --- corrupt registry handling -------------------------------------

    def test_corrupt_registry_moves_to_bak_and_starts_empty(self):
        self.registry.write_text("{ this is not json", encoding="utf-8")
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(models.all_models(), {})
        self.assertIn(".bak", out.getvalue())
        self.assertEqual(self.bak.read_text(encoding="utf-8"), "{ this is not json")
        # Legacy migration still ran and rewrote a fresh empty registry.
        raw = json.loads(self.registry.read_text(encoding="utf-8"))
        self.assertEqual(raw["custom"], {})
        self.assertTrue(raw["legacy_catalog_migrated"])

    def test_invalid_utf8_registry_also_moves_to_bak(self):
        self.registry.write_bytes(b"\xff\xfe\x00 broken bytes")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(models.all_models(), {})
        self.assertTrue(self.bak.exists())
        self.assertEqual(models.all_models(), {})

    def test_existing_bak_is_overwritten(self):
        self.bak.write_text("old backup", encoding="utf-8")
        self.registry.write_text("not json", encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            models.all_models()
        self.assertEqual(self.bak.read_text(encoding="utf-8"), "not json")

    def test_invalid_custom_record_falls_back_to_defaults(self):
        self.registry.write_text(
            json.dumps({"custom": {"bad": {"title": "no filename"}}, "overrides": {}}),
            encoding="utf-8",
        )
        self.assertEqual(models.all_models(), {})
        self.assertFalse(self.bak.exists())

    def test_non_dict_registry_still_raises(self):
        self.registry.write_text("[1, 2]", encoding="utf-8")
        with self.assertRaises(ValueError):
            models.all_models()

    # --- concurrent registry writes ------------------------------------

    def test_concurrent_register_custom_loses_nothing(self):
        n = 10
        for run in range(3):
            barrier = threading.Barrier(n)
            errors: list[Exception] = []

            def worker(i: int):
                try:
                    barrier.wait()
                    models.register_custom(
                        f"https://example.com/run{run}/model-{i}.gguf", title=f"model {run}-{i}"
                    )
                except Exception as exc:  # noqa: BLE001 - reported below
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
            with patch.object(models, "_probe_size", return_value=0):
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
            self.assertEqual(errors, [])
            raw = models._load_registry()
            self.assertEqual(len(raw["custom"]), n * (run + 1))
        self.assertEqual(list(self.registry.parent.glob("*.json.tmp")), [])

    def test_save_registry_failure_removes_tmp_and_raises(self):
        with patch("os.replace", side_effect=OSError("boom")):
            with self.assertRaises(OSError):
                models._save_registry({"custom": {}, "overrides": {}})
        self.assertEqual(list(self.registry.parent.glob("*.json.tmp")), [])
        self.assertFalse(self.registry.exists())

    # --- concurrent state writes ----------------------------------------

    def test_concurrent_write_state_stays_valid(self):
        n = 12
        errors: list[Exception] = []

        def worker(i: int):
            try:
                for j in range(20):
                    state.write_state("processing", detail=f"thread-{i}-{j}")
                    data = json.loads(self.state_file.read_text(encoding="utf-8"))
                    self.assertIn("status", data)
            except Exception as exc:  # noqa: BLE001 - reported below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        final = json.loads(self.state_file.read_text(encoding="utf-8"))
        self.assertEqual(final["status"], "processing")
        self.assertEqual(list(self.state_dir.glob("*.json.tmp")), [])

    def test_write_state_error_semantics_unchanged(self):
        state.write_state("idle", error="boom")
        data = state.read_state()
        self.assertEqual(data["last_error"], "boom")
        first_at = data["last_error_at"]

        state.write_state("processing", detail="working")
        data = state.read_state()
        self.assertEqual(data["last_error"], "boom")
        self.assertEqual(data["last_error_at"], first_at)

        state.write_state("idle", clear_last_error=True)
        data = state.read_state()
        self.assertEqual(data["last_error"], "")
        self.assertEqual(data["last_error_at"], 0.0)


if __name__ == "__main__":
    unittest.main()
