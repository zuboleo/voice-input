import itertools
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gi.repository import GLib

from voice_input import gui, models, services
from voice_input.config import Config


def pump_main_context(deadline_s: float = 0.2) -> None:
    """Run pending GLib sources (idle_add callbacks) until none remain or timeout."""
    ctx = GLib.main_context_default()
    end = time.monotonic() + deadline_s
    while ctx.pending() and time.monotonic() < end:
        ctx.iteration(False)


class GuiHelperTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.registry = root / "models.json"
        self.model_dir = root / "models"
        self.model_dir.mkdir()
        self._model_counter = itertools.count(1)
        for p in (patch.object(models, "MODEL_REGISTRY_FILE", self.registry),
                  patch.object(models, "MODELS_DIR", self.model_dir),
                  patch.object(gui, "MODELS_DIR", self.model_dir),
                  patch.object(models, "ensure_dirs"),
                  patch.object(models, "_probe_size", return_value=0),
                  patch("voice_input.config.CONFIG_FILE", root / "config.toml"),
                  patch("voice_input.config.ensure_dirs")):
            p.start()
            self.addCleanup(p.stop)

    def make_window(self):
        # Swallow the idle_add(refresh) queued by __init__ so each test drives
        # refresh() explicitly and deterministically.
        try:
            with patch.object(gui.GLib, "idle_add", return_value=0):
                app = gui.App()
                win = gui.Window(app)
        except Exception as exc:  # no display / broken GTK stack
            self.skipTest(f"GTK unavailable: {exc}")
        return win

    def register_model(self, installed_file: bool = False) -> models.ModelInfo:
        n = next(self._model_counter)
        m = models.register_custom(
            f"https://example.com/models/model-{n}-{uuid.uuid4().hex[:8]}.gguf",
            title=f"Test model {n}",
        )
        if installed_file:
            (self.model_dir / m.filename).write_bytes(b"\0" * (2 * 1024 * 1024))
        return m

    # --- one registry read per refresh ----------------------------------

    def test_reload_model_stores_reads_registry_once(self):
        win = self.make_window()
        first = self.register_model(installed_file=True)
        second = self.register_model(installed_file=True)
        third = self.register_model(installed_file=False)
        original = models._load_registry
        calls = []

        def counting_load():
            calls.append(1)
            return original()

        with patch.object(models, "_load_registry", side_effect=counting_load):
            win.reload_model_stores()
        # The old code re-read models.json per model (model_installed/path_for)
        # plus once per selection callback; now it is exactly one read.
        self.assertEqual(len(calls), 1)
        self.assertEqual(win.installed_model_ids, [first.id, second.id])
        self.assertEqual(win.available_model_ids, [third.id])

    def test_refresh_does_not_recall_selection_callbacks(self):
        win = self.make_window()
        m = self.register_model(installed_file=True)
        cfg = Config.load()
        cfg.model = m.id
        cfg.save()
        win._runtime_cache["cpu"] = (time.monotonic(), True)
        counts = {"installed": 0, "available": 0}
        orig_installed = win.on_installed_model_selection
        orig_available = win.on_available_model_selection

        def installed_cb(*a, **k):
            counts["installed"] += 1
            return orig_installed(*a, **k)

        def available_cb(*a, **k):
            counts["available"] += 1
            return orig_available(*a, **k)

        win.on_installed_model_selection = installed_cb
        win.on_available_model_selection = available_cb
        try:
            with patch.object(services, "active", return_value=False):
                win.refresh()
        finally:
            del win.on_installed_model_selection
            del win.on_available_model_selection
        # Each callback fires once (from reload_model_stores), not twice
        # (reload_model_stores + end of refresh).
        self.assertEqual(counts, {"installed": 1, "available": 1})

    def test_run_async_done_refreshes_once(self):
        win = self.make_window()
        win._runtime_cache["cpu"] = (time.monotonic(), True)
        refreshes = []
        reloads = []
        orig_refresh = win.refresh
        orig_reload = win.reload_model_stores

        def refresh():
            refreshes.append(1)
            return orig_refresh()

        def reload_model_stores(*a, **k):
            reloads.append(1)
            return orig_reload(*a, **k)

        win.refresh = refresh
        win.reload_model_stores = reload_model_stores
        with patch.object(gui.subprocess, "run",
                          return_value=SimpleNamespace(returncode=0, stdout="ok")), \
             patch.object(services, "active", return_value=False):
            win.run_async(["restart"], "done")
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not refreshes:
                pump_main_context(0.2)
                time.sleep(0.01)
        # The done callback collapsed reload_model_stores+refresh into one
        # refresh(); the only store reload happens inside refresh itself.
        self.assertEqual(len(refreshes), 1)
        self.assertEqual(len(reloads), 1)

    # --- runtime cache off the GTK thread --------------------------------

    def test_runtime_cache_miss_checks_in_background(self):
        win = self.make_window()
        m = self.register_model(installed_file=True)
        cfg = Config.load()
        cfg.model = m.id
        cfg.save()
        calls = []
        started = threading.Event()
        release = threading.Event()

        def fake_runtime(backend):
            calls.append((backend, threading.get_ident()))
            started.set()
            release.wait(5)  # hold the probe so the test can observe the thread
            return True

        with patch.object(gui, "runtime_installed", side_effect=fake_runtime), \
             patch.object(services, "active", return_value=False):
            win.refresh()
            # A synchronous call would have blocked refresh inside the probe;
            # instead the background thread started and refresh returned.
            self.assertTrue(started.wait(2), "background runtime check did not start")
            self.assertIn("Checking", win.current_state_row.get_subtitle())
            self.assertIn("Checking", win.backend_state_row.get_subtitle())
            release.set()
            # Wait for the worker thread and its idle_add callback.
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and "cpu" not in win._runtime_cache:
                pump_main_context(0.2)
                time.sleep(0.01)
        self.assertEqual([b for b, _ in calls], ["cpu"])
        self.assertNotIn(threading.get_ident(), [t for _, t in calls],
                         "runtime_installed must not run on the GTK thread")
        self.assertEqual(win._runtime_cache["cpu"][1], True)
        # Labels were refreshed after the background check landed.
        self.assertNotIn("Checking", win.backend_state_row.get_subtitle())
        self.assertIn("CPU", win.current_state_row.get_subtitle())

    def test_runtime_cache_hit_does_not_probe(self):
        win = self.make_window()
        m = self.register_model(installed_file=True)
        cfg = Config.load()
        cfg.model = m.id
        cfg.save()
        win._runtime_cache["cpu"] = (time.monotonic(), True)
        with patch.object(gui, "runtime_installed",
                          side_effect=AssertionError("must not probe on cache hit")), \
             patch.object(services, "active", return_value=False):
            win.refresh()
        self.assertIn("CPU", win.current_state_row.get_subtitle())
        self.assertIn("Runtime ready", win.backend_state_row.get_subtitle())

    # --- model_info insurance ---------------------------------------------

    def test_vanished_model_does_not_crash_callbacks(self):
        win = self.make_window()
        m = self.register_model(installed_file=True)
        avail = self.register_model(installed_file=False)
        win.reload_model_stores()
        self.assertEqual(win.selected_installed_id(), m.id)
        self.assertEqual(win.selected_available_id(), avail.id)
        win._registry_models = {}  # force the model_info fallback path
        captured = []
        win.run_async = lambda args, success: captured.append((list(args), success))
        with patch.object(gui, "model_info", side_effect=ValueError("Unknown model")):
            win.on_installed_model_selection()
            win.on_available_model_selection()
            win.on_model_use()
            win.on_model_remove()
        # Vanished entries take the "no model" branches instead of raising.
        self.assertEqual(win.installed_action_row.get_subtitle(), "No models installed")
        self.assertEqual(win.available_action_row.get_subtitle(), "Nothing left to download")
        # Toast messages fall back to the raw model id.
        self.assertEqual(captured[0], (["model", "use", m.id, "--no-download"], f"Using {m.id}"))
        self.assertEqual(captured[1], (["model", "remove", m.id], f"Removed {m.id}"))

    # --- switch rollback while busy ----------------------------------------

    def test_switches_revert_when_busy(self):
        win = self.make_window()
        captured = []
        win.run_async = lambda args, success: captured.append((list(args), success))
        with patch.object(services, "active", return_value=False):
            win.busy = True
            win.service_row.set_active(True)
            self.assertFalse(win.service_row.get_active())
            win.tray_row.set_active(True)
            self.assertFalse(win.tray_row.get_active())
            win.busy = False
            win.service_row.set_active(True)
            self.assertTrue(win.service_row.get_active())
        self.assertEqual(captured[-1][0], ["start"])


class PureHelperTests(unittest.TestCase):
    """Чистые хелперы gui.py: без GTK-окна, без подмен, без таймеров."""

    # --- key_label -------------------------------------------------------

    def test_key_label_known_names(self):
        self.assertEqual(gui.key_label("KEY_RIGHTALT"), "Right Alt")
        self.assertEqual(gui.key_label("KEY_LEFTALT"), "Left Alt")
        self.assertEqual(gui.key_label("KEY_RIGHTCTRL"), "Right Ctrl")
        self.assertEqual(gui.key_label("KEY_LEFTSHIFT"), "Left Shift")
        self.assertEqual(gui.key_label("KEY_RIGHTMETA"), "Right Super")
        self.assertEqual(gui.key_label("KEY_SPACE"), "Space")
        self.assertEqual(gui.key_label("KEY_ENTER"), "Enter")
        self.assertEqual(gui.key_label("KEY_PAUSE"), "Pause")

    def test_key_label_function_keys_and_unknown(self):
        self.assertEqual(gui.key_label("KEY_F5"), "F5")
        self.assertEqual(gui.key_label("KEY_F12"), "F12")
        # Неизвестная клавиша: префикс снят, остальное как есть.
        self.assertEqual(gui.key_label("KEY_X"), "X")
        self.assertEqual(gui.key_label("KEY_TAB"), "Tab")

    def test_key_label_non_key_string_unchanged(self):
        self.assertEqual(gui.key_label("Ctrl"), "Ctrl")
        self.assertEqual(gui.key_label("F5"), "F5")
        self.assertEqual(gui.key_label(""), "")

    # --- quant_label -----------------------------------------------------

    def test_quant_label_known_tokens(self):
        self.assertEqual(gui.quant_label("model-q4_k.gguf"), "Q4_K")
        self.assertEqual(gui.quant_label("model-q8_0.bin"), "Q8_0")
        self.assertEqual(gui.quant_label("model-f16.gguf"), "F16")
        self.assertEqual(gui.quant_label("model-f32.gguf"), "F32")
        # Регистр не важен.
        self.assertEqual(gui.quant_label("MODEL-Q4_K.GGUF"), "Q4_K")

    def test_quant_label_unknown_is_model(self):
        self.assertEqual(gui.quant_label("model.bin"), "Model")
        self.assertEqual(gui.quant_label(""), "Model")

    # --- friendly_model_title --------------------------------------------

    def test_friendly_model_title_strips_ggml_and_suffixes(self):
        self.assertEqual(gui.friendly_model_title("ggml-whisper-large-v3-turbo"),
                         "Whisper Large-v3-Turbo")
        self.assertEqual(gui.friendly_model_title("custom-model.gguf"), "custom-model")
        self.assertEqual(gui.friendly_model_title("custom-model.bin"), "custom-model")
        self.assertEqual(gui.friendly_model_title("my-model-q4_k"), "my-model")
        self.assertEqual(gui.friendly_model_title("my_model_q8_0"), "my model")

    def test_friendly_model_title_special_cases(self):
        self.assertEqual(gui.friendly_model_title("whisper-large-v3-turbo"),
                         "Whisper Large-v3-Turbo")
        self.assertEqual(gui.friendly_model_title("large-v3-turbo"),
                         "Whisper Large-v3-Turbo")
        self.assertEqual(gui.friendly_model_title("parakeet-tdt-0.6b-v3"),
                         "Parakeet TDT 0.6B v3")
        self.assertEqual(gui.friendly_model_title("nemotron-3.5-asr-streaming-0.6b"),
                         "Nemotron 3.5 ASR 0.6B")

    def test_friendly_model_title_falls_back_to_filename_then_model(self):
        self.assertEqual(gui.friendly_model_title("", "file-name.gguf"), "file-name")
        self.assertEqual(gui.friendly_model_title("", ""), "Model")

    # --- best-of round-trip ----------------------------------------------

    def test_best_of_round_trip(self):
        for base in ("", "--foo bar", "--best-of 2 --foo", "-bo 9", "--best-of=4"):
            for value in (1, 3, 5, 8):
                args = gui._set_best_of_arg(base, value)
                self.assertEqual(gui._best_of_from_args(args), value,
                                 msg=f"base={base!r} value={value} args={args!r}")

    def test_best_of_garbage_defaults_to_five(self):
        self.assertEqual(gui._best_of_from_args(""), 5)
        self.assertEqual(gui._best_of_from_args("--best-of"), 5)
        self.assertEqual(gui._best_of_from_args("--best-of abc"), 5)
        self.assertEqual(gui._best_of_from_args("--best-of=xyz"), 5)
        # Невалидный shlex (незакрытая кавычка) тоже даёт 5.
        self.assertEqual(gui._best_of_from_args('"unclosed'), 5)

    def test_set_best_of_arg_replaces_and_appends(self):
        self.assertEqual(gui._set_best_of_arg("", 3), "--best-of 3")
        self.assertEqual(gui._set_best_of_arg("--best-of 1 --foo bar", 5),
                         "--foo bar --best-of 5")
        self.assertEqual(gui._set_best_of_arg("--best-of=2", 8), "--best-of 8")
        # Невалидный ввод не падает, а заменяется свежим аргументом.
        self.assertEqual(gui._set_best_of_arg('"unclosed', 4), "--best-of 4")

    # --- model_file_display ----------------------------------------------

    def test_model_file_display_quant_and_name(self):
        self.assertEqual(gui.model_file_display("model-q4_k.gguf"),
                         "Q4_K\nmodel-q4_k.gguf")
        self.assertEqual(gui.model_file_display("model.bin"), "Model\nmodel.bin")

    def test_model_file_display_recommended_prefix(self):
        self.assertEqual(gui.model_file_display("model-q8_0.bin", recommended=True),
                         "Q8_0 · Recommended\nmodel-q8_0.bin")

    # --- _string_item_text -----------------------------------------------

    def test_string_item_text(self):
        self.assertEqual(gui._string_item_text(None), "")
        self.assertEqual(gui._string_item_text(SimpleNamespace(get_string=lambda: "hello")),
                         "hello")
        self.assertEqual(gui._string_item_text("plain"), "plain")
        self.assertEqual(gui._string_item_text(42), "42")


if __name__ == "__main__":
    unittest.main()
