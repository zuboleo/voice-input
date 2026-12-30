from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gtk, GLib, Gio, Gdk

from . import __version__
from .config import Config
from .key_capture import capture_key
from .models import all_models, info as model_info, path_for, register_custom, discover_hf_files, discover_tinyasr_files, _hf_repo_parts, _is_tinyasr_repo, format_size, is_whisper_model, MIN_MODEL_BYTES
from .runtime import installed as runtime_installed, cpu_acceleration_installed
from .paths import MODELS_DIR, APP_ID
from . import services

# runtime_installed() spawns subprocesses (up to ~12 s on CUDA), so its result
# is cached per backend and refreshed off the GTK thread.
RUNTIME_CHECK_TTL = 30.0


def cli_cmd(*args: str) -> list[str]:
    if Path("/usr/bin/voice-inputctl").exists():
        return ["/usr/bin/voice-inputctl", *args]
    if Path("/usr/bin/voice-input").exists():
        return ["/usr/bin/voice-input", *args]
    exe = shutil.which("voice-input")
    if exe:
        return [exe, *args]
    return [sys.executable, "-m", "voice_input.main", *args]


def make_action_button(label: str, icon_name: str, callback) -> tuple[Gtk.Button, Gtk.Label]:
    button = Gtk.Button(valign=Gtk.Align.CENTER)
    box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
    box.append(Gtk.Image.new_from_icon_name(icon_name))
    text = Gtk.Label(label=label)
    box.append(text)
    button.set_child(box)
    button.connect("clicked", callback)
    return button, text


def separate_header(toolbar: Adw.ToolbarView) -> None:
    try:
        toolbar.set_top_bar_style(Adw.ToolbarStyle.RAISED_BORDER)
    except (AttributeError, TypeError):
        try:
            toolbar.set_top_bar_style(Adw.ToolbarStyle.RAISED)
        except (AttributeError, TypeError):
            pass


def key_label(key: str) -> str:
    names = {
        "KEY_RIGHTALT": "Right Alt", "KEY_LEFTALT": "Left Alt",
        "KEY_RIGHTCTRL": "Right Ctrl", "KEY_LEFTCTRL": "Left Ctrl",
        "KEY_RIGHTSHIFT": "Right Shift", "KEY_LEFTSHIFT": "Left Shift",
        "KEY_RIGHTMETA": "Right Super", "KEY_LEFTMETA": "Left Super",
        "KEY_SPACE": "Space", "KEY_ENTER": "Enter", "KEY_PAUSE": "Pause",
    }
    if key in names:
        return names[key]
    if key.startswith("KEY_"):
        raw = key[4:].replace("_", " ")
        if len(raw) <= 4 and raw.startswith("F") and raw[1:].isdigit():
            return raw
        return raw.title()
    return key


def _string_item_text(item) -> str:
    if item is None:
        return ""
    getter = getattr(item, "get_string", None)
    if getter is not None:
        return getter()
    return str(item)


def _make_wrapping_factory(*, popup: bool = False) -> Gtk.SignalListItemFactory:
    """Compact selected value, detailed wrapping popup.

    The popup keeps the two-line model description so quantization/size/backend
    stay visible.  The collapsed ComboRow deliberately renders the same data on
    one line; this avoids making every preferences row double-height.
    """
    factory = Gtk.SignalListItemFactory()

    def setup(_factory, list_item):
        # Important: the selected-value widget must NOT hexpand.  When it did,
        # Adw.ComboRow gave nearly all horizontal space to the suffix and the
        # row title/subtitle collapsed into a one-character-wide column.
        label = Gtk.Label(xalign=0.0, hexpand=popup)
        label.set_selectable(False)
        label.set_wrap(popup)
        if popup:
            label.set_max_width_chars(54)
            label.set_margin_top(8)
            label.set_margin_bottom(8)
            label.set_margin_start(10)
            label.set_margin_end(10)
        else:
            label.set_single_line_mode(True)
            label.set_halign(Gtk.Align.END)
            label.set_margin_start(12)
            label.set_margin_top(4)
            label.set_margin_bottom(4)
        list_item.set_child(label)

    def bind(_factory, list_item):
        label = list_item.get_child()
        text = _string_item_text(list_item.get_item())
        if popup:
            # Expanded list: full two-line description, wrapping if necessary.
            shown = text
        else:
            # Collapsed ComboRow: deliberately compact.  Keep the friendly model
            # name plus quantization only; size/backend remain visible in popup
            # and in the details row below.  This prevents the value suffix from
            # squeezing the row title/subtitle.
            parts = [part.strip() for part in text.splitlines() if part.strip()]
            shown = parts[0] if parts else ""
            if len(parts) > 1:
                quant = parts[1].split(" · ", 1)[0].strip()
                if quant and quant.lower() != "model" and quant.lower() not in shown.lower():
                    shown += f" · {quant}"
        label.set_text(shown)
        label.set_tooltip_text(text.replace("\n", " · "))

    factory.connect("setup", setup)
    factory.connect("bind", bind)
    return factory


def use_wrapping_combo(row: Adw.ComboRow) -> None:
    # Keep references on the row; otherwise PyGObject may release the factories.
    row._voice_input_value_factory = _make_wrapping_factory(popup=False)
    row._voice_input_list_factory = _make_wrapping_factory(popup=True)
    row.set_factory(row._voice_input_value_factory)
    row.set_list_factory(row._voice_input_list_factory)


def quant_label(name: str) -> str:
    low = name.lower()
    for token, label in (
        ("q4_k", "Q4_K"), ("q5_k", "Q5_K"), ("q6_k", "Q6_K"),
        ("q8_0", "Q8_0"), ("q8", "Q8"), ("f16", "F16"), ("f32", "F32"),
    ):
        if token in low:
            return label
    return "Model"


def friendly_model_title(title: str, filename: str = "") -> str:
    """Make machine-generated custom model names pleasant without hiding identity."""
    raw = (title or filename or "Model").strip()
    low = raw.lower()
    if low.startswith("ggml-"):
        raw = raw[5:]
        low = raw.lower()
    # Custom imports often use the filename as their title. Quantization is shown
    # separately, so don't repeat it in the human-facing title.
    for suffix in (".gguf", ".bin"):
        if raw.lower().endswith(suffix):
            raw = raw[:-len(suffix)]
    import re
    raw = re.sub(r"[-._](q[2-8](?:_[0-9]|_k(?:_[msl])?)|f16|f32)$", "", raw, flags=re.I)
    low = raw.lower()
    if low in ("large-v3-turbo", "whisper-large-v3-turbo"):
        return "Whisper Large-v3-Turbo"
    if low.startswith("whisper-large-v3-turbo"):
        return "Whisper Large-v3-Turbo"
    if low.startswith("parakeet-tdt-0.6b-v3"):
        return "Parakeet TDT 0.6B v3"
    if low.startswith("nemotron-3.5-asr-streaming-0.6b"):
        return "Nemotron 3.5 ASR 0.6B"
    return raw.replace("_", " ")


def _best_of_from_args(args: str) -> int:
    import shlex
    try:
        parts = shlex.split(args or "")
    except ValueError:
        return 5
    for i, part in enumerate(parts):
        if part in ("--best-of", "-bo") and i + 1 < len(parts):
            try: return int(parts[i + 1])
            except ValueError: return 5
        if part.startswith("--best-of="):
            try: return int(part.split("=", 1)[1])
            except ValueError: return 5
    return 5


def _set_best_of_arg(args: str, value: int) -> str:
    import shlex
    try:
        parts = shlex.split(args or "")
    except ValueError:
        parts = []
    out = []
    i = 0
    while i < len(parts):
        part = parts[i]
        if part in ("--best-of", "-bo"):
            i += 2 if i + 1 < len(parts) else 1
            continue
        if part.startswith("--best-of="):
            i += 1
            continue
        out.append(part); i += 1
    out += ["--best-of", str(int(value))]
    return shlex.join(out)


def model_file_display(name: str, recommended: bool = False) -> str:
    prefix = quant_label(name)
    if recommended:
        prefix += " · Recommended"
    # Deliberately keep the complete filename on the next line. The custom
    # ComboRow factory wraps it instead of replacing the important suffix by ….
    return f"{prefix}\n{name}"



class ModelFileChooserWindow(Adw.Window):
    def __init__(self, parent: Gtk.Window, repo_label: str, files: list[str], on_choose):
        super().__init__(transient_for=parent, modal=True, title="Choose model file")
        self.set_default_size(620, 260)
        self._files = files
        self._on_choose = on_choose

        toolbar = Adw.ToolbarView()
        separate_header(toolbar)
        header = Adw.HeaderBar()
        header.set_title_widget(Adw.WindowTitle(title="Choose model file", subtitle=repo_label))
        toolbar.add_top_bar(header)

        page = Adw.PreferencesPage()
        group = Adw.PreferencesGroup(
            title="Compatible files",
            description="This repository contains several model files. Choose the quantization to import."
        )
        self.combo = Adw.ComboRow(title="Model file")
        use_wrapping_combo(self.combo)
        display_files = [model_file_display(name, recommended=(i == 0 and "q4_k" in name.lower()))
                         for i, name in enumerate(files)]
        self.combo.set_model(Gtk.StringList.new(display_files))
        # discover_hf_files() orders Q4_K first, then Q5/Q8/F16.
        self.combo.set_selected(0)
        group.add(self.combo)

        hint = Adw.ActionRow(
            title="Recommendation",
            subtitle="Q4_K is selected by default when available; choose Q8_0 for maximum quantized quality."
        )
        hint.add_prefix(Gtk.Image.new_from_icon_name("dialog-information-symbolic"))
        group.add(hint)

        action = Adw.ActionRow(title="Import selected file")
        button, _ = make_action_button("Import", "folder-download-symbolic", self._confirm)
        action.add_suffix(button)
        group.add(action)
        page.add(group)
        toolbar.set_content(page)
        self.set_content(toolbar)

    def _confirm(self, *_):
        idx = self.combo.get_selected()
        if idx < 0 or idx >= len(self._files):
            return
        selected = self._files[idx]
        self.close()
        self._on_choose(selected)


class DoctorWindow(Adw.Window):
    def __init__(self, parent: Gtk.Window, report: dict):
        super().__init__(transient_for=parent, modal=True, title="Voice Input Diagnostics")
        self.set_default_size(680, 620)
        self.report = report

        toolbar = Adw.ToolbarView()
        separate_header(toolbar)
        header = Adw.HeaderBar()
        summary = report.get("summary", {})
        errors = int(summary.get("errors", 0))
        warnings = int(summary.get("warnings", 0))
        subtitle = "All checks passed" if not errors and not warnings else f"{errors} errors · {warnings} warnings"
        header.set_title_widget(Adw.WindowTitle(title="Diagnostics", subtitle=subtitle))
        copy_btn, _copy_label = make_action_button("Copy report", "edit-copy-symbolic", self.copy_report)
        copy_btn.set_tooltip_text("Copy the full diagnostic report to the clipboard")
        header.pack_end(copy_btn)
        toolbar.add_top_bar(header)

        page = Adw.PreferencesPage()
        group = Adw.PreferencesGroup(title="Checks")
        for check in report.get("checks", []):
            status = check.get("status", "warning")
            row = Adw.ActionRow(title=str(check.get("title", "Check")), subtitle=str(check.get("detail", "")))
            icon_name = {
                "ok": "emblem-ok-symbolic",
                "warning": "dialog-warning-symbolic",
                "error": "dialog-error-symbolic",
            }.get(status, "dialog-information-symbolic")
            icon = Gtk.Image.new_from_icon_name(icon_name)
            row.add_prefix(icon)
            group.add(row)
        page.add(group)

        logs = report.get("recent_logs") or []
        if logs:
            log_group = Adw.PreferencesGroup(title="Recent warnings / errors")
            for line in logs:
                row = Adw.ActionRow(title="Journal", subtitle=str(line))
                row.set_icon_name("utilities-terminal-symbolic")
                log_group.add(row)
            page.add(log_group)

        toolbar.set_content(page)
        self.toast_overlay = Adw.ToastOverlay()
        self.toast_overlay.set_child(toolbar)
        self.set_content(self.toast_overlay)

    def report_text(self) -> str:
        lines = [f"Voice Input {self.report.get('version', '')} diagnostics"]
        for c in self.report.get("checks", []):
            lines.append(f"[{str(c.get('status','')).upper()}] {c.get('title')}: {c.get('detail')}")
        logs = self.report.get("recent_logs") or []
        if logs:
            lines.append("\nRecent warnings/errors:")
            lines.extend(logs)
        return "\n".join(lines)

    def copy_report(self, *_):
        text = self.report_text()
        copied = False
        if shutil.which("wl-copy"):
            try:
                p = subprocess.run(["wl-copy"], input=text, text=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                copied = p.returncode == 0
            except OSError:
                copied = False
        if not copied:
            display = Gdk.Display.get_default()
            if display:
                try:
                    display.get_clipboard().set_text(text)
                    copied = True
                except Exception:
                    copied = False
        toast = Adw.Toast.new("Diagnostic report copied" if copied else "Could not copy diagnostic report")
        toast.set_timeout(3 if copied else 6)
        self.toast_overlay.add_toast(toast)


class Window(Adw.ApplicationWindow):
    PAGE_TITLES = {
        "overview": "Overview",
        "recognition": "Recognition",
        "input": "Input",
        "maintenance": "Maintenance",
    }

    def __init__(self, app):
        super().__init__(application=app, title="Voice Input")
        self.set_default_size(920, 680)
        self.set_size_request(720, 560)
        self.busy = False
        self._refreshing = False
        self._model_download_id: str | None = None
        self._download_poll_id: int | None = None
        self._sidebar_rows: dict[Gtk.ListBoxRow, str] = {}
        self.installed_model_ids: list[str] = []
        self.available_model_ids: list[str] = []
        self.pending_hotkey = Config.load().hotkey
        self._hotkey_dirty = False
        # runtime_installed() cache: backend -> (monotonic stamp, result).
        self._runtime_cache: dict[str, tuple[float, bool]] = {}
        self._runtime_checking: set[str] = set()
        # Last registry snapshot from reload_model_stores, so selection
        # callbacks and refresh do not re-read models.json per model.
        self._registry_models: dict = {}
        self._registry_sizes: dict[str, int] = {}

        self.toast_overlay = Adw.ToastOverlay()
        self.split = Adw.NavigationSplitView()
        self.split.set_min_sidebar_width(190)
        self.split.set_max_sidebar_width(250)
        self.split.set_sidebar_width_fraction(0.24)

        self.sidebar_page = Adw.NavigationPage(title="Voice Input", tag="sidebar")
        self.content_page = Adw.NavigationPage(title="Overview", tag="content")
        self.split.set_sidebar(self.sidebar_page)
        self.split.set_content(self.content_page)

        self._build_sidebar()
        self._build_content()
        self.toast_overlay.set_child(self.split)
        self.set_content(self.toast_overlay)
        GLib.idle_add(self.refresh)

    # ---------- shell ----------
    def _build_sidebar(self):
        toolbar = Adw.ToolbarView(); separate_header(toolbar)
        header = Adw.HeaderBar()
        header.set_title_widget(Adw.WindowTitle(title="Voice Input", subtitle=""))
        refresh_btn = Gtk.Button(icon_name="view-refresh-symbolic", valign=Gtk.Align.CENTER)
        refresh_btn.set_tooltip_text("Refresh status"); refresh_btn.add_css_class("flat")
        refresh_btn.connect("clicked", lambda *_: self.refresh())
        header.pack_end(refresh_btn); toolbar.add_top_bar(header)

        sidebar_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL); sidebar_box.set_vexpand(True)
        self.sidebar = Gtk.ListBox(selection_mode=Gtk.SelectionMode.SINGLE)
        self.sidebar.add_css_class("navigation-sidebar")
        for attr in ("margin_top", "margin_bottom", "margin_start", "margin_end"):
            getattr(self.sidebar, f"set_{attr}")(8)
        self.sidebar.connect("row-selected", self.on_sidebar_selected)
        self._add_sidebar_item("overview", "Overview", "audio-input-microphone-symbolic")
        self._add_sidebar_item("recognition", "Recognition", "preferences-system-symbolic")
        self._add_sidebar_item("input", "Input", "input-keyboard-symbolic")
        self._add_sidebar_item("maintenance", "Maintenance", "applications-system-symbolic")
        sidebar_box.append(self.sidebar)
        spacer = Gtk.Box(); spacer.set_vexpand(True); sidebar_box.append(spacer)
        version = Gtk.Label(label=f"Voice Input {__version__}", xalign=0)
        version.add_css_class("dim-label"); version.add_css_class("caption")
        version.set_margin_start(18); version.set_margin_end(18); version.set_margin_bottom(16)
        sidebar_box.append(version)
        toolbar.set_content(sidebar_box); self.sidebar_page.set_child(toolbar)
        self.sidebar.select_row(self.sidebar.get_row_at_index(0))

    def _add_sidebar_item(self, page_id: str, label: str, icon_name: str):
        row = Gtk.ListBoxRow(); row.set_activatable(True); row.set_selectable(True)
        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        box.set_margin_top(10); box.set_margin_bottom(10); box.set_margin_start(12); box.set_margin_end(12)
        box.append(Gtk.Image.new_from_icon_name(icon_name))
        text = Gtk.Label(label=label, xalign=0); text.set_hexpand(True); box.append(text)
        row.set_child(box); self.sidebar.append(row); self._sidebar_rows[row] = page_id

    def _build_content(self):
        toolbar = Adw.ToolbarView(); separate_header(toolbar)
        self.content_header = Adw.HeaderBar()
        self.content_title = Adw.WindowTitle(title="Overview", subtitle="")
        self.content_header.set_title_widget(self.content_title)
        self.spinner = Gtk.Spinner(valign=Gtk.Align.CENTER); self.spinner.set_visible(False)
        self.content_header.pack_end(self.spinner); toolbar.add_top_bar(self.content_header)
        self.stack = Gtk.Stack(); self.stack.set_transition_type(Gtk.StackTransitionType.CROSSFADE); self.stack.set_transition_duration(140)
        self.stack.set_vexpand(True); self.stack.set_hexpand(True)
        self.stack.add_named(self._overview_page(), "overview")
        self.stack.add_named(self._recognition_page(), "recognition")
        self.stack.add_named(self._input_page(), "input")
        self.stack.add_named(self._maintenance_page(), "maintenance")
        toolbar.set_content(self.stack); self.content_page.set_child(toolbar)

    def _overview_page(self):
        page = Adw.PreferencesPage()
        status_group = Adw.PreferencesGroup(title="Voice input")
        self.service_row = Adw.SwitchRow(title="Voice input service", subtitle="Push-to-talk")
        self.service_row.connect("notify::active", self.on_service_toggle); status_group.add(self.service_row)
        self.tray_row = Adw.SwitchRow(title="Panel icon", subtitle="Show Voice Input in the GNOME top panel")
        self.tray_row.connect("notify::active", self.on_tray_toggle); status_group.add(self.tray_row)
        self.current_state_row = Adw.ActionRow(title="Current state", subtitle="Checking…"); status_group.add(self.current_state_row)
        page.add(status_group)
        hint_group = Adw.PreferencesGroup(title="How it works")
        self.how_row = Adw.ActionRow(title="Push-to-talk", subtitle="The microphone opens only while the configured key is held.")
        self.how_row.set_icon_name("audio-input-microphone-symbolic"); hint_group.add(self.how_row); page.add(hint_group)
        return page

    def _recognition_page(self):
        page = Adw.PreferencesPage()

        installed_group = Adw.PreferencesGroup(title="Installed models")
        self.installed_model_row = Adw.ComboRow(title="Installed model", subtitle="Only models that are actually present on disk")
        use_wrapping_combo(self.installed_model_row)
        self.installed_model_row.connect("notify::selected", self.on_installed_model_selection)
        installed_group.add(self.installed_model_row)
        self.installed_action_row = Adw.ActionRow(title="Selected installed model", subtitle="Checking…")
        actions = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6, valign=Gtk.Align.CENTER)
        self.model_remove_button, _ = make_action_button("Remove", "user-trash-symbolic", self.on_model_remove)
        self.model_use_button, self.model_use_label = make_action_button("Use", "emblem-ok-symbolic", self.on_model_use)
        actions.append(self.model_remove_button); actions.append(self.model_use_button)
        self.installed_action_row.add_suffix(actions); installed_group.add(self.installed_action_row)
        page.add(installed_group)

        available_group = Adw.PreferencesGroup(title="Available models")
        self.available_model_row = Adw.ComboRow(title="Available to download", subtitle="Your registered models not yet installed")
        use_wrapping_combo(self.available_model_row)
        self.available_model_row.connect("notify::selected", self.on_available_model_selection)
        available_group.add(self.available_model_row)
        self.available_action_row = Adw.ActionRow(title="Download selected model", subtitle="Choose a model above")
        self.model_install_button, _ = make_action_button("Install", "folder-download-symbolic", self.on_available_install)
        self.available_action_row.add_suffix(self.model_install_button); available_group.add(self.available_action_row)

        self.download_row = Adw.ActionRow(title="Download", subtitle="")
        self.download_progress = Gtk.ProgressBar(hexpand=True, valign=Gtk.Align.CENTER)
        self.download_progress.set_show_text(True); self.download_progress.set_size_request(260, -1)
        self.download_row.add_suffix(self.download_progress); self.download_row.set_visible(False); available_group.add(self.download_row)

        self.custom_expander = Adw.ExpanderRow(title="Add model from URL", subtitle="Hugging Face repository or direct model file; official MOSS checkpoints and TinyASR packs are handled automatically")
        self.custom_expander.set_icon_name("list-add-symbolic")
        self.custom_url_row = Adw.EntryRow(title="Hugging Face / model URL")
        self.custom_name_row = Adw.EntryRow(title="Display name (optional)")
        self.custom_file_row = Adw.EntryRow(title="Repository file (optional)")
        self.custom_backend_row = Adw.EntryRow(title="CrispASR backend (auto by default)"); self.custom_backend_row.set_text("auto")
        self.custom_args_row = Adw.EntryRow(title="Extra launch arguments (optional)")
        self.custom_sha_row = Adw.EntryRow(title="SHA-256 (optional)")
        for row in (self.custom_url_row, self.custom_name_row, self.custom_file_row, self.custom_backend_row, self.custom_args_row, self.custom_sha_row):
            self.custom_expander.add_row(row)
        add_row = Adw.ActionRow(title="Register model", subtitle="Choose Install after registering to download the selected model")
        self.custom_add_button, _ = make_action_button("Add", "folder-download-symbolic", self.on_custom_add)
        add_row.add_suffix(self.custom_add_button); self.custom_expander.add_row(add_row); available_group.add(self.custom_expander)
        page.add(available_group)

        advanced_group = Adw.PreferencesGroup(title="Advanced settings")
        self.advanced_expander = Adw.ExpanderRow(title="Installed model launch settings", subtitle="CrispASR backend and model-specific arguments")
        self.advanced_backend_row = Adw.EntryRow(title="CrispASR model backend")
        self.whisper_decode_values = [5, 1]
        self.whisper_decode_row = Adw.ComboRow(
            title="Whisper decoding",
            subtitle="Best-of 5 favors recognition quality; best-of 1 reduces decoder work",
        )
        self.whisper_decode_row.set_model(Gtk.StringList.new(["Quality (best-of 5)", "Fast (best-of 1)"]))
        self.advanced_args_row = Adw.EntryRow(title="Extra CrispASR arguments", text="")
        self.advanced_args_row.set_tooltip_text("Additional model-specific CrispASR server arguments")
        self.advanced_expander.add_row(self.advanced_backend_row)
        self.advanced_expander.add_row(self.whisper_decode_row)
        self.advanced_expander.add_row(self.advanced_args_row)
        advanced_save = Adw.ActionRow(title="Apply advanced settings", subtitle="The ASR service restarts if this is the active model")
        self.advanced_save_button, _ = make_action_button("Save", "document-save-symbolic", self.on_advanced_save)
        advanced_save.add_suffix(self.advanced_save_button); self.advanced_expander.add_row(advanced_save)
        advanced_group.add(self.advanced_expander); page.add(advanced_group)

        backend_group = Adw.PreferencesGroup(title="Runtime")
        self.backend_ids = ["cpu", "cuda"]
        self.backend_row = Adw.ComboRow(title="Compute runtime", subtitle="Choose CPU or NVIDIA CUDA execution")
        self.backend_row.set_model(Gtk.StringList.new(["CPU", "NVIDIA CUDA"])); self.backend_row.connect("notify::selected", lambda *_: self.on_backend_selection())
        backend_group.add(self.backend_row)
        self.backend_state_row = Adw.ActionRow(title="Selected backend", subtitle="Checking…")
        self.backend_button, self.backend_button_label = make_action_button("Build / Apply", "system-run-symbolic", self.on_backend_apply)
        self.backend_state_row.add_suffix(self.backend_button); backend_group.add(self.backend_state_row)
        adj = Gtk.Adjustment(lower=1, upper=max(64, os.cpu_count() or 16), step_increment=1, page_increment=2, value=12)
        self.threads_row = Adw.SpinRow(title="CPU worker threads", subtitle="Number of ggml CPU threads; also used for CPU-side work with CUDA", adjustment=adj)
        backend_group.add(self.threads_row)
        self.cpu_accel_values = ["native", "openblas"]
        self.cpu_accel_row = Adw.ComboRow(
            title="CPU engine",
            subtitle="Native CPU is recommended for Whisper; changing this requires a CPU runtime rebuild",
        )
        self.cpu_accel_row.set_model(Gtk.StringList.new(["Native CPU (recommended)", "OpenBLAS (compatibility)"]))
        self.cpu_accel_row.connect("notify::selected", lambda *_: self.on_cpu_accel_selection())
        backend_group.add(self.cpu_accel_row); page.add(backend_group)
        self.reload_model_stores()
        return page

    def _input_page(self):
        page = Adw.PreferencesPage()
        behavior = Adw.PreferencesGroup(title="Input")
        self.lang_row = Adw.ComboRow(
            title="Recognition languages",
            subtitle="Russian + English keeps Russian in Cyrillic and preserves English technical words without open-ended language auto-detection",
        )
        self.lang_values = ["ru-en", "ru", "en"]
        self.lang_row.set_model(Gtk.StringList.new(["Russian + English", "Russian", "English"])); behavior.add(self.lang_row)

        self.hotkey_row = Adw.ActionRow(title="Push-to-talk key", subtitle=key_label(self.pending_hotkey)); self.hotkey_row.set_icon_name("input-keyboard-symbolic")
        self.hotkey_capture_button, self.hotkey_capture_label = make_action_button("Change", "input-keyboard-symbolic", self.on_capture_hotkey)
        self.hotkey_row.add_suffix(self.hotkey_capture_button); behavior.add(self.hotkey_row)

        self.paste_delay_row = Adw.SpinRow(title="Paste delay", subtitle="Delay before Ctrl+Shift+V is sent", adjustment=Gtk.Adjustment(lower=0.0, upper=2.0, step_increment=0.05, page_increment=0.1, value=0.2), digits=2)
        behavior.add(self.paste_delay_row)
        self.append_space_row = Adw.SwitchRow(title="Space after dictation", subtitle="Prevents consecutive phrases from sticking together")
        behavior.add(self.append_space_row)
        page.add(behavior)

        whisper_group = Adw.PreferencesGroup(title="Whisper recognition", description="These options apply only to the Whisper backend")
        self.whisper_terms_row = Adw.EntryRow(title="Technical terms (comma-separated)")
        whisper_group.add(self.whisper_terms_row)
        self.whisper_beam_row = Adw.SpinRow(title="Beam size", subtitle="Higher values can improve accuracy but slow recognition",
            adjustment=Gtk.Adjustment(lower=1, upper=8, step_increment=1, page_increment=1, value=5), digits=0)
        whisper_group.add(self.whisper_beam_row)
        self.whisper_retry_row = Adw.SwitchRow(title="Experimental punctuation retry",
            subtitle="Off by default. Retry only longer text with no punctuation or capitals")
        whisper_group.add(self.whisper_retry_row)
        page.add(whisper_group)
        apply_group = Adw.PreferencesGroup()
        save_row = Adw.ActionRow(title="Apply input settings", subtitle="Restarts Voice Input with the new values")
        self.save_button, _ = make_action_button("Save", "document-save-symbolic", self.on_save_settings)
        save_row.add_suffix(self.save_button); apply_group.add(save_row); page.add(apply_group)
        return page

    def _maintenance_page(self):
        page = Adw.PreferencesPage()
        maintenance = Adw.PreferencesGroup(title="Maintenance")
        row = Adw.ActionRow(title="Diagnostics", subtitle="Check tools, model, runtime, keyboard access, tray integration and recent service errors")
        self.doctor_button, _ = make_action_button("Run doctor", "dialog-information-symbolic", self.on_doctor)
        row.add_suffix(self.doctor_button); maintenance.add(row); page.add(maintenance)
        return page

    # ---------- model stores ----------
    def reload_model_stores(self, select_installed: str | None = None, select_available: str | None = None):
        # One registry read for the whole refresh. The installed/available split
        # and the displayed sizes come from this same dict plus one os.stat per
        # model file, instead of model_installed()/path_for() re-reading
        # models.json for every model (N+1). The threshold is the shared
        # models.MIN_MODEL_BYTES constant used by models.installed().
        models = all_models()
        sizes: dict[str, int] = {}
        for mid, m in models.items():
            try:
                sizes[mid] = (MODELS_DIR / m.filename).stat().st_size
            except OSError:
                sizes[mid] = 0
        self._registry_models = models
        self._registry_sizes = sizes
        self.installed_model_ids = [mid for mid, size in sizes.items() if size > MIN_MODEL_BYTES]
        self.available_model_ids = [mid for mid, size in sizes.items() if size <= MIN_MODEL_BYTES]
        cfg = Config.load()

        installed_labels = []
        for mid in self.installed_model_ids:
            m = models[mid]
            size = format_size(sizes[mid]) if sizes[mid] else m.approx_size
            quant = quant_label(m.filename)
            details = " · ".join(x for x in (quant if quant != "Model" else "", size, m.backend) if x)
            installed_labels.append(f"{friendly_model_title(m.title, m.filename)}\n{details}")
        if installed_labels:
            self.installed_model_row.set_model(Gtk.StringList.new(installed_labels)); self.installed_model_row.set_sensitive(True)
            target = select_installed if select_installed in self.installed_model_ids else (cfg.model if cfg.model in self.installed_model_ids else self.installed_model_ids[0])
            self.installed_model_row.set_selected(self.installed_model_ids.index(target))
        else:
            self.installed_model_row.set_model(Gtk.StringList.new(["No installed models"])); self.installed_model_row.set_selected(0); self.installed_model_row.set_sensitive(False)

        available_labels = []
        for mid in self.available_model_ids:
            m = models[mid]
            quant = quant_label(m.filename)
            details = " · ".join(x for x in (quant if quant != "Model" else "", m.approx_size, m.backend) if x)
            available_labels.append(f"{friendly_model_title(m.title, m.filename)}\n{details}")
        if available_labels:
            self.available_model_row.set_model(Gtk.StringList.new(available_labels)); self.available_model_row.set_sensitive(True)
            target = select_available if select_available in self.available_model_ids else self.available_model_ids[0]
            self.available_model_row.set_selected(self.available_model_ids.index(target))
            self.model_install_button.set_visible(True)
        else:
            self.available_model_row.set_model(Gtk.StringList.new(["No models registered" if not models else "All registered models are installed"])); self.available_model_row.set_selected(0); self.available_model_row.set_sensitive(False)
            self.model_install_button.set_visible(False)
        self.on_installed_model_selection(); self.on_available_model_selection()

    def selected_installed_id(self) -> str | None:
        idx = self.installed_model_row.get_selected()
        return self.installed_model_ids[idx] if 0 <= idx < len(self.installed_model_ids) else None

    def selected_available_id(self) -> str | None:
        idx = self.available_model_row.get_selected()
        return self.available_model_ids[idx] if 0 <= idx < len(self.available_model_ids) else None

    # ---------- state ----------
    def show_toast(self, text: str, timeout: int = 4):
        if text:
            toast = Adw.Toast.new(text); toast.set_timeout(timeout); self.toast_overlay.add_toast(toast)

    def set_busy(self, value: bool):
        self.busy = value
        if value:
            self.spinner.set_visible(True); self.spinner.start()
        else:
            self.spinner.stop(); self.spinner.set_visible(False)
        for name in ("model_use_button", "model_remove_button", "model_install_button", "backend_button", "save_button", "doctor_button", "custom_add_button", "advanced_save_button"):
            w = getattr(self, name, None)
            if w is not None:
                w.set_sensitive(not value)
        if not value:
            self.on_installed_model_selection(); self.on_available_model_selection(); self.on_backend_selection()

    # ---------- runtime cache ----------
    def _runtime_value(self, backend: str) -> bool | None:
        """Cached runtime_installed(backend); None when unknown or stale."""
        entry = self._runtime_cache.get(backend)
        if entry is None:
            return None
        stamp, value = entry
        if time.monotonic() - stamp > RUNTIME_CHECK_TTL:
            return None
        return value

    def _check_runtime_backend(self, backend: str) -> None:
        """Check runtime_installed(backend) off the GTK thread.

        The CUDA probe spawns subprocesses and can take ~12 s, so it must not
        run on the UI thread. Results land in the cache and the labels are
        refreshed through GLib.idle_add.
        """
        if backend in self._runtime_checking:
            return
        self._runtime_checking.add(backend)
        def worker():
            try:
                value = runtime_installed(backend)
            except Exception:
                value = False
            def done():
                self._runtime_checking.discard(backend)
                self._runtime_cache[backend] = (time.monotonic(), value)
                self.on_backend_selection()
                self.refresh()
                return False
            GLib.idle_add(done)
        threading.Thread(target=worker, daemon=True).start()

    def refresh(self):
        self._refreshing = True
        cfg = Config.load()
        self.reload_model_stores(cfg.model)
        if cfg.backend in self.backend_ids:
            self.backend_row.set_selected(self.backend_ids.index(cfg.backend))
        self.threads_row.set_value(cfg.threads)
        if cfg.cpu_acceleration in self.cpu_accel_values:
            self.cpu_accel_row.set_selected(self.cpu_accel_values.index(cfg.cpu_acceleration))
        if cfg.language in self.lang_values:
            self.lang_row.set_selected(self.lang_values.index(cfg.language))
        self.paste_delay_row.set_value(cfg.paste_delay)
        self.append_space_row.set_active(cfg.append_space)
        self.whisper_terms_row.set_text(cfg.whisper_terms)
        self.whisper_beam_row.set_value(cfg.whisper_beam_size)
        self.whisper_retry_row.set_active(cfg.whisper_second_pass)
        if not self._hotkey_dirty:
            self.pending_hotkey = cfg.hotkey
        hotkey_text = key_label(self.pending_hotkey)
        self.hotkey_row.set_subtitle(hotkey_text)
        self.service_row.set_subtitle(f"Hold {hotkey_text} to record")
        self.how_row.set_subtitle(f"The microphone opens only while {hotkey_text} is held. Release it to transcribe and paste.")

        active = services.active("voice-input.service")
        self.service_row.set_active(active)
        tray_active = services.active(services.TRAY_SERVICE)
        self.tray_row.set_active(bool(cfg.tray_visible and tray_active))
        # Model state comes from the registry snapshot reload_model_stores just
        # took; the runtime probe is cached and refreshed in the background so
        # a CUDA check cannot freeze the UI.
        model = self._registry_models.get(cfg.model) if cfg.model else None
        model_ok = model is not None and self._registry_sizes.get(cfg.model, 0) > MIN_MODEL_BYTES
        runtime_ok = self._runtime_value(cfg.backend)
        if runtime_ok is None:
            self._check_runtime_backend(cfg.backend)
        model_title = model.title if model else cfg.model
        if runtime_ok is None:
            state = "Checking runtime…"
        elif model_ok and runtime_ok:
            state = f"{'Running' if active else 'Stopped'} · {cfg.backend.upper()} · {model_title}"
        elif not cfg.model:
            state = "Not ready · Add, install and select a model in Recognition"
        elif not model_ok:
            state = f"Not ready · {model_title} is not downloaded"
        else:
            state = f"Not ready · {cfg.backend.upper()} runtime is not built"
        self.service_row.set_sensitive(bool(active or (model_ok and runtime_ok)))
        self.current_state_row.set_subtitle(state)
        self._refreshing = False
        # The selection callbacks already ran inside reload_model_stores; only
        # the backend row (which owns backend_state_row) needs a refresh here.
        self.on_backend_selection()
        return False

    # ---------- navigation ----------
    def on_sidebar_selected(self, _listbox, row):
        if row is None: return
        page_id = self._sidebar_rows.get(row)
        if not page_id: return
        self.stack.set_visible_child_name(page_id)
        title = self.PAGE_TITLES[page_id]
        self.content_title.set_title(title); self.content_page.set_title(title); self.split.set_show_content(True)

    # ---------- handlers ----------
    def on_service_toggle(self, row, _pspec):
        if self._refreshing or self.busy:
            # Not a user action we can honour right now: put the switch back
            # on the real service state instead of leaving a lie on screen.
            row.set_active(services.active("voice-input.service"))
            return
        self.run_async(["start" if row.get_active() else "stop"], "Service state changed")

    def on_tray_toggle(self, row, _pspec):
        if self._refreshing or self.busy:
            cfg = Config.load()
            row.set_active(bool(cfg.tray_visible and services.active(services.TRAY_SERVICE)))
            return
        cfg = Config.load()
        cfg.tray_visible = bool(row.get_active())
        cfg.save()
        if cfg.tray_visible:
            services.restart_tray()
            self.show_toast("Panel icon shown")
        else:
            # Keep the tray process alive; it notices tray_visible=false and
            # switches the AppIndicator to PASSIVE. The GUI can restore it.
            services.start_tray()
            self.show_toast("Panel icon hidden")

    def _model_info_cached(self, mid: str):
        """ModelInfo for mid without re-reading the registry on every call.

        reload_model_stores caches the full registry snapshot; only a cache
        miss falls back to model_info(), guarded against entries that vanished
        between the snapshot and the callback.
        """
        m = self._registry_models.get(mid)
        if m is not None:
            return m
        try:
            return model_info(mid)
        except ValueError:
            return None

    def on_installed_model_selection(self, *_):
        if not hasattr(self, "installed_action_row"): return
        mid = self.selected_installed_id(); cfg = Config.load()
        m = self._model_info_cached(mid) if mid else None
        if m is None:
            # No selection, or the registry entry vanished: same "no model" branch.
            self.installed_action_row.set_subtitle("No models installed")
            self.model_use_button.set_sensitive(False); self.model_remove_button.set_sensitive(False)
            self.advanced_expander.set_sensitive(False)
            return
        active = mid == cfg.model
        self.installed_action_row.set_subtitle(("Active" if active else "Installed") + (" · custom" if m.custom else ""))
        self.model_use_label.set_text("Active" if active else "Use")
        self.model_use_button.set_sensitive(not active and not self.busy)
        self.model_remove_button.set_sensitive(not active and not self.busy)
        self.model_remove_button.set_visible(not active)
        self.advanced_expander.set_sensitive(True)
        self.advanced_backend_row.set_text(m.backend or "auto"); self.advanced_args_row.set_text(m.extra_args or "")
        is_whisper = is_whisper_model(m)
        self.whisper_decode_row.set_visible(is_whisper)
        if is_whisper:
            best_of = _best_of_from_args(m.extra_args or "")
            self.whisper_decode_row.set_selected(1 if best_of == 1 else 0)
        self.advanced_expander.set_subtitle(f"{friendly_model_title(m.title, m.filename)} · backend: {m.backend or 'auto'}")

    def on_available_model_selection(self, *_):
        if not hasattr(self, "available_action_row"): return
        mid = self.selected_available_id()
        m = self._model_info_cached(mid) if mid else None
        if m is None:
            self.available_action_row.set_subtitle("Nothing left to download")
            self.model_install_button.set_sensitive(False)
            return
        self.available_action_row.set_subtitle(f"{m.title} · {m.approx_size}")
        self.model_install_button.set_sensitive(not self.busy)

    def on_model_use(self, *_):
        mid = self.selected_installed_id()
        if mid:
            m = self._model_info_cached(mid)
            title = m.title if m else mid
            self.run_async(["model", "use", mid, "--no-download"], f"Using {title}")

    def on_available_install(self, *_):
        mid = self.selected_available_id()
        if mid: self.run_model_download(mid)

    def on_model_remove(self, *_):
        mid = self.selected_installed_id()
        if mid:
            m = self._model_info_cached(mid)
            title = m.title if m else mid
            self.run_async(["model", "remove", mid], f"Removed {title}")

    def _download_part_path(self, mid: str) -> Path:
        dest = path_for(mid); return dest.with_suffix(dest.suffix + ".part")

    def _update_download_progress(self):
        mid = self._model_download_id
        if not mid:
            self._download_poll_id = None; return False
        try: m = model_info(mid)
        except ValueError: return False
        part = self._download_part_path(mid)
        try: done = part.stat().st_size if part.exists() else 0
        except OSError: done = 0
        if m.size_bytes > 0:
            frac = min(1.0, done / m.size_bytes); self.download_progress.set_fraction(frac)
            self.download_progress.set_text(f"{done / 1_000_000:.0f} MB / {m.approx_size.lstrip('~')}  ({frac * 100:.0f}%)")
        else:
            self.download_progress.pulse(); self.download_progress.set_text(f"{done / 1_000_000:.0f} MB downloaded")
        self.download_row.set_subtitle(m.title)
        return True

    def run_model_download(self, mid: str):
        if self.busy: return
        m = model_info(mid); self._model_download_id = mid
        self.download_row.set_visible(True); self.download_progress.set_fraction(0.0); self.download_progress.set_text("Starting…")
        self.set_busy(True); self._download_poll_id = GLib.timeout_add(250, self._update_download_progress)
        def worker():
            p = subprocess.run(cli_cmd("model", "use", mid), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            out = (p.stdout or "").strip()
            def done():
                self._model_download_id = None
                if self._download_poll_id is not None:
                    GLib.source_remove(self._download_poll_id); self._download_poll_id = None
                if p.returncode == 0:
                    self.download_progress.set_fraction(1.0); self.download_progress.set_text("Installed")
                    self.show_toast(f"Installed and selected {m.title}"); GLib.timeout_add(1500, self._hide_download_row)
                else:
                    last = out.splitlines()[-1] if out else "Unknown download error"
                    self.download_progress.set_text("Failed"); self.show_toast(f"Download failed: {last}", timeout=8)
                # refresh() reloads the stores with cfg.model on its own.
                self.set_busy(False); self.refresh(); return False
            GLib.idle_add(done)
        threading.Thread(target=worker, daemon=True).start()

    def _hide_download_row(self):
        if self._model_download_id is None: self.download_row.set_visible(False)
        return False

    def on_custom_add(self, *_):
        if self.busy: return
        url = self.custom_url_row.get_text().strip()
        if not url:
            self.show_toast("Enter a model URL", timeout=5); return
        title = self.custom_name_row.get_text().strip(); repo_file = self.custom_file_row.get_text().strip()
        backend = self.custom_backend_row.get_text().strip() or "auto"; extra_args = self.custom_args_row.get_text().strip(); sha256 = self.custom_sha_row.get_text().strip()

        # Repository URL + no explicit file: discover compatible files first.
        # If there is more than one, show a real picker instead of failing with a toast.
        hf = _hf_repo_parts(url)
        is_direct_hf_file = "/blob/" in url or "/resolve/" in url
        if hf and not repo_file and not is_direct_hf_file:
            owner, repo = hf
            # The official MOSS checkpoint is intentionally handled by its converter,
            # not by GGUF file discovery.
            is_official_moss = owner.lower() == "openmoss-team" and repo.lower() == "moss-transcribe-diarize"
            if not is_official_moss:
                self.set_busy(True)
                def discover_worker():
                    try:
                        if _is_tinyasr_repo(owner, repo):
                            files = discover_tinyasr_files(owner, repo)
                        else:
                            files = discover_hf_files(owner, repo)
                        err = None
                    except Exception as e: files = []; err = str(e)
                    def discovered():
                        self.set_busy(False)
                        if err:
                            self.show_toast(f"Cannot inspect repository: {err}", timeout=10); return False
                        if len(files) > 1:
                            def selected(filename: str):
                                self.custom_file_row.set_text(filename)
                                self.on_custom_add()
                            self._model_file_chooser = ModelFileChooserWindow(self, f"{owner}/{repo}", files, selected)
                            self._model_file_chooser.present()
                            return False
                        if len(files) == 1:
                            self.custom_file_row.set_text(files[0])
                            self.on_custom_add()
                            return False
                        self.show_toast("No compatible model files found", timeout=8)
                        return False
                    GLib.idle_add(discovered)
                threading.Thread(target=discover_worker, daemon=True).start()
                return

        self.set_busy(True)
        def worker():
            try: m = register_custom(url, title=title, repo_file=repo_file, backend=backend, extra_args=extra_args, sha256=sha256); err = None
            except Exception as e: m = None; err = str(e)
            def done():
                self.set_busy(False)
                if err:
                    self.show_toast(f"Cannot add model: {err}", timeout=10); return False
                self.custom_url_row.set_text(""); self.custom_name_row.set_text(""); self.custom_file_row.set_text("")
                self.custom_backend_row.set_text("auto"); self.custom_args_row.set_text(""); self.custom_sha_row.set_text(""); self.custom_expander.set_expanded(False)
                self.reload_model_stores(select_available=m.id); self.show_toast(f"Registered {m.title}. Select Install to download.")
                return False
            GLib.idle_add(done)
        threading.Thread(target=worker, daemon=True).start()

    def on_advanced_save(self, *_):
        mid = self.selected_installed_id()
        if not mid: return
        backend = self.advanced_backend_row.get_text().strip() or "auto"; extra_args = self.advanced_args_row.get_text().strip()
        m = model_info(mid)
        is_whisper = is_whisper_model(m)
        if is_whisper:
            extra_args = _set_best_of_arg(extra_args, self.whisper_decode_values[self.whisper_decode_row.get_selected()])
            self.advanced_args_row.set_text(extra_args)
        self.run_async(["model", "configure", mid, f"--backend={backend}", f"--extra-args={extra_args}"], "Model settings saved")

    def on_cpu_accel_selection(self, *_):
        if self._refreshing or self.busy or not hasattr(self, "cpu_accel_row"):
            return
        cfg = Config.load()
        cfg.cpu_acceleration = self.cpu_accel_values[self.cpu_accel_row.get_selected()]
        cfg.save()
        self.on_backend_selection()

    def on_backend_selection(self, *_):
        if not hasattr(self, "backend_button"): return
        backend = self.backend_ids[self.backend_row.get_selected()]
        cfg = Config.load()
        ready = self._runtime_value(backend)
        if ready is None:
            # Unknown (or stale) result: show Checking… and probe in background.
            self._check_runtime_backend(backend)
            self.backend_state_row.set_subtitle("Checking…")
            self.backend_button_label.set_text("Build")
            self.backend_button.set_sensitive(not self.busy)
            return
        active = backend == cfg.backend
        rebuild_required = False
        state = "Runtime ready" if ready else "Runtime not built"
        if backend == "cpu" and ready:
            built_mode = cpu_acceleration_installed()
            wanted = cfg.cpu_acceleration
            if built_mode in ("native", "openblas"):
                state += f" · {'Native CPU' if built_mode == 'native' else 'OpenBLAS'}"
                rebuild_required = built_mode != wanted
            if rebuild_required:
                state += " · rebuild required"
        if active: state += " · selected"
        self.backend_state_row.set_subtitle(state)
        if not ready:
            label = "Build"
        elif rebuild_required or active:
            label = "Rebuild"
        else:
            label = "Apply"
        self.backend_button_label.set_text(label); self.backend_button.set_sensitive(not self.busy)

    def on_backend_apply(self, *_):
        backend = self.backend_ids[self.backend_row.get_selected()]
        cfg = Config.load()
        # Persist the visible CPU acceleration choice before building.
        if backend == "cpu":
            cfg.cpu_acceleration = self.cpu_accel_values[self.cpu_accel_row.get_selected()]
            cfg.save()
        ready = runtime_installed(backend)
        active = backend == cfg.backend
        rebuild_required = backend == "cpu" and ready and cpu_acceleration_installed() != cfg.cpu_acceleration

        if not ready:
            self.run_async(["runtime", "install", backend], f"{backend.upper()} runtime built")
        elif active or rebuild_required:
            # A changed acceleration mode requires a real clean CMake rebuild.
            self.run_async(["runtime", "install", backend, "--rebuild"], f"{backend.upper()} runtime rebuilt")
        else:
            self.run_async(["backend", backend], f"Using {backend.upper()} backend")

    def on_capture_hotkey(self, *_):
        if self.busy: return
        self.hotkey_capture_button.set_sensitive(False); self.hotkey_capture_label.set_text("Press a key…")
        self.hotkey_row.set_subtitle("Press any keyboard key within 12 seconds")
        def worker():
            try: key = capture_key(12.0); err = None
            except Exception as e: key = None; err = str(e)
            def done():
                self.hotkey_capture_button.set_sensitive(True); self.hotkey_capture_label.set_text("Change")
                if key:
                    self.pending_hotkey = key; self._hotkey_dirty = True; self.hotkey_row.set_subtitle(key_label(key)); self.show_toast(f"Push-to-talk key: {key_label(key)}")
                else:
                    self.hotkey_row.set_subtitle(key_label(self.pending_hotkey)); self.show_toast(err or "No key was captured", timeout=6)
                return False
            GLib.idle_add(done)
        threading.Thread(target=worker, daemon=True).start()

    def on_save_settings(self, *_):
        cfg = Config.load(); cfg.threads = int(self.threads_row.get_value()); cfg.language = self.lang_values[self.lang_row.get_selected()]
        cfg.hotkey = self.pending_hotkey; cfg.paste_delay = float(self.paste_delay_row.get_value())
        cfg.append_space = self.append_space_row.get_active()
        cfg.whisper_terms = self.whisper_terms_row.get_text().strip()
        cfg.whisper_beam_size = int(self.whisper_beam_row.get_value())
        cfg.whisper_second_pass = self.whisper_retry_row.get_active()
        cfg.save(); self._hotkey_dirty = False
        self.run_async(["restart"], "Input settings saved")

    def on_doctor(self, *_):
        if self.busy: return
        self.set_busy(True)
        def worker():
            p = subprocess.run(cli_cmd("doctor", "--json"), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            out = (p.stdout or "").strip()
            try: report = json.loads(out); err = None
            except json.JSONDecodeError: report = None; err = out.splitlines()[-1] if out else "Diagnostics returned invalid data"
            def done():
                self.set_busy(False)
                if report is None:
                    self.show_toast(f"Diagnostics failed: {err}", timeout=8)
                else:
                    DoctorWindow(self, report).present()
                return False
            GLib.idle_add(done)
        threading.Thread(target=worker, daemon=True).start()

    def run_async(self, args: list[str], success: str):
        if self.busy: return
        self.set_busy(True)
        def worker():
            p = subprocess.run(cli_cmd(*args), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            out = (p.stdout or "").strip()
            def done():
                self.set_busy(False)
                if p.returncode == 0: self.show_toast(success)
                else:
                    last = out.splitlines()[-1] if out else "Unknown error"; self.show_toast(f"Error: {last}", timeout=8)
                # refresh() reloads the stores with cfg.model on its own.
                self.refresh(); return False
            GLib.idle_add(done)
        threading.Thread(target=worker, daemon=True).start()


class App(Adw.Application):
    def __init__(self):
        super().__init__(application_id=APP_ID, flags=Gio.ApplicationFlags.DEFAULT_FLAGS)
    def do_activate(self):
        win = self.props.active_window
        if not win: win = Window(self)
        win.present()


def main() -> int:
    return App().run(sys.argv)


if __name__ == "__main__":
    raise SystemExit(main())
