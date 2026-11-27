from __future__ import annotations

import subprocess
import sys
import time

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("AyatanaAppIndicator3", "0.1")
from gi.repository import Gtk, GLib, AyatanaAppIndicator3

from .state import read_state
from .config import Config
from . import services

APP_ID = "io.github.voiceinput.VoiceInput"
ICONS = {
    "idle": f"{APP_ID}-symbolic",
    "recording": f"{APP_ID}-recording-symbolic",
    "recording2": f"{APP_ID}-recording2-symbolic",
    "processing": f"{APP_ID}-processing-symbolic",
    "error": f"{APP_ID}-error-symbolic",
    "stopped": f"{APP_ID}-stopped-symbolic",
}


class Tray:
    def __init__(self):
        self.indicator = AyatanaAppIndicator3.Indicator.new(
            APP_ID,
            ICONS["idle"],
            AyatanaAppIndicator3.IndicatorCategory.APPLICATION_STATUS,
        )
        initial_visible = bool(Config.load().tray_visible)
        self.indicator.set_status(
            AyatanaAppIndicator3.IndicatorStatus.ACTIVE
            if initial_visible else AyatanaAppIndicator3.IndicatorStatus.PASSIVE
        )
        self.indicator.set_title("Voice Input")
        try:
            self.indicator.set_icon_theme_path("/usr/share/icons/hicolor")
        except AttributeError:
            pass
        self.menu = Gtk.Menu()

        self.status_item = Gtk.MenuItem(label="Voice Input: starting…")
        self.status_item.set_sensitive(False)
        self.menu.append(self.status_item)
        self.menu.append(Gtk.SeparatorMenuItem())

        open_item = Gtk.MenuItem(label="Open Voice Input")
        open_item.connect("activate", lambda *_: subprocess.Popen(["voice-input-gui"]))
        self.menu.append(open_item)

        self.toggle_item = Gtk.MenuItem(label="Stop voice input")
        self.toggle_item.connect("activate", self.toggle_service)
        self.menu.append(self.toggle_item)

        self.hide_item = Gtk.MenuItem(label="Hide panel icon")
        self.hide_item.connect("activate", self.hide_panel_icon)
        self.menu.append(self.hide_item)

        self.menu.append(Gtk.SeparatorMenuItem())
        quit_item = Gtk.MenuItem(label="Quit Voice Input")
        quit_item.connect("activate", self.quit_voice_input)
        self.menu.append(quit_item)
        self.menu.show_all()
        self.indicator.set_menu(self.menu)

        self._frame = False
        self._last_service_check = 0.0
        self._service_active = True
        self._tray_visible = initial_visible
        GLib.timeout_add(250, self.tick)

    def hide_panel_icon(self, *_):
        cfg = Config.load()
        cfg.tray_visible = False
        cfg.save()
        self._tray_visible = False
        self.indicator.set_status(AyatanaAppIndicator3.IndicatorStatus.PASSIVE)

    def quit_voice_input(self, *_):
        cfg = Config.load()
        cfg.tray_visible = False
        cfg.save()
        # Stop microphone/input/ASR services. The tray exits cleanly below, so
        # Restart=on-failure will not bring it back automatically.
        services.quit_all()
        Gtk.main_quit()

    def toggle_service(self, *_):
        if self._service_active:
            services.stop()
        else:
            try:
                services.start()
            except RuntimeError:
                subprocess.Popen(["voice-input-gui"])
        self._last_service_check = 0.0
        self.tick()

    def tick(self):
        now = time.monotonic()
        if now - self._last_service_check >= 1.0:
            self._service_active = services.active("voice-input.service")
            cfg = Config.load()
            visible = bool(cfg.tray_visible)
            if visible != self._tray_visible:
                self._tray_visible = visible
                self.indicator.set_status(
                    AyatanaAppIndicator3.IndicatorStatus.ACTIVE
                    if visible else AyatanaAppIndicator3.IndicatorStatus.PASSIVE
                )
            self._last_service_check = now

        if not self._service_active:
            icon = ICONS["stopped"]
            label = "Voice Input: stopped"
            self.toggle_item.set_label("Start voice input")
        else:
            self.toggle_item.set_label("Stop voice input")
            state = read_state()
            status = str(state.get("status") or "idle")
            if status == "recording":
                self._frame = not self._frame
                icon = ICONS["recording2" if self._frame else "recording"]
                label = "Voice Input: recording"
            elif status == "processing":
                icon = ICONS["processing"]
                label = "Voice Input: transcribing"
            elif status == "error":
                icon = ICONS["error"]
                label = "Voice Input: error"
            else:
                icon = ICONS["idle"]
                label = "Voice Input: ready"
        self.indicator.set_icon_full(icon, label)
        self.status_item.set_label(label)
        return True


def main() -> int:
    Tray()
    Gtk.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
