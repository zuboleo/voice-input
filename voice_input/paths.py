from pathlib import Path
import os

APP_NAME = "voice-input"
CONFIG_HOME = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / APP_NAME
DATA_HOME = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / APP_NAME
CACHE_HOME = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / APP_NAME
STATE_DIR = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / APP_NAME
STATE_FILE = STATE_DIR / "state.json"
CONFIG_FILE = CONFIG_HOME / "config.toml"
MODEL_REGISTRY_FILE = CONFIG_HOME / "models.json"
MODELS_DIR = DATA_HOME / "models"
RUNTIME_DIR = DATA_HOME / "runtime"
CRISP_SRC = DATA_HOME / "CrispASR"
AUDIO_DIR = Path(os.environ.get("VOICE_INPUT_AUDIO_DIR", "/tmp"))

def ensure_dirs():
    for p in (CONFIG_HOME, DATA_HOME, CACHE_HOME, STATE_DIR, MODELS_DIR, RUNTIME_DIR):
        p.mkdir(parents=True, exist_ok=True)
