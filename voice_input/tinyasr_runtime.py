from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .paths import DATA_HOME, TINYASR_BUILD_DIR, TINYASR_SRC, ensure_dirs

REPO = "https://github.com/dkaraush/tinyasr.git"
SHIM_NAME = "libvoiceinput_tinyasr.so"


def shim_path() -> Path:
    return TINYASR_BUILD_DIR / SHIM_NAME


def staticlib_path() -> Path:
    return TINYASR_SRC / "target" / "release" / "libtinyasr.a"


def installed() -> bool:
    p = shim_path()
    return p.is_file() and os.access(p, os.R_OK)


def _run(cmd, cwd=None):
    print("+ " + " ".join(str(x) for x in cmd), flush=True)
    subprocess.run([str(x) for x in cmd], cwd=cwd, check=True)


def _find_cargo() -> str:
    found = shutil.which("cargo")
    if found:
        return found
    home = Path.home() / ".cargo" / "bin" / "cargo"
    if home.is_file() and os.access(home, os.X_OK):
        return str(home)
    raise RuntimeError(
        "cargo was not found. Install the Rust toolchain first "
        "(dnf install cargo rust, or https://rustup.rs)."
    )


def ensure_source() -> Path:
    ensure_dirs()
    if not (TINYASR_SRC / ".git").exists():
        if TINYASR_SRC.exists():
            shutil.rmtree(TINYASR_SRC)
        _run(["git", "clone", "--depth", "1", REPO, TINYASR_SRC])
    return TINYASR_SRC


def install(rebuild: bool = False) -> Path:
    """Build libtinyasr.a and the ctypes shim; CPU-only (no CUDA upstream)."""
    if installed() and not rebuild:
        print(f"TinyASR runtime already installed: {shim_path()}")
        return shim_path()
    ensure_source()
    cargo = _find_cargo()
    _run([cargo, "build", "--release", "--features", "c-api"], cwd=TINYASR_SRC)
    lib = staticlib_path()
    if not lib.is_file():
        raise RuntimeError(f"TinyASR build finished but {lib} was not found")
    TINYASR_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    out = shim_path()
    _run([
        "gcc", "-shared", "-fPIC",
        "-I", str(TINYASR_SRC / "include"),
        "-o", str(out),
        str(Path(__file__).parent / "tinyasr_shim.c"),
        str(lib),
        "-lpthread", "-ldl", "-lm",
    ])
    if not out.is_file():
        raise RuntimeError(f"TinyASR shim build finished but {out} was not found")
    print(f"TinyASR runtime installed: {out}")
    return out
