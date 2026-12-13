from __future__ import annotations

import os
from pathlib import Path


def get_models_dir() -> Path:
    """
    Resolve model weights directory in portable priority order:
    1. BAND_TAB_AI_MODELS_DIR environment variable (if set)
    2. Repo-local ./models directory (for editable/local installs with pre-downloaded weights)
    3. ~/.cache/band-tab-ai/models (cross-platform default for pip/uv installs)
    """
    env_dir = os.environ.get("BAND_TAB_AI_MODELS_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    repo_local = Path(__file__).resolve().parents[2] / "models"
    if repo_local.exists():
        return repo_local

    return (Path.home() / ".cache" / "band-tab-ai" / "models").resolve()


def get_roformer_dir() -> Path:
    return get_models_dir() / "roformer"


def get_yourmt3_ckpt() -> Path:
    return get_models_dir() / "mt3" / "yourmt3" / "last.ckpt"


def get_beat_this_ckpt() -> Path:
    return get_models_dir() / "beat_this" / "final0.ckpt"


def get_default_work_dir(song_stem: str) -> Path:
    env_work = os.environ.get("BAND_TAB_AI_WORK_DIR")
    base = Path(env_work).expanduser() if env_work else (Path.cwd() / "work")
    return (base / song_stem).resolve()
