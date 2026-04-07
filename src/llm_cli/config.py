"""
config.py — Preset management for llm-cli.

Presets are stored in ~/.config/llm-cli/presets.json.
Each preset has: name, api_url, api_type (ollama|openai),
api_key (optional), default_model, default_system_prompt (optional).
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any, Optional

# ─── Paths ────────────────────────────────────────────────────────────────────

CONFIG_DIR = Path.home() / ".config" / "llm-cli"
PRESETS_FILE = CONFIG_DIR / "presets.json"

# ─── Default preset shipped with every fresh install ──────────────────────────

DEFAULT_PRESETS: dict[str, Any] = {
    "ollama": {
        "name": "ollama",
        "api_url": "http://localhost:11434",
        "api_type": "ollama",
        "api_key": None,
        "default_model": "glm-5:cloud",
        "default_system_prompt": None,
    }
}

DEFAULT_PRESET_NAME = "ollama"


# ─── Internal helpers ─────────────────────────────────────────────────────────


def _ensure_config_dir() -> None:
    """Create config directory with correct permissions if it doesn't exist."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    # 700: owner rwx only — the directory may contain API keys
    os.chmod(CONFIG_DIR, stat.S_IRWXU)


def _secure_write(path: Path, data: str) -> None:
    """Write *data* to *path*, then set permissions to 600 (owner rw only)."""
    path.write_text(data, encoding="utf-8")
    os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)


# ─── Public API ───────────────────────────────────────────────────────────────


def load_presets() -> dict[str, Any]:
    """
    Load presets from disk.  On first run the file doesn't exist yet, so we
    bootstrap it with the default Ollama preset and return that.
    """
    _ensure_config_dir()
    if not PRESETS_FILE.exists():
        save_presets(DEFAULT_PRESETS)
        return dict(DEFAULT_PRESETS)

    try:
        raw = PRESETS_FILE.read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("presets.json must be a JSON object")
        return data
    except (json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(
            f"Corrupted presets file at {PRESETS_FILE}: {exc}\n"
            f"Delete it to reset to defaults."
        ) from exc


def save_presets(presets: dict[str, Any]) -> None:
    """Persist *presets* dict to disk as JSON (permissions 600)."""
    _ensure_config_dir()
    payload = json.dumps(presets, indent=2, ensure_ascii=False)
    _secure_write(PRESETS_FILE, payload)


def get_preset(name: str) -> dict[str, Any]:
    """
    Return the preset dict for *name*, or raise KeyError with a helpful message.
    """
    presets = load_presets()
    if name not in presets:
        available = ", ".join(presets.keys()) or "(none)"
        raise KeyError(
            f"Preset '{name}' not found.  Available presets: {available}\n"
            f"Use /preset add to create a new one."
        )
    return presets[name]


def add_preset(
    name: str,
    api_url: str,
    api_type: str,
    api_key: Optional[str] = None,
    default_model: str = "",
    default_system_prompt: Optional[str] = None,
) -> dict[str, Any]:
    """
    Add (or overwrite) a preset and persist to disk.

    Parameters
    ----------
    name                  Unique preset identifier (e.g. 'my-vllm')
    api_url               Base URL (e.g. 'http://localhost:11434')
    api_type              'ollama' or 'openai'
    api_key               API key string, or None
    default_model         Default model name for this preset
    default_system_prompt Default system prompt for this preset, or None

    Returns the newly created preset dict.
    """
    api_type = api_type.lower().strip()
    if api_type not in ("ollama", "openai"):
        raise ValueError(
            f"api_type must be 'ollama' or 'openai', got '{api_type}'.\n"
            "Note: vLLM, LiteLLM, LocalAI etc. all use the 'openai' type."
        )

    preset: dict[str, Any] = {
        "name": name,
        "api_url": api_url.rstrip("/"),
        "api_type": api_type,
        "api_key": api_key or None,
        "default_model": default_model,
        "default_system_prompt": default_system_prompt or None,
    }

    presets = load_presets()
    presets[name] = preset
    save_presets(presets)
    return preset


def remove_preset(name: str) -> None:
    """Remove a preset by name.  Raises KeyError if it doesn't exist."""
    presets = load_presets()
    if name not in presets:
        raise KeyError(f"Preset '{name}' not found.")
    del presets[name]
    save_presets(presets)


def list_presets() -> list[dict[str, Any]]:
    """Return all presets as a sorted list of dicts."""
    presets = load_presets()
    return sorted(presets.values(), key=lambda p: p["name"])


def get_default_preset_name() -> str:
    """
    Return the name of the default preset.  Falls back to 'ollama' or the
    first available preset if the default is gone.
    """
    presets = load_presets()
    if DEFAULT_PRESET_NAME in presets:
        return DEFAULT_PRESET_NAME
    if presets:
        return next(iter(presets))
    raise RuntimeError(
        "No presets configured.  Use /preset add to create one."
    )
