from __future__ import annotations

import os
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.yaml"


def _resolve_path_values(value):
    if isinstance(value, dict):
        return {key: _resolve_path_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_path_values(item) for item in value]
    if isinstance(value, str):
        expanded = os.path.expandvars(os.path.expanduser(value))
        path_like = "/" in expanded or expanded.startswith(".")
        if path_like:
            path = Path(expanded)
            if not path.is_absolute():
                path = (REPO_ROOT / path).resolve()
            return str(path)
        return expanded
    return value


def load_config(config_path: str | None = None):
    raw_path = config_path or os.getenv("GCR_CONFIG_PATH", str(DEFAULT_CONFIG_PATH))
    path = Path(os.path.expandvars(os.path.expanduser(raw_path)))
    if not path.is_absolute():
        path = (REPO_ROOT / path).resolve()

    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    config["paths"] = _resolve_path_values(config.get("paths", {}))
    config["meta"] = {
        "repo_root": str(REPO_ROOT),
        "config_path": str(path),
    }
    return config
