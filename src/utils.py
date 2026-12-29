"""Shared helpers: configuration loading, seeding, device selection and small I/O utilities.

Author: Shaiza Asghar
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path=None, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Load a YAML configuration file and apply optional overrides.

    Overrides may use dotted keys such as ``"train.epochs"``.
    """
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    env_paths = {
        "CBIS_DATA_ROOT": ("data", "data_root"),
        "CBIS_PROCESSED_DIR": ("data", "processed_dir"),
        "CBIS_CACHE_DIR": ("preprocess", "cache_dir"),
        "CBIS_OUTPUT_DIR": ("train", "output_dir"),
    }
    for name, (section, key) in env_paths.items():
        value = os.environ.get(name)
        if value:
            cfg.setdefault(section, {})[key] = os.path.expanduser(value)
    if overrides:
        for key, value in overrides.items():
            if value is None:
                continue
            parts = key.split(".")
            node = cfg
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = value
    return cfg


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(preference: str = "auto") -> torch.device:
    """Return CUDA if available (and requested), otherwise CPU."""
    if preference == "cpu":
        return torch.device("cpu")
    if preference in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def ensure_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Any, path) -> None:
    def _default(o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o) if np.isfinite(o) else None
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return str(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_default)


def load_json(path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_path(path, base=None) -> Path:
    """Resolve a path relative to the project root (or an explicit base) unless it is absolute."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (Path(base) if base else PROJECT_ROOT) / p
