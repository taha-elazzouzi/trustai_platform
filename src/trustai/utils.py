"""Shared helpers: seeding, JSON IO, environment capture."""
from __future__ import annotations

import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_default)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def env_info() -> dict:
    import sklearn

    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "scikit_learn": sklearn.__version__, "numpy": np.__version__}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_total_mem_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    except ImportError:
        info["torch"] = None
    return info


def dir_size_mb(path) -> float:
    path = Path(path)
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6, 3)


class Paths:
    """All project locations derived from one root directory."""

    def __init__(self, root):
        self.root = Path(root)
        self.raw = self.root / "data" / "raw"
        self.processed = self.root / "data" / "processed"
        self.reports = self.root / "reports"
        self.eda = self.reports / "eda"
        self.models = self.root / "models" / "prompt_injection"
        self.production = self.models / "production"
        self.cache = self.root / ".cache"

    def model_dir(self, name: str) -> Path:
        return self.models / name


def is_synthetic(paths: "Paths") -> bool:
    meta = paths.raw / "data_meta.json"
    return bool(load_json(meta).get("synthetic")) if meta.exists() else False
