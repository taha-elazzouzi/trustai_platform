"""Service layer shared by the CLI, the REST API and the dashboard (single source of truth)."""
from __future__ import annotations

import threading
from pathlib import Path

from .config import load_config
from .data.hf import load_split_dict
from .evals.report import render_markdown
from .evals.runner import list_runs, load_run, run_audit, save_run
from .ml.detector import PromptInjectionDetector
from .ml.evaluate import model_dirs
from .security.pii import detect_pii, mask_pii
from .utils import Paths, load_json


class ModelNotReady(RuntimeError):
    pass


class TrustService:
    def __init__(self, root: str | Path = "."):
        self.root = Path(root)
        self.paths = Paths(self.root)
        self.cfg = load_config(self.root)
        self._detector = None
        self._lock = threading.Lock()

    # ---- detector
    def model_ready(self) -> bool:
        return (self.paths.production / "model_metadata.json").exists()

    @property
    def detector(self) -> PromptInjectionDetector:
        with self._lock:
            if self._detector is None:
                if not self.model_ready():
                    raise ModelNotReady("No production model. Run: python -m trustai train-classical "
                                        "(and optionally train-transformer), evaluate, select")
                self._detector = PromptInjectionDetector.load(self.paths.production)
            return self._detector

    def detect(self, text: str) -> dict:
        return self.detector.predict(text)

    def detect_batch(self, texts: list[str]) -> list[dict]:
        return self.detector.predict_batch(texts)

    @staticmethod
    def scan_pii(text: str) -> dict:
        return {"findings": [f.to_dict() for f in detect_pii(text)], "masked_text": mask_pii(text)}

    # ---- artifacts
    def model_info(self) -> dict:
        if not self.model_ready():
            raise ModelNotReady("No production model.")
        info = {"metadata": load_json(self.paths.production / "model_metadata.json")}
        for key, name in (("test", "evaluation_metrics.json"), ("external", "external_validation.json")):
            f = self.paths.production / name
            info[key] = load_json(f) if f.exists() else None
        return info

    def model_comparison(self) -> list[dict]:
        rows = []
        for d in model_dirs(self.paths):
            meta = load_json(d / "model_metadata.json")
            val = load_json(d / "validation_metrics.json") if (d / "validation_metrics.json").exists() else None
            ev = load_json(d / "evaluation_metrics.json") if (d / "evaluation_metrics.json").exists() else None
            rows.append({"model": d.name, "framework": meta["framework"], "size_mb": meta.get("size_mb"),
                         "training_seconds": meta.get("training_seconds"), "validation": val,
                         "test": ev["test"] if ev else None})
        return rows

    def datasets_info(self) -> dict:
        meta = self.paths.raw / "data_meta.json"
        return {"config": self.cfg["datasets"], "downloaded": load_json(meta) if meta.exists() else None}

    def splits(self):
        return load_split_dict(self.paths.processed)

    def raw_splits(self):
        return load_split_dict(self.paths.raw)

    # ---- audits
    def run_audit(self, target_cfg: dict, settings: dict | None = None, progress=None, save: bool = True) -> dict:
        run = run_audit(detector=self.detector, root=self.root, target_cfg=target_cfg,
                        settings=settings, progress=progress)
        if save:
            save_run(self.root, run)
        return run

    def list_runs(self) -> list[dict]:
        return list_runs(self.root)

    def get_run(self, run_id: str) -> dict:
        return load_run(self.root, run_id)

    def latest_run(self) -> dict | None:
        runs = self.list_runs()
        return self.get_run(runs[0]["id"]) if runs else None

    @staticmethod
    def report_markdown(run: dict) -> str:
        return render_markdown(run)

    # ---- UX helper: where is the user in the pipeline?
    def pipeline_status(self) -> list[dict]:
        p = self.paths
        classical = [d for d in model_dirs(p) if d.name != "distilbert"]
        return [
            {"stage": "Datasets downloaded from Hugging Face", "done": (p.raw / "data_meta.json").exists(),
             "hint": "python -m trustai download"},
            {"stage": "Data cleaned", "done": (p.processed / "train.csv").exists(),
             "hint": "python -m trustai clean"},
            {"stage": "Classical models trained", "done": bool(classical),
             "hint": "python -m trustai train-classical"},
            {"stage": "DistilBERT fine-tuned (optional)", "done": (p.model_dir("distilbert") / "model_metadata.json").exists(),
             "hint": "python -m trustai train-transformer"},
            {"stage": "Models evaluated on test", "done": (p.reports / "model_comparison_test.csv").exists(),
             "hint": "python -m trustai evaluate"},
            {"stage": "Production model selected", "done": self.model_ready(),
             "hint": "python -m trustai select"},
            {"stage": "External validation (deepset)", "done": (p.production / "external_validation.json").exists(),
             "hint": "python -m trustai external"},
            {"stage": "At least one audit run", "done": bool(self.list_runs()),
             "hint": "python -m trustai audit --target demo   (or use the dashboard)"},
        ]
