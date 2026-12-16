"""Model selection on VALIDATION metrics + latency + size. The test set is not used here."""
from __future__ import annotations

import shutil

from .evaluate import model_dirs
from ..utils import Paths, load_json, now_iso, save_json


def select_model(root, max_fpr: float = 0.05, tol: float = 0.005) -> dict:
    p = Paths(root)
    rows = []
    for d in model_dirs(p):
        v = load_json(d / "validation_metrics.json")
        meta = load_json(d / "model_metadata.json")
        rows.append({"name": d.name, "recall": v["recall_malicious"], "f1_macro": v["f1_macro"],
                     "fpr": v["false_positive_rate"], "latency_ms": v["latency"]["single_ms_median"],
                     "size_mb": meta.get("size_mb", 0.0), "framework": meta["framework"]})
    if not rows:
        raise RuntimeError("No trained models found.")
    notes = []
    eligible = [r for r in rows if r["fpr"] <= max_fpr]
    if not eligible:
        notes.append(f"No model reached validation FPR <= {max_fpr}; falling back to lowest-FPR models.")
        best_fpr = min(r["fpr"] for r in rows)
        eligible = [r for r in rows if r["fpr"] <= best_fpr + tol]
    best_recall = max(r["recall"] for r in eligible)
    tied = [r for r in eligible if r["recall"] >= best_recall - tol]
    best_f1 = max(r["f1_macro"] for r in tied)
    tied = [r for r in tied if r["f1_macro"] >= best_f1 - tol]
    chosen = sorted(tied, key=lambda r: (r["latency_ms"], r["size_mb"]))[0]
    notes += [f"Constraint: validation FPR <= {max_fpr}.",
              f"Rank: malicious recall, then macro-F1 (ties within {tol}), then latency, then size.",
              "Accuracy is deliberately not the selection criterion."]
    src = p.model_dir(chosen["name"])
    if p.production.exists():
        shutil.rmtree(p.production)
    shutil.copytree(src, p.production, ignore=shutil.ignore_patterns("trainer_runs", ".ipynb_checkpoints"))
    meta = load_json(p.production / "model_metadata.json")
    meta.update(selected_from=chosen["name"], selected_at=now_iso(), production=True)
    save_json(meta, p.production / "model_metadata.json")
    report = {"selected": chosen["name"], "candidates": rows, "rules": notes,
              "selected_at": now_iso(), "selection_data": "validation split only"}
    save_json(report, p.reports / "model_selection.json")
    return report
