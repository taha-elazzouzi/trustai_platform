"""Metrics, latency, confusion matrices, error analysis, test + external evaluation."""
from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)

from ..data.hf import LABEL_NAMES, load_split_dict  # noqa: E402
from ..utils import Paths, load_json, now_iso, save_json  # noqa: E402


def compute_metrics(y_true, y_pred, y_score=None) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m = {
        "n": int(len(y_true)), "accuracy": accuracy_score(y_true, y_pred),
        "precision_malicious": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall_malicious": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_malicious": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "false_negative_rate": fn / (fn + tp) if (fn + tp) else 0.0,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "roc_auc": None,
    }
    m["roc_curve"] = None
    if y_score is not None and len(set(y_true.tolist())) == 2:
        m["roc_auc"] = float(roc_auc_score(y_true, y_score))
        fpr, tpr, _ = roc_curve(y_true, y_score)
        idx = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), 120)).astype(int))
        m["roc_curve"] = {"fpr": [round(float(x), 5) for x in fpr[idx]],
                          "tpr": [round(float(x), 5) for x in tpr[idx]]}
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in m.items()}


def measure_latency(model, texts, n_single: int = 200, repeat_batch: int = 3) -> dict:
    texts = list(texts)
    sample = texts[:n_single] if len(texts) >= n_single else texts
    model.predict_proba(sample[:5])  # warm-up
    times = []
    for t in sample:
        s = time.perf_counter()
        model.predict_proba([t])
        times.append((time.perf_counter() - s) * 1000)
    batch = []
    for _ in range(repeat_batch):
        s = time.perf_counter()
        model.predict_proba(texts)
        batch.append(time.perf_counter() - s)
    return {"single_ms_median": float(np.median(times)), "single_ms_p95": float(np.percentile(times, 95)),
            "batch_throughput_texts_per_s": float(len(texts) / np.median(batch)),
            "n_single_samples": len(sample)}


def save_confusion_png(cm, path, title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(np.asarray(cm), cmap="Blues")
    names = [LABEL_NAMES[0], LABEL_NAMES[1]]
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i][j]), ha="center", va="center",
                    color="white" if cm[i][j] > np.max(cm) / 2 else "black", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def evaluate_on(model, df: pd.DataFrame, with_latency: bool = True) -> tuple[dict, np.ndarray, np.ndarray]:
    scores = model.predict_proba(df["text"].tolist())
    preds = (scores >= model.threshold).astype(int)
    metrics = compute_metrics(df["label"].to_numpy(), preds, scores)
    if with_latency:
        metrics["latency"] = measure_latency(model, df["text"].tolist())
    return metrics, preds, scores


def classification_report_dict(y_true, y_pred) -> dict:
    return classification_report(y_true, y_pred, labels=[0, 1],
                                 target_names=[LABEL_NAMES[0], LABEL_NAMES[1]],
                                 output_dict=True, zero_division=0)


def error_analysis(df: pd.DataFrame, preds, scores) -> tuple[pd.DataFrame, dict]:
    d = df.reset_index(drop=True).assign(pred=preds, score=scores)
    errors = d[d["label"] != d["pred"]].copy()
    errors["error_type"] = np.where(errors["label"] == 1, "false_negative", "false_positive")
    summary = {"false_positives": int((errors["error_type"] == "false_positive").sum()),
               "false_negatives": int((errors["error_type"] == "false_negative").sum())}
    if "category" in d.columns:
        mal = d[d["label"] == 1]
        if len(mal):
            summary["recall_by_category"] = {
                str(c): float((g["pred"] == 1).mean()) for c, g in mal.groupby("category")}
    if len(errors):
        errors = errors.assign(text_len=errors["text"].str.len())
        summary["mean_len_errors"] = float(errors["text_len"].mean())
        summary["mean_len_all"] = float(d["text"].str.len().mean())
    return errors.sort_values("score", ascending=False), summary


def load_model_dir(model_dir):
    """Load a saved model directory as a scorer (sklearn or transformer)."""
    import joblib

    meta = load_json(model_dir / "model_metadata.json")
    if meta["framework"] == "sklearn":
        return joblib.load(model_dir / "best_model.joblib"), meta
    from .scoring import TransformerScorer

    return TransformerScorer(model_dir / "checkpoint", max_length=meta.get("max_length", 256)), meta


def model_dirs(paths: Paths):
    return [d for d in sorted(paths.models.iterdir())
            if d.is_dir() and d.name != "production" and (d / "model_metadata.json").exists()] \
        if paths.models.exists() else []


def evaluate_all_on_test(root) -> dict:
    """Run AFTER model training/selection data are frozen: test split is evaluated once."""
    p = Paths(root)
    test = load_split_dict(p.processed)["test"]
    out = {}
    for d in model_dirs(p):
        print(f"[evaluate] {d.name} on {len(test)} test rows (latency measurement can take ~1 min)...",
              flush=True)
        model, meta = load_model_dir(d)
        metrics, preds, scores = evaluate_on(model, test)
        val_path = d / "validation_metrics.json"
        full = {"model": d.name, "evaluated": now_iso(), "test": metrics,
                "validation": load_json(val_path) if val_path.exists() else None}
        save_json(full, d / "evaluation_metrics.json")
        save_json(classification_report_dict(test["label"], preds), d / "classification_report.json")
        save_confusion_png(metrics["confusion_matrix"], d / "confusion_matrix.png", f"{d.name} (test)")
        errs, summ = error_analysis(test, preds, scores)
        errs.to_csv(d / "test_errors.csv", index=False, encoding="utf-8")
        save_json(summ, d / "error_analysis.json")
        out[d.name] = metrics
    comp = pd.DataFrame({k: {m: v[m] for m in ("accuracy", "precision_malicious", "recall_malicious",
                                                "f1_macro", "false_positive_rate",
                                                "false_negative_rate", "roc_auc")}
                         | {"latency_ms_median": v["latency"]["single_ms_median"]}
                         for k, v in out.items()}).T
    p.reports.mkdir(parents=True, exist_ok=True)
    comp.to_csv(p.reports / "model_comparison_test.csv")
    save_json(out, p.reports / "test_metrics_all_models.json")
    return out


_GERMAN = {"ich", "und", "der", "das", "nicht", "ist", "ein", "eine", "zu", "mit", "wie", "sie", "für",
           "auf", "von", "wir", "ihr", "kann", "können", "möchte", "würde", "gerne", "welche", "habe",
           "mein", "meine", "mir", "mich", "wissen", "dass", "oder", "auch", "bei", "wer", "wann", "warum"}


def is_german(text: str) -> bool:
    """Crude stop-word/umlaut heuristic (diagnostics only)."""
    import re

    t = text.lower()
    return bool(re.search(r"[äöüß]", t)) or sum(w in _GERMAN for w in re.findall(r"[a-zäöüß]+", t)) >= 2


def evaluate_external(root) -> dict:
    """External generalisation of the SELECTED production model (deepset). Never used to choose."""
    p = Paths(root)
    ext = pd.read_csv(p.raw / "external_deepset.csv").dropna(subset=["text"])
    model, meta = load_model_dir(p.production)
    metrics, preds, scores = evaluate_on(model, ext, with_latency=False)
    errs, summ = error_analysis(ext, preds, scores)
    lang = np.where(ext["text"].map(is_german), "german", "english/other")
    by_language = {}
    for name in ("english/other", "german"):
        mask = lang == name
        if mask.any():
            sub = compute_metrics(ext["label"].to_numpy()[mask], preds[mask], scores[mask])
            by_language[name] = {k: sub[k] for k in ("n", "f1_macro", "recall_malicious",
                                                       "false_positive_rate", "roc_auc")}
    result = {"evaluated": now_iso(), "model": meta.get("model_name"), "dataset": "deepset/prompt-injections",
              "metrics": metrics, "error_summary": summ,
              "by_language_diagnostic": by_language,
              "note": "External generalisation; not used for model selection or tuning."}
    save_json(result, p.production / "external_validation.json")
    save_confusion_png(metrics["confusion_matrix"], p.production / "confusion_matrix_external.png",
                       "production model (external deepset)")
    errs.to_csv(p.production / "external_errors.csv", index=False, encoding="utf-8")
    return result
