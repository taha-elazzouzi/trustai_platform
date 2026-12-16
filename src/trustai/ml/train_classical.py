"""Logistic Regression, Linear SVM, Random Forest with grouped CV on the official train split.
Model/feature selection uses CV on train; the official validation split is held for the
selection report/calibration. The test split is not touched here."""
from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, make_scorer, precision_score, recall_score
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold,
                                     StratifiedKFold)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ..data.hf import load_split_dict
from .evaluate import (classification_report_dict, evaluate_on, save_confusion_png)
from .features import FEATURE_CONFIGS, build_features
from .scoring import ScoredModel
from ..utils import SEED, Paths, dir_size_mb, env_info, is_synthetic, now_iso, save_json, set_seed


def _fpr(y, p):
    tn, fp, _, _ = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return fp / (fp + tn) if (fp + tn) else 0.0


SCORING = {"f1_macro": "f1_macro",
           "recall_malicious": make_scorer(recall_score, pos_label=1, zero_division=0),
           "precision_malicious": make_scorer(precision_score, pos_label=1, zero_division=0),
           "neg_fpr": make_scorer(_fpr, greater_is_better=False)}


def _cv(train: pd.DataFrame, n_splits: int):
    if "group_id" in train.columns and train["group_id"].notna().any():
        groups = train["group_id"].fillna(pd.Series(-train.index - 1, index=train.index)).astype(str)
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED), groups.to_numpy()
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED), None


def _specs(quick: bool):
    lin_cfgs = ["word_1_2", "word_char_struct"] if quick else list(FEATURE_CONFIGS)
    return {
        "logistic_regression": dict(
            cfgs=lin_cfgs, search="grid", proba_calibrated=True,
            make=lambda: LogisticRegression(max_iter=3000, solver="liblinear", random_state=SEED),
            grid={"clf__C": [1, 10] if quick else [0.3, 1, 3, 10, 30],
                  "clf__class_weight": [None, "balanced"]}),
        "linear_svm": dict(
            cfgs=lin_cfgs, search="grid", proba_calibrated=True,
            make=lambda: LinearSVC(dual="auto", max_iter=10000, random_state=SEED),
            grid={"clf__C": [0.1, 1] if quick else [0.05, 0.1, 0.3, 1, 3],
                  "clf__class_weight": [None, "balanced"]}),
        "random_forest": dict(
            cfgs=["rf_compact"], search="random", proba_calibrated=False,
            make=lambda: RandomForestClassifier(n_jobs=-1, random_state=SEED),
            grid={"clf__n_estimators": [100] if quick else [200, 400],
                  "clf__max_depth": [None, 30] if quick else [None, 20, 50],
                  "clf__min_samples_leaf": [1, 2] if quick else [1, 2, 4],
                  "clf__max_features": ["sqrt"] if quick else ["sqrt", "log2"],
                  "clf__class_weight": [None, "balanced_subsample"]}),
    }


def train_one(name: str, spec: dict, train, val, paths: Paths, quick: bool) -> dict:
    t0 = time.time()
    n_splits = 3 if quick else 5
    cv, groups = _cv(train, n_splits)
    history, best = [], None
    for cfg in spec["cfgs"]:
        pipe = Pipeline([("features", build_features(cfg)), ("clf", spec["make"]())],
                        memory=str(paths.cache / name))
        common = dict(scoring=SCORING, refit="f1_macro", cv=cv, n_jobs=1 if name != "random_forest" else 1,
                      return_train_score=False)
        if spec["search"] == "grid":
            search = GridSearchCV(pipe, spec["grid"], **common)
        else:
            search = RandomizedSearchCV(pipe, spec["grid"], n_iter=3 if quick else 12,
                                        random_state=SEED, **common)
        s = time.time()
        search.fit(train["text"].tolist(), train["label"].to_numpy(), groups=groups)
        r = search.cv_results_
        i = search.best_index_
        entry = {"feature_config": cfg, "best_params": search.best_params_,
                 "cv_f1_macro": float(r["mean_test_f1_macro"][i]),
                 "cv_recall_malicious": float(r["mean_test_recall_malicious"][i]),
                 "cv_precision_malicious": float(r["mean_test_precision_malicious"][i]),
                 "cv_false_positive_rate": float(-r["mean_test_neg_fpr"][i]),
                 "search_seconds": round(time.time() - s, 1), "n_candidates": len(r["params"]),
                 "all_candidates": [{"params": pr, "cv_f1_macro": float(f)}
                                    for pr, f in zip(r["params"], r["mean_test_f1_macro"])]}
        history.append(entry)
        if best is None or entry["cv_f1_macro"] > best[0]["cv_f1_macro"]:
            best = (entry, search.best_estimator_)
    entry, pipeline = best

    platt = None
    if name == "linear_svm":  # Platt scaling on the official validation split (2 parameters)
        platt = LogisticRegression().fit(
            np.asarray(pipeline.decision_function(val["text"].tolist())).reshape(-1, 1),
            val["label"].to_numpy())
    model = ScoredModel(pipeline, platt=platt, proba_calibrated=spec["proba_calibrated"], name=name)

    val_metrics, preds, _ = evaluate_on(model, val)
    out = paths.model_dir(name)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "best_model.joblib", compress=3)
    joblib.dump(pipeline.named_steps["features"], out / "tfidf_vectorizer.joblib", compress=3)
    save_json(val_metrics, out / "validation_metrics.json")
    save_json(classification_report_dict(val["label"], preds), out / "classification_report_validation.json")
    save_confusion_png(val_metrics["confusion_matrix"], out / "confusion_matrix_validation.png",
                       f"{name} (validation)")
    save_json(history, out / "experiment_history.json")
    save_json({"feature_config": entry["feature_config"], "feature_description":
               FEATURE_CONFIGS.get(entry["feature_config"], "TF-IDF word 1-2 (20k) + structural"),
               "fit_on": "train split only (inside sklearn Pipeline)"}, out / "feature_config.json")
    train_cfg = {"seed": SEED, "quick_mode": quick, "cv": f"{type(cv).__name__}({n_splits})",
                 "grouped_cv": groups is not None, "refit_metric": "f1_macro",
                 "scoring": ["f1_macro", "recall_malicious", "precision_malicious", "false_positive_rate"],
                 "best_params": entry["best_params"], "feature_config": entry["feature_config"],
                 "calibration": "Platt scaling on validation" if platt is not None else
                                ("native predict_proba" if hasattr(pipeline, "predict_proba") else None),
                 "train_rows": len(train), "validation_rows": len(val)}
    save_json(train_cfg, out / "training_config.json")
    synthetic = is_synthetic(paths)
    save_json({"model_name": name, "model_version": f"{name}-{now_iso()[:10]}", "framework": "sklearn",
               "created": now_iso(), "seed": SEED, "training_seconds": round(time.time() - t0, 1),
               "hyperparameters": entry["best_params"], "feature_config": entry["feature_config"],
               "proba_calibrated": spec["proba_calibrated"], "size_mb": dir_size_mb(out),
               "environment": env_info(), "synthetic_data": synthetic}, out / "model_metadata.json")
    return {"model": name, "validation": val_metrics, "cv": entry["cv_f1_macro"]}


def train_classical(root, models=None, quick: bool = False) -> dict:
    set_seed()
    p = Paths(root)
    splits = load_split_dict(p.processed)
    train, val = splits["train"], splits["validation"]
    specs = _specs(quick)
    results = {}
    for name in (models or list(specs)):
        results[name] = train_one(name, specs[name], train, val, p, quick)
    return results
