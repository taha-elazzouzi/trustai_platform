"""DistilBERT fine-tuning tuned for a 4 GB GPU (fp16, small batches, grad accumulation,
gradient checkpointing, dynamic padding, early stopping, OOM back-off). Never fakes a run:
if every attempt fails, the failure is recorded in training_failed.json."""
from __future__ import annotations

import time

import numpy as np

from ..data.hf import load_split_dict
from .evaluate import classification_report_dict, evaluate_on, save_confusion_png
from .scoring import TransformerScorer
from ..utils import SEED, Paths, dir_size_mb, env_info, is_synthetic, now_iso, save_json, set_seed

MODEL_NAME = "distilbert/distilbert-base-uncased"


def build_training_kwargs(fields: set, *, out_dir, epochs, bs, accum, lr, n_train, use_cuda, seed=SEED):
    """TrainingArguments kwargs that work on transformers 4.x AND 5.x.

    5.x removed `warmup_ratio` (warmup is now `warmup_steps`) and replaced `group_by_length`
    by `train_sampling_strategy`. Unknown keys are dropped and REPORTED, never silently ignored.
    """
    import math

    total_steps = math.ceil(n_train / (bs * accum)) * epochs
    kw = dict(
        output_dir=str(out_dir / "trainer_runs"), num_train_epochs=epochs,
        per_device_train_batch_size=bs, per_device_eval_batch_size=bs * 2,
        gradient_accumulation_steps=accum, learning_rate=lr, weight_decay=0.01,
        warmup_steps=max(1, int(0.06 * total_steps)),
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="f1_macro", greater_is_better=True, save_total_limit=2,
        fp16=use_cuda, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=25, report_to="none", seed=seed, data_seed=seed, dataloader_num_workers=0)
    if "train_sampling_strategy" in fields:
        kw["train_sampling_strategy"] = "group_by_length"
    else:
        kw["group_by_length"] = True
    dropped = sorted(k for k in kw if k not in fields)
    return {k: v for k, v in kw.items() if k in fields}, dropped


def _metrics_fn(eval_pred):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
            "recall_malicious": recall_score(labels, preds, pos_label=1, zero_division=0),
            "precision_malicious": precision_score(labels, preds, pos_label=1, zero_division=0)}


def _attempt(train, val, out_dir, model_name, epochs, max_length, bs, accum, lr, patience, use_cuda):
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, EarlyStoppingCallback, Trainer, TrainingArguments)

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, id2label={0: "BENIGN", 1: "MALICIOUS"},
        label2id={"BENIGN": 0, "MALICIOUS": 1})

    def prep(df):
        ds = Dataset.from_dict({"text": df["text"].tolist(), "labels": df["label"].astype(int).tolist()})
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=max_length),
                      batched=True, remove_columns=["text"])

    import dataclasses

    kw, dropped = build_training_kwargs(
        {f.name for f in dataclasses.fields(TrainingArguments)}, out_dir=out_dir, epochs=epochs,
        bs=bs, accum=accum, lr=lr, n_train=len(train), use_cuda=use_cuda)
    if dropped:
        print(f"[train_transformer] WARNING: arguments not supported by this transformers version "
              f"and therefore NOT applied: {dropped}", flush=True)
    args = TrainingArguments(**kw)
    trainer = Trainer(model=model, args=args, train_dataset=prep(train), eval_dataset=prep(val),
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=_metrics_fn,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)])
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak = torch.cuda.max_memory_allocated() / 1e9 if use_cuda else None
    ckpt = out_dir / "checkpoint"
    trainer.save_model(str(ckpt))  # best checkpoint (load_best_model_at_end=True)
    tok.save_pretrained(str(ckpt))
    return trainer.state.log_history, peak, trainer.state.best_metric


def train_transformer(root, model_name=MODEL_NAME, epochs=5, max_length=256, batch_size=8,
                      grad_accum=4, lr=3e-5, patience=2, allow_cpu=False) -> dict:
    import torch

    set_seed()
    p = Paths(root)
    out = p.model_dir("distilbert")
    out.mkdir(parents=True, exist_ok=True)
    use_cuda = torch.cuda.is_available()
    if not use_cuda and not allow_cpu:
        raise RuntimeError(
            "PyTorch cannot see a GPU (usually the CPU-only build is installed). Fix:\n"
            "  pip uninstall -y torch\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cu128\n"
            "  python -m trustai doctor\n"
            "or pass --allow-cpu (very slow). No fake run is produced.")
    splits = load_split_dict(p.processed)
    train, val = splits["train"], splits["validation"]
    t0, attempts = time.time(), []
    bs, accum, ml = batch_size, grad_accum, max_length
    for attempt in range(3):
        cfg = {"attempt": attempt + 1, "batch_size": bs, "grad_accum": accum, "max_length": ml,
               "epochs": epochs, "lr": lr, "fp16": use_cuda, "gradient_checkpointing": True}
        try:
            log, peak, best = _attempt(train, val, out, model_name, epochs, ml, bs, accum, lr,
                                       patience, use_cuda)
            cfg.update(status="success", peak_gpu_mem_gb=peak)
            attempts.append(cfg)
            break
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            cfg.update(status="cuda_oom", error=str(exc)[:300])
            attempts.append(cfg)
            bs, accum, ml = max(1, bs // 2), accum * 2, max(128, ml // 2)  # same effective batch
    else:
        save_json({"status": "failed", "attempts": attempts, "time": now_iso()}, out / "training_failed.json")
        raise RuntimeError("DistilBERT training failed on all attempts, see training_failed.json")

    ok = attempts[-1]
    scorer = TransformerScorer(out / "checkpoint", max_length=ml)
    val_metrics, preds, _ = evaluate_on(scorer, val)
    save_json(val_metrics, out / "validation_metrics.json")
    save_json(classification_report_dict(val["label"], preds), out / "classification_report_validation.json")
    save_confusion_png(val_metrics["confusion_matrix"], out / "confusion_matrix_validation.png",
                       "distilbert (validation)")
    save_json({"attempts": attempts, "log_history": log}, out / "experiment_history.json")
    save_json({"base_model": model_name, **ok, "early_stopping_patience": patience,
               "dynamic_padding": True, "seed": SEED}, out / "training_config.json")
    save_json({"model_name": "distilbert", "model_version": f"distilbert-{now_iso()[:10]}",
               "framework": "transformers", "base_model": model_name, "created": now_iso(),
               "seed": SEED, "training_seconds": round(time.time() - t0, 1), "max_length": ml,
               "hyperparameters": ok, "best_validation_f1_macro": best, "proba_calibrated": False,
               "size_mb": dir_size_mb(out / "checkpoint"), "environment": env_info(),
               "synthetic_data": is_synthetic(p)}, out / "model_metadata.json")
    return {"validation": val_metrics, "attempts": attempts}
