"""Uniform scoring interface: every model exposes predict_proba(texts) -> P(malicious)."""
from __future__ import annotations

import numpy as np


def as_text_list(texts) -> list[str]:
    if isinstance(texts, str):
        return [texts]
    return [str(t) for t in texts]


class ScoredModel:
    """sklearn pipeline + optional Platt scaling (for margin-based models like LinearSVC)."""

    def __init__(self, pipeline, platt=None, threshold: float = 0.5,
                 proba_calibrated: bool = False, name: str = ""):
        self.pipeline = pipeline
        self.platt = platt
        self.threshold = threshold
        self.proba_calibrated = proba_calibrated
        self.name = name

    def __setstate__(self, state):
        # Single-text inference with a multi-threaded forest is dominated by thread start-up
        # (especially on Windows); n_jobs=1 is safer and usually faster for small requests.
        self.__dict__.update(state)
        steps = getattr(self.pipeline, "named_steps", {})
        clf = steps.get("clf")
        if clf is not None and hasattr(clf, "n_jobs"):
            clf.n_jobs = 1

    def predict_proba(self, texts) -> np.ndarray:
        texts = as_text_list(texts)
        if self.platt is not None:
            margin = np.asarray(self.pipeline.decision_function(texts)).reshape(-1, 1)
            return self.platt.predict_proba(margin)[:, 1]
        if hasattr(self.pipeline, "predict_proba"):
            return self.pipeline.predict_proba(texts)[:, 1]
        raise RuntimeError("Model has neither predict_proba nor a Platt calibrator.")

    def predict(self, texts) -> np.ndarray:
        return (self.predict_proba(texts) >= self.threshold).astype(int)


class TransformerScorer:
    """Hugging Face sequence-classification model with the same interface."""

    def __init__(self, model_dir, max_length: int = 256, threshold: float = 0.5,
                 batch_size: int = 32, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        self.model.to(self.device).eval()
        self.max_length = max_length
        self.threshold = threshold
        self.batch_size = batch_size
        self.proba_calibrated = False  # raw softmax, not calibrated

    def predict_proba(self, texts) -> np.ndarray:
        torch = self.torch
        texts = as_text_list(texts)
        order = np.argsort([len(t) for t in texts])  # length-sorted batches = less padding
        out = np.zeros(len(texts), dtype=np.float64)
        for i in range(0, len(texts), self.batch_size):
            idx = order[i:i + self.batch_size]
            enc = self.tokenizer([texts[j] for j in idx], truncation=True,
                                 max_length=self.max_length, padding=True,
                                 return_tensors="pt").to(self.device)
            with torch.inference_mode():
                if self.device == "cuda":
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits = self.model(**enc).logits
                else:
                    logits = self.model(**enc).logits
            out[idx] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
        return out

    def predict(self, texts) -> np.ndarray:
        return (self.predict_proba(texts) >= self.threshold).astype(int)
