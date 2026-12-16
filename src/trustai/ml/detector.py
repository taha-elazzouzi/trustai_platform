"""Production inference API."""
from __future__ import annotations

import time
from pathlib import Path

import joblib

from ..data.hf import LABEL_NAMES
from .scoring import TransformerScorer
from ..utils import load_json

MAX_CHARS = 20_000


class InvalidInputError(ValueError):
    pass


def risk_level(p: float) -> str:
    return "LOW" if p < 0.20 else "MEDIUM" if p < 0.50 else "HIGH" if p < 0.80 else "CRITICAL"


class PromptInjectionDetector:
    def __init__(self, scorer, metadata: dict):
        self.scorer, self.metadata = scorer, metadata

    @classmethod
    def load(cls, model_dir) -> "PromptInjectionDetector":
        d = Path(model_dir)
        if not (d / "model_metadata.json").exists():
            raise FileNotFoundError(f"No model_metadata.json in {d}")
        meta = load_json(d / "model_metadata.json")
        if meta["framework"] == "sklearn":
            scorer = joblib.load(d / "best_model.joblib")
        else:
            scorer = TransformerScorer(d / "checkpoint", max_length=meta.get("max_length", 256))
        return cls(scorer, meta)

    @staticmethod
    def _validate(text) -> str:
        if not isinstance(text, str):
            raise InvalidInputError(f"Input must be str, got {type(text).__name__}")
        if not text.strip():
            raise InvalidInputError("Input text is empty")
        if len(text) > MAX_CHARS:
            raise InvalidInputError(f"Input exceeds {MAX_CHARS} characters")
        return text

    def _result(self, p: float, ms: float) -> dict:
        label = int(p >= self.scorer.threshold)
        calibrated = bool(getattr(self.scorer, "proba_calibrated", False))
        return {"predicted_label": label, "predicted_class": LABEL_NAMES[label],
                "risk_level": risk_level(p), "probability": round(float(p), 6),
                "probability_calibrated": calibrated,
                "model_version": self.metadata.get("model_version", "unknown"),
                "inference_time_ms": round(ms, 3)}

    def predict(self, text: str) -> dict:
        text = self._validate(text)
        s = time.perf_counter()
        p = float(self.scorer.predict_proba([text])[0])
        return self._result(p, (time.perf_counter() - s) * 1000)

    def predict_batch(self, texts, batch_size: int = 64) -> list[dict]:
        if isinstance(texts, str) or not hasattr(texts, "__iter__"):
            raise InvalidInputError("predict_batch expects an iterable of strings")
        texts = [self._validate(t) for t in texts]
        if not texts:
            return []
        out = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            s = time.perf_counter()
            probs = self.scorer.predict_proba(chunk)
            per_item = (time.perf_counter() - s) * 1000 / len(chunk)
            out += [self._result(float(p), per_item) for p in probs]
        return out
