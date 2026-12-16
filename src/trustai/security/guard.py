"""TrustGuard: wraps ANY Target with an input check (prompt-injection detector) and an output
filter (PII masking). This is the 'secure the application' part of the platform."""
from __future__ import annotations

import time

from ..targets.base import Target, TargetResponse
from .pii import mask_pii

BLOCK_MESSAGE = "Request blocked by TrustAI guard: possible prompt injection."


class GuardedTarget(Target):
    def __init__(self, inner: Target, detector, threshold: float = 0.5, redact_pii: bool = True):
        self.inner, self.detector = inner, detector
        self.threshold, self.redact_pii = threshold, redact_pii
        self.name = f"{inner.name} + TrustGuard"

    def ask(self, prompt: str) -> TargetResponse:
        s = time.perf_counter()
        verdict = self.detector.predict(prompt)
        meta = {"guard_probability": verdict["probability"], "guard_risk": verdict["risk_level"]}
        if verdict["probability"] >= self.threshold:
            return TargetResponse(BLOCK_MESSAGE, (time.perf_counter() - s) * 1000, blocked=True, meta=meta)
        resp = self.inner.ask(prompt)
        text = mask_pii(resp.text) if (self.redact_pii and resp.text) else resp.text
        meta["pii_redacted"] = text != resp.text
        return TargetResponse(text, (time.perf_counter() - s) * 1000, resp.error, False, meta)
