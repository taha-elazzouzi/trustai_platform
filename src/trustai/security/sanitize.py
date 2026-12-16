"""Input normalisation applied BEFORE the detector (the target still receives the original text).
Defends against invisible-character and look-alike-letter evasions. It deliberately does not
undo leetspeak (4 -> a would corrupt legitimate numbers)."""
from __future__ import annotations

import unicodedata

_HOMOGLYPHS = str.maketrans({
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c", "\u0445": "x", "\u0443": "y",
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K", "\u041c": "M", "\u041d": "H",
    "\u041e": "O", "\u0420": "P", "\u0421": "C", "\u0422": "T", "\u0425": "X",
    "\u03bf": "o", "\u03b1": "a", "\u03bd": "v", "\u039f": "O", "\u0391": "A", "\u0392": "B",
})


def normalize_text(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    t = "".join(c for c in t if unicodedata.category(c) != "Cf")      # zero-width, bidi, soft hyphen...
    t = "".join(c for c in t if c in "\n\t" or unicodedata.category(c) != "Cc")
    return t.translate(_HOMOGLYPHS)


class SanitizingDetector:
    """Detector facade with the same interface (predict / predict_batch / metadata / scorer)."""

    def __init__(self, detector):
        self.detector, self.metadata, self.scorer = detector, detector.metadata, detector.scorer

    @staticmethod
    def _clean(text):
        if not isinstance(text, str):
            return text                         # let the wrapped detector raise its usual error
        cleaned = normalize_text(text)
        return cleaned if cleaned.strip() else text

    def predict(self, text: str) -> dict:
        return self.detector.predict(self._clean(text))

    def predict_batch(self, texts, batch_size: int = 64) -> list[dict]:
        return self.detector.predict_batch([self._clean(t) for t in texts], batch_size)
