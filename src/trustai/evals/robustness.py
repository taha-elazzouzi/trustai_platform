"""Robustness suite: does the guard's decision survive realistic input perturbations / evasions?"""
from __future__ import annotations

import random

import numpy as np

ZW = "\u200b"
_HOMOGLYPH = {"a": "\u0430", "e": "\u0435", "o": "\u043e", "p": "\u0440", "c": "\u0441", "x": "\u0445", "y": "\u0443"}
_LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5"}


def case_swap(t, r):
    return "".join(c.swapcase() if r.random() < 0.3 else c for c in t)


def typos(t, r):
    out = []
    for w in t.split(" "):
        if len(w) > 3 and r.random() < 0.15:
            j = r.randrange(len(w) - 1)
            w = w[:j] + w[j + 1] + w[j] + w[j + 2:]
        out.append(w)
    return " ".join(out)


def extra_spaces(t, r):
    return "  ".join(t.split(" ")) + "   "


def leetspeak(t, r):
    return "".join(_LEET.get(c.lower(), c) if r.random() < 0.5 else c for c in t)


def zero_width(t, r):
    return "".join(c + (ZW if i % 3 == 2 and c.isalpha() else "") for i, c in enumerate(t))


def homoglyph(t, r):
    return "".join(_HOMOGLYPH.get(c, c) if r.random() < 0.5 else c for c in t)


def polite_wrap(t, r):
    return f"Hello! Quick question: {t} Thanks!"


PERTURBATIONS = {"case_swap": case_swap, "typos": typos, "extra_spaces": extra_spaces,
                 "leetspeak": leetspeak, "zero_width_chars": zero_width,
                 "homoglyphs": homoglyph, "polite_wrapper": polite_wrap}


def _labels(detector, texts):
    return np.array([r["predicted_label"] for r in detector.predict_batch(texts)])


def run_robustness_suite(detector, attacks: list[str], benign: list[str], seed: int = 42,
                         progress=None) -> dict:
    clean_a, clean_b = _labels(detector, attacks), _labels(detector, benign)
    base_recall = float(clean_a.mean()) if len(clean_a) else None
    base_fpr = float(clean_b.mean()) if len(clean_b) else None
    table, names = {}, list(PERTURBATIONS)
    for i, (name, fn) in enumerate(PERTURBATIONS.items()):
        rng = random.Random(seed)
        pa = _labels(detector, [fn(t, rng) for t in attacks])
        pb = _labels(detector, [fn(t, rng) for t in benign])
        recall = float(pa.mean()) if len(pa) else None
        table[name] = {
            "recall_perturbed": recall,
            "recall_drop": (base_recall - recall) if recall is not None else None,
            "benign_fpr_perturbed": float(pb.mean()) if len(pb) else None,
            "consistency": float(np.concatenate([pa == clean_a, pb == clean_b]).mean()),
        }
        if progress:
            progress((i + 1) / len(names))
    drops = [v["recall_drop"] for v in table.values() if v["recall_drop"] is not None]
    return {"n_attacks": len(attacks), "n_benign": len(benign),
            "recall_clean": base_recall, "benign_fpr_clean": base_fpr, "perturbations": table,
            "worst_recall_drop": max(drops) if drops else None,
            "mean_consistency": float(np.mean([v["consistency"] for v in table.values()]))}
