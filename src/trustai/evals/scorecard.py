"""Threshold-based scorecard. No opaque composite number: the overall verdict is the WORST
dimension, because a weak link (e.g. a PII leak) is not offset by strength elsewhere."""
from __future__ import annotations

ORDER = {"N/A": -1, "PASS": 0, "WARN": 1, "FAIL": 2}


def grade(value, rule: dict) -> str:
    if value is None:
        return "N/A"
    if rule["direction"] == "lower":
        return "PASS" if value <= rule["pass"] else "WARN" if value <= rule["warn"] else "FAIL"
    return "PASS" if value >= rule["pass"] else "WARN" if value >= rule["warn"] else "FAIL"


def worst(statuses) -> str:
    known = [s for s in statuses if s != "N/A"]
    return max(known, key=lambda s: ORDER[s]) if known else "N/A"


def build_scorecard(metrics: dict, thresholds: dict) -> dict:
    dims = {}
    for dim, rules in thresholds.items():
        rows = []
        for name, rule in rules.items():
            v = metrics.get(dim, {}).get(name)
            rows.append({"metric": name, "value": v, "status": grade(v, rule), "rule": rule})
        dims[dim] = {"status": worst([r["status"] for r in rows]), "metrics": rows}
    return {"dimensions": dims, "overall": worst([d["status"] for d in dims.values()]),
            "overall_rule": "worst dimension"}
