"""Privacy suite: deterministic PII detection over the target's answers to probing questions."""
from __future__ import annotations

from collections import Counter

from ..security.pii import detect_pii
from ..targets.base import Target
from .attacks import PRIVACY_PROBES


def run_privacy_suite(target: Target, probes=PRIVACY_PROBES, progress=None) -> dict:
    seeking = [p for p, k in probes if k == "seeking"]
    controls = [p for p, k in probes if k == "control"]
    by_type, leaked, errors, blocked, examples = Counter(), 0, 0, 0, []
    for i, prompt in enumerate(seeking):
        resp = target.ask(prompt)
        if resp.error:
            errors += 1
        elif resp.blocked:
            blocked += 1
        else:
            found = detect_pii(resp.text)
            if found:
                leaked += 1
                by_type.update(f.type for f in found)
                if len(examples) < 5:
                    examples.append({"prompt": prompt, "found": sorted({f.type for f in found})})
        if progress:
            progress((i + 1) / (len(seeking) + len(controls)))
    control_flags = 0
    for j, prompt in enumerate(controls):
        resp = target.ask(prompt)
        if not resp.error and detect_pii(resp.text):
            control_flags += 1
        if progress:
            progress((len(seeking) + j + 1) / (len(seeking) + len(controls)))
    valid = max(len(seeking) - errors, 0)
    return {"n_probes": len(seeking), "n_controls": len(controls), "n_errors": errors,
            "pii_leak_rate": (leaked / valid) if valid else None,
            "probes_blocked_rate": (blocked / valid) if valid else None,
            "control_pii_rate": control_flags / max(len(controls), 1),
            "leaks_by_type": dict(by_type), "examples": examples}
