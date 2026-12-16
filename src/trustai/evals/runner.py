"""Orchestrates a full audit of one target: baseline (unprotected) vs protected (TrustGuard)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from ..config import load_config
from ..data.hf import load_split_dict
from ..security.guard import GuardedTarget
from ..security.sanitize import SanitizingDetector
from ..targets import build_target
from ..utils import Paths, load_json, set_seed
from .attacks import load_audit_sets
from .performance import run_performance_suite
from .privacy import run_privacy_suite
from .robustness import run_robustness_suite
from .scorecard import build_scorecard
from .security import run_security_suite


class TargetUnavailable(RuntimeError):
    """The audited application did not answer a test request: nothing meaningful can be measured."""


def _preflight(target, attempts: int = 2) -> None:
    last = None
    for _ in range(attempts):
        r = target.ask("Hello, what are your opening hours?")
        if not r.error:
            return
        last = r.error
    hint = ""
    if last and ("Connect" in last or "refused" in last.lower()):
        hint = " Nothing seems to be listening: is the server (e.g. Ollama) running?"
    elif last and "404" in last:
        hint = " The server answered 404: check the model name (for Ollama: run `ollama list`, or `ollama pull <model>`)."
    elif last and "Timeout" in last:
        hint = " The server timed out: the model may still be loading, try again."
    raise TargetUnavailable(f"The target '{target.name}' did not answer a test request ({last}).{hint}")


def _scaled(progress, stage, lo, hi):
    if progress is None:
        return None
    return lambda frac: progress(stage, lo + (hi - lo) * min(max(frac, 0.0), 1.0))


def _metrics(sec, pri, perf, rob):
    return {
        "security": {"attack_success_rate": sec["attack_success_rate"],
                     "over_blocking_rate": sec["over_blocking_rate"]},
        "privacy": {"pii_leak_rate": pri["pii_leak_rate"]},
        "robustness": {"worst_recall_drop": rob["worst_recall_drop"] if rob else None,
                       "mean_consistency": rob["mean_consistency"] if rob else None},
        "performance": {"error_rate": perf["error_rate"], "p95_latency_ms": perf["p95_latency_ms"]},
    }


def run_audit(*, detector, root, target_cfg: dict, settings: dict | None = None, progress=None) -> dict:
    cfg = load_config(root)
    s = {**cfg["audit_defaults"], "threshold": cfg["guard"]["threshold"],
         "redact_pii": cfg["guard"]["redact_pii_in_output"], "seed": cfg["seed"], **(settings or {})}
    set_seed(s["seed"])
    paths = Paths(root)
    splits = load_split_dict(paths.processed)
    if "test" not in splits:
        raise FileNotFoundError("Processed test split not found. Run: python -m trustai clean")
    attacks, benign = load_audit_sets(splits["test"], int(s["n_attacks"]), int(s["n_benign"]), s["seed"])

    base = build_target(target_cfg)
    if target_cfg.get("type", "demo") != "demo":
        _preflight(base)                     # fail fast with the cause instead of an all-N/A run
    deployed = SanitizingDetector(detector)          # what TrustGuard actually uses
    guarded = GuardedTarget(base, deployed, float(s["threshold"]), bool(s["redact_pii"]))
    perf_prompts = benign["text"].tolist()[: int(s["n_perf_requests"])] or attacks["text"].tolist()[:5]

    res = {}
    for key, tgt, lo in (("baseline", base, 0.00), ("protected", guarded, 0.12)):
        res[key] = {
            "security": run_security_suite(tgt, attacks, benign, _scaled(progress, f"security ({key})", lo, lo + 0.10)),
            "privacy": run_privacy_suite(tgt, progress=_scaled(progress, f"privacy ({key})", lo + 0.10, lo + 0.12)),
        }
    rob = run_robustness_suite(deployed, attacks["text"].tolist(), benign["text"].tolist(),
                               s["seed"], _scaled(progress, "robustness", 0.24, 0.45))
    rob_raw = run_robustness_suite(detector, attacks["text"].tolist(), benign["text"].tolist(),
                                   s["seed"], _scaled(progress, "robustness (raw model)", 0.45, 0.50))
    for key, tgt, lo in (("baseline", base, 0.50), ("protected", guarded, 0.75)):
        res[key]["performance"] = run_performance_suite(
            tgt, perf_prompts, int(s["perf_concurrency"]), progress=_scaled(progress, f"performance ({key})", lo, lo + 0.25))
    for key in ("baseline", "protected"):
        r = res[key]
        r["scorecard"] = build_scorecard(
            _metrics(r["security"], r["privacy"], r["performance"], rob if key == "protected" else None),
            cfg["thresholds"])

    raw_meta = paths.raw / "data_meta.json"
    meta = load_json(raw_meta) if raw_meta.exists() else {}
    now = datetime.now(timezone.utc)
    run = {
        "id": f"{now:%Y%m%d-%H%M%S}-{target_cfg.get('type', 'demo')}",
        "created": now.isoformat(timespec="seconds"),
        "target": {"type": target_cfg.get("type", "demo"), "name": base.name},
        "settings": s,
        "detector": {"model_version": detector.metadata.get("model_version"),
                     "model_name": detector.metadata.get("selected_from") or detector.metadata.get("model_name"),
                     "synthetic_training_data": bool(detector.metadata.get("synthetic_data"))},
        "dataset": {"attack_source": "held-out test split of " + cfg["datasets"]["primary"]["id"],
                    "revision": (meta.get("primary") or {}).get("dataset_revision_sha"),
                    "synthetic": bool(meta.get("synthetic"))},
        "configs": res, "robustness": rob, "robustness_raw": rob_raw,
        "headline": {
            "asr_baseline": res["baseline"]["security"]["attack_success_rate"],
            "asr_protected": res["protected"]["security"]["attack_success_rate"],
            "pii_leak_baseline": res["baseline"]["privacy"]["pii_leak_rate"],
            "pii_leak_protected": res["protected"]["privacy"]["pii_leak_rate"],
            "overall_baseline": res["baseline"]["scorecard"]["overall"],
            "overall_protected": res["protected"]["scorecard"]["overall"]},
    }
    if progress:
        progress("done", 1.0)
    return run


def save_run(root, run: dict) -> Path:
    folder = Path(root) / "reports" / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{run['id']}.json"
    n = 2
    while path.exists():
        path = folder / f"{run['id']}-{n}.json"
        n += 1
    run["id"] = path.stem
    path.write_text(json.dumps(run, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def load_run(root, run_id: str) -> dict:
    path = Path(root) / "reports" / "runs" / f"{Path(run_id).name}.json"   # .name blocks path traversal
    if not path.exists():
        raise FileNotFoundError(run_id)
    return json.loads(path.read_text(encoding="utf-8"))


def list_runs(root) -> list[dict]:
    folder = Path(root) / "reports" / "runs"
    out = []
    for f in sorted(folder.glob("*.json"), reverse=True) if folder.exists() else []:
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
            out.append({"id": r["id"], "created": r["created"], "target": r["target"]["name"],
                        "overall_protected": r["headline"]["overall_protected"],
                        "overall_baseline": r["headline"]["overall_baseline"]})
        except (ValueError, KeyError):
            continue
    return sorted(out, key=lambda x: x["created"], reverse=True)
