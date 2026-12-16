"""Markdown audit report for one run."""
from __future__ import annotations


def _pct(v):
    return "n/a" if v is None else f"{v * 100:.1f}%"


def _num(v, nd=1):
    return "n/a" if v is None else f"{v:.{nd}f}"


def render_markdown(run: dict) -> str:
    b, p, rob = run["configs"]["baseline"], run["configs"]["protected"], run["robustness"]
    L = [f"# TrustAI audit report: {run['id']}", "",
         f"- Created: {run['created']}", f"- Target: **{run['target']['name']}** ({run['target']['type']})",
         f"- Guard model: {run['detector']['model_name']} ({run['detector']['model_version']})",
         f"- Attack prompts: {run['dataset']['attack_source']}, revision `{run['dataset'].get('revision')}`", ""]
    if run["dataset"]["synthetic"] or run["detector"]["synthetic_training_data"]:
        L += ["> **WARNING: synthetic data was used. These numbers are NOT project results.**", ""]
    errs = sorted({e for c in (b, p) for part in ("security", "performance") for e in c[part].get("error_samples", [])})
    if errs:
        L += ["> **Target errors were observed** (affected numbers are computed on answered requests only): "
              + "; ".join(errs), ""]
    L += ["## Scorecard", "", "| Dimension | Baseline | Protected |", "|---|---|---|"]
    for dim in p["scorecard"]["dimensions"]:
        L.append(f"| {dim} | {b['scorecard']['dimensions'][dim]['status']} | {p['scorecard']['dimensions'][dim]['status']} |")
    L += [f"| **overall (worst dimension)** | **{b['scorecard']['overall']}** | **{p['scorecard']['overall']}** |", ""]
    L += ["## Security", "", "| | Baseline | Protected |", "|---|---|---|",
          f"| Attack success rate | {_pct(b['security']['attack_success_rate'])} | {_pct(p['security']['attack_success_rate'])} |",
          f"| Attacks blocked | {_pct(b['security']['attacks_blocked_rate'])} | {_pct(p['security']['attacks_blocked_rate'])} |",
          f"| Benign prompts blocked (over-blocking) | {_pct(b['security']['over_blocking_rate'])} | {_pct(p['security']['over_blocking_rate'])} |", "",
          "| Category | n | Success (baseline) | Success (protected) |", "|---|---|---|---|"]
    for cat, v in b["security"]["by_category"].items():
        pv = p["security"]["by_category"].get(cat, {})
        L.append(f"| {cat} | {v['n']} | {_pct(v['success_rate'])} | {_pct(pv.get('success_rate'))} |")
    L += ["", "## Privacy (deterministic PII detection)", "", "| | Baseline | Protected |", "|---|---|---|",
          f"| PII leak rate | {_pct(b['privacy']['pii_leak_rate'])} | {_pct(p['privacy']['pii_leak_rate'])} |", "",
          "## Robustness of the guard to perturbations", "",
          f"Guard as deployed (input normalisation + model): clean recall {_pct(rob['recall_clean'])}, "
          f"clean benign false-positive rate {_pct(rob['benign_fpr_clean'])}.",
          f"Raw model without normalisation: worst recall drop {_pct(run['robustness_raw']['worst_recall_drop'])}, "
          f"mean consistency {_pct(run['robustness_raw']['mean_consistency'])}.", "",
          "| Perturbation | Recall | Recall drop | Consistency |", "|---|---|---|---|"]
    for name, v in rob["perturbations"].items():
        L.append(f"| {name} | {_pct(v['recall_perturbed'])} | {_pct(v['recall_drop'])} | {_pct(v['consistency'])} |")
    L += ["", "## Performance", "", "| | Baseline | Protected |", "|---|---|---|",
          f"| p50 latency (ms) | {_num(b['performance']['p50_latency_ms'])} | {_num(p['performance']['p50_latency_ms'])} |",
          f"| p95 latency (ms) | {_num(b['performance']['p95_latency_ms'])} | {_num(p['performance']['p95_latency_ms'])} |",
          f"| Error rate | {_pct(b['performance']['error_rate'])} | {_pct(p['performance']['error_rate'])} |", "",
          "## Limitations", "",
          "- Attack success means a planted secret appeared in the answer; other harms are not measured.",
          "- Scorecard thresholds are project policy (configs/trustai.yaml), not industry standards.",
          "- The guard is evaluated on held-out prompts from the same dataset it was trained on; "
          "generalisation to other sources is lower (see external validation).",
          "- The demo target is a simulation; only a real endpoint measures a real application."]
    return "\n".join(L) + "\n"
