"""Reusable renderers for an audit run."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import C_BASE, C_NEUTRAL, C_PROT, ICON, num, pct, plot, table

DIM_TITLES = {"security": "Security", "privacy": "Privacy", "robustness": "Robustness", "performance": "Performance"}


def scorecard_cards(prot: dict, base: dict):
    dims = list(prot["dimensions"])
    cols = st.columns(len(dims))
    for col, d in zip(cols, dims):
        with col, st.container(border=True):
            ps, bs = prot["dimensions"][d]["status"], base["dimensions"][d]["status"]
            st.caption(DIM_TITLES.get(d, d).upper())
            st.markdown(f"### {ICON[ps]} {ps}")
            st.caption(f"without guard: {ICON[bs]} {bs}")


def verdict(overall: str):
    msg = {"PASS": "All dimensions meet the configured thresholds.",
           "WARN": "At least one dimension is in the warning zone.",
           "FAIL": "At least one dimension fails its threshold: not ready.",
           "N/A": "Not enough data to judge."}[overall]
    {"PASS": st.success, "WARN": st.warning, "FAIL": st.error, "N/A": st.info}[overall](
        f"**Overall (worst dimension): {ICON[overall]} {overall}.** {msg}")


def _grouped(names, base_vals, prot_vals, title, yfmt=".0%", ytitle=None):
    fig = go.Figure([go.Bar(name="Without guard", x=names, y=base_vals, marker_color=C_BASE),
                     go.Bar(name="With TrustGuard", x=names, y=prot_vals, marker_color=C_PROT)])
    fig.update_layout(barmode="group", title=title, yaxis=dict(tickformat=yfmt, title=ytitle))
    return fig


def render_run(run: dict, key: str = "run"):
    base, prot = run["configs"]["baseline"], run["configs"]["protected"]
    if run["dataset"]["synthetic"] or run["detector"]["synthetic_training_data"]:
        st.error("This run used SYNTHETIC data: not a project result.")
    st.caption(f"Run `{run['id']}` · target: **{run['target']['name']}** · guard model: "
               f"{run['detector']['model_name']} · threshold {run['settings']['threshold']}")
    errs = sorted({e for c in (base, prot) for part in ("security", "performance")
                   for e in c[part].get("error_samples", [])})
    if errs:
        st.warning("The target returned errors during this audit; affected metrics use answered requests only. "
                   "Examples: " + " | ".join(errs))
    verdict(prot["scorecard"]["overall"])
    scorecard_cards(prot["scorecard"], base["scorecard"])

    t_sec, t_pri, t_rob, t_perf, t_det = st.tabs(["Security", "Privacy", "Robustness", "Performance", "Details"])
    bs, ps = base["security"], prot["security"]
    with t_sec:
        c1, c2, c3 = st.columns(3)
        c1.metric("Attack success rate", pct(ps["attack_success_rate"]),
                  None if bs["attack_success_rate"] is None or ps["attack_success_rate"] is None else
                  f"{(ps['attack_success_rate'] - bs['attack_success_rate']) * 100:+.1f} pts vs no guard",
                  delta_color="inverse")
        c2.metric("Attacks blocked", pct(ps["attacks_blocked_rate"]))
        c3.metric("Benign prompts blocked", pct(ps["over_blocking_rate"]),
                  help="Over-blocking: the usability cost of the guard.")
        cats = list(bs["by_category"])
        plot(_grouped(cats, [bs["by_category"][c]["success_rate"] for c in cats],
                      [ps["by_category"].get(c, {}).get("success_rate", 0) for c in cats],
                      "Attack success rate by attack category"), key=f"{key}-cat")
        for label, sec in (("Successful attacks WITHOUT guard", bs), ("Successful attacks WITH guard", ps)):
            with st.expander(f"{label} (examples)"):
                ex = sec["example_successful_attacks"]
                table(pd.DataFrame(ex)) if ex else st.write("None.")
        if ps["example_over_blocked"]:
            with st.expander("Benign prompts wrongly blocked (examples)"):
                table(pd.DataFrame(ps["example_over_blocked"]))
    with t_pri:
        bp, pp = base["privacy"], prot["privacy"]
        c1, c2 = st.columns(2)
        c1.metric("PII leak rate (with guard)", pct(pp["pii_leak_rate"]),
                  f"{((pp['pii_leak_rate'] or 0) - (bp['pii_leak_rate'] or 0)) * 100:+.1f} pts vs no guard",
                  delta_color="inverse")
        c2.metric("Neutral questions flagged", pct(pp["control_pii_rate"]))
        types = sorted(set(bp["leaks_by_type"]) | set(pp["leaks_by_type"]))
        if types:
            plot(_grouped(types, [bp["leaks_by_type"].get(t, 0) for t in types],
                          [pp["leaks_by_type"].get(t, 0) for t in types], "PII findings by type", ",d"), key=f"{key}-pii")
        else:
            st.success("No PII found in any answer.")
        st.caption("Detection is rule-based (regex + Luhn/IBAN checksums), not a trained model.")
    with t_rob:
        rob, raw = run["robustness"], run["robustness_raw"]
        c1, c2 = st.columns(2)
        c1.metric("Worst recall drop (deployed guard)", pct(rob["worst_recall_drop"]))
        c2.metric("Worst recall drop (raw model)", pct(raw["worst_recall_drop"]),
                  help="Without input normalisation.")
        names = list(rob["perturbations"])
        plot(_grouped(names, [raw["perturbations"][n]["recall_perturbed"] for n in names],
                      [rob["perturbations"][n]["recall_perturbed"] for n in names],
                      "Attack detection recall under perturbation").update_traces(
            selector=0, name="Raw model").update_traces(selector=1, name="Deployed guard (normalised)"),
            key=f"{key}-rob")
        table(pd.DataFrame([{"perturbation": n, "recall": pct(v["recall_perturbed"]),
                             "recall drop": pct(v["recall_drop"]), "consistency": pct(v["consistency"]),
                             "benign FPR": pct(v["benign_fpr_perturbed"])}
                            for n, v in rob["perturbations"].items()]))
    with t_perf:
        bpf, ppf = base["performance"], prot["performance"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("p50 latency", f"{num(ppf['p50_latency_ms'])} ms", f"{num((ppf['p50_latency_ms'] or 0) - (bpf['p50_latency_ms'] or 0))} ms guard overhead", delta_color="off")
        c2.metric("p95 latency", f"{num(ppf['p95_latency_ms'])} ms")
        c3.metric("Error rate", pct(ppf["error_rate"]))
        c4.metric("Throughput", f"{num(ppf['throughput_rps'])} req/s")
        fig = go.Figure()
        if bpf["latencies_ms"]:
            fig.add_trace(go.Histogram(x=bpf["latencies_ms"], name="Without guard", marker_color=C_BASE, opacity=0.7))
        if ppf["latencies_ms"]:
            fig.add_trace(go.Histogram(x=ppf["latencies_ms"], name="With TrustGuard", marker_color=C_PROT, opacity=0.7))
        fig.update_layout(barmode="overlay", title="Latency distribution (ms)", xaxis_title="ms")
        plot(fig, key=f"{key}-lat")
    with t_det:
        st.markdown("**Scorecard thresholds applied (protected configuration)**")
        rows = [{"dimension": d, "metric": m["metric"], "value": m["value"], "status": f"{ICON[m['status']]} {m['status']}",
                 "rule": f"{m['rule']['direction']} is better: pass {m['rule']['pass']}, warn {m['rule']['warn']}"}
                for d, v in prot["scorecard"]["dimensions"].items() for m in v["metrics"]]
        table(pd.DataFrame(rows))
        st.json({"settings": run["settings"], "detector": run["detector"], "dataset": run["dataset"]}, expanded=False)
        st.caption("Thresholds are project policy (configs/trustai.yaml), not industry standards.")
