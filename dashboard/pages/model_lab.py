import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import C_BASE, C_NEUTRAL, C_PROT, get_service, num, pct, plot, provenance_banner, table

svc = get_service()
st.title("🧠 Model lab")
provenance_banner(svc)
rows = svc.model_comparison()
if not rows:
    st.info("No trained models yet. Run `python -m trustai train-classical` (and optionally `train-transformer`).")
    st.stop()

st.subheader("Model comparison")
st.caption("Selection used the validation split only. Test numbers are reported afterwards; "
           "the external set is never used to choose or tune.")


def _f(row, split, key):
    d = row.get(split)
    return None if not d else d.get(key)


df = pd.DataFrame([{
    "model": r["model"], "type": r["framework"], "size (MB)": r["size_mb"],
    "train (s)": r["training_seconds"],
    "val macro-F1": _f(r, "validation", "f1_macro"), "test macro-F1": _f(r, "test", "f1_macro"),
    "test recall (malicious)": _f(r, "test", "recall_malicious"),
    "test false-positive rate": _f(r, "test", "false_positive_rate"),
    "test ROC-AUC": _f(r, "test", "roc_auc"),
    "latency (ms)": (_f(r, "test", "latency") or _f(r, "validation", "latency") or {}).get("single_ms_median"),
} for r in rows])
table(df.round(4))

fig = go.Figure([go.Bar(name="Validation", x=df["model"], y=df["val macro-F1"], marker_color=C_NEUTRAL),
                 go.Bar(name="Test", x=df["model"], y=df["test macro-F1"], marker_color=C_PROT)])
fig.update_layout(barmode="group", title="Macro-F1 (validation vs test)", yaxis=dict(range=[0.8, 1.0]))
plot(fig, key="ml-f1")
st.caption("Differences of a few tenths of a point on ~900 prompts are within noise: do not over-read the ranking.")

c1, c2 = st.columns(2)
with c1:
    fig = go.Figure()
    for r in rows:
        t = r.get("test")
        if t and t.get("roc_curve"):
            fig.add_trace(go.Scatter(x=t["roc_curve"]["fpr"], y=t["roc_curve"]["tpr"], mode="lines",
                                     name=f"{r['model']} (AUC {t['roc_auc']:.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="#999"), name="chance"))
    fig.update_layout(title="ROC curves (test)", xaxis_title="False positive rate", yaxis_title="True positive rate")
    plot(fig, key="ml-roc")
with c2:
    with_test = [r for r in rows if r.get("test")]
    if with_test:
        names = [r["model"] for r in with_test]
        pick = st.selectbox("Confusion matrix (test)", names)
        cm = next(r["test"]["confusion_matrix"] for r in with_test if r["model"] == pick)
        fig = go.Figure(go.Heatmap(z=cm, x=["Pred BENIGN", "Pred MALICIOUS"], y=["True BENIGN", "True MALICIOUS"],
                                   text=cm, texttemplate="%{text}", colorscale="Teal", showscale=False))
        fig.update_layout(title=f"{pick}", yaxis=dict(autorange="reversed"))
        plot(fig, key="ml-cm")
    else:
        st.info("Run `python -m trustai evaluate` to score the models on the test split.")

sel = svc.paths.reports / "model_selection.json"
if sel.exists():
    s = json.loads(sel.read_text(encoding="utf-8"))
    st.subheader("Selected for production")
    st.success(f"**{s['selected']}**")
    for rule in s["rules"]:
        st.markdown(f"- {rule}")

st.subheader("External validation (deepset/prompt-injections)")
ext = svc.model_info()["external"] if svc.model_ready() else None
if not ext:
    st.info("Run `python -m trustai external`.")
else:
    m = ext["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Macro-F1", f"{m['f1_macro']:.3f}")
    c2.metric("Malicious recall", pct(m["recall_malicious"]))
    c3.metric("False positive rate", pct(m["false_positive_rate"]))
    c4.metric("ROC-AUC", num(m["roc_auc"], 3))
    lang = ext.get("by_language_diagnostic") or {}
    if lang:
        fig = go.Figure(go.Bar(x=list(lang), y=[v["false_positive_rate"] for v in lang.values()], marker_color=C_BASE))
        fig.update_layout(title="Benign prompts flagged, by detected language (diagnostic)", yaxis=dict(tickformat=".0%"))
        plot(fig, key="ml-lang")
    st.caption("Diagnostic computed after seeing the overall result, with a crude language heuristic. "
               "Deepset mixes English and German and was built differently from the training data; "
               "a gap versus the internal test is expected and is the honest generalisation signal.")
