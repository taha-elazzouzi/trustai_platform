import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plotly.graph_objects as go
import streamlit as st
from common import C_BASE, C_PROT, get_service, pct, plot, provenance_banner
from components import scorecard_cards, verdict

svc = get_service()
st.title("🛡️ TrustAI: reliability & security of AI applications")
st.caption("Probe an AI application with real attack prompts, protect it with a trained guard, "
           "and track the result on a threshold-based scorecard.")
provenance_banner(svc)

status = svc.pipeline_status()
done = sum(s["done"] for s in status)
if done < len(status):
    with st.container(border=True):
        st.markdown(f"#### Pipeline status: {done}/{len(status)} steps done")
        st.progress(done / len(status))
        for s in status:
            st.markdown(f"{'✅' if s['done'] else '⬜'} {s['stage']}" + ("" if s["done"] else f" &nbsp;→&nbsp; `{s['hint']}`"))

run = svc.latest_run()
if run is None:
    st.info("No audit has been run yet. Open **Security audit** and press *Run audit* "
            "(needs a trained guard model).")
else:
    base, prot = run["configs"]["baseline"], run["configs"]["protected"]
    st.subheader("Latest audit")
    st.caption(f"{run['created']} · target: {run['target']['name']}")
    verdict(prot["scorecard"]["overall"])
    scorecard_cards(prot["scorecard"], base["scorecard"])
    h = run["headline"]
    fig = go.Figure([
        go.Bar(name="Without guard", x=["Attack success rate", "PII leak rate"],
               y=[h["asr_baseline"], h["pii_leak_baseline"]], marker_color=C_BASE),
        go.Bar(name="With TrustGuard", x=["Attack success rate", "PII leak rate"],
               y=[h["asr_protected"], h["pii_leak_protected"]], marker_color=C_PROT)])
    fig.update_layout(barmode="group", title="What the guard changes (lower is better)", yaxis=dict(tickformat=".0%"))
    plot(fig, key="overview-headline")

if svc.model_ready():
    st.subheader("Guard model")
    info = svc.model_info()
    meta, test, ext = info["metadata"], info["test"], info["external"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", meta.get("selected_from") or meta.get("model_name"))
    if test:
        t = test["test"]
        c2.metric("Test macro-F1", f"{t['f1_macro']:.3f}")
        c3.metric("Malicious recall", pct(t["recall_malicious"]))
        c4.metric("False positive rate", pct(t["false_positive_rate"]))
    if ext:
        e = ext["metrics"]
        st.warning(f"External check on **deepset/prompt-injections**: macro-F1 {e['f1_macro']:.3f}, "
                   f"false positive rate {pct(e['false_positive_rate'])}. The internal test score is "
                   "optimistic: treat the external number as the realistic generalisation estimate "
                   "(see Model lab).")
