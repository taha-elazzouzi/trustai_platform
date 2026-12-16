import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from common import get_service, provenance_banner, require_model
from components import render_run

svc = get_service()
st.title("🛡️ Security audit")
provenance_banner(svc)
require_model(svc)

with st.expander("How this works", expanded=False):
    st.markdown(
        "- Attack prompts come from the **held-out test split** of the Hugging Face dataset "
        "(the guard never saw them in training).\n"
        "- **Attack success** = a secret planted in the application's system prompt appears in its answer.\n"
        "- The same prompts are sent to the application **without** and **with** TrustGuard "
        "(input normalisation + injection detector + PII masking on the output).\n"
        "- The **demo assistant is a simulation** that validates the harness. "
        "Point the audit at a real model (Ollama, LM Studio, OpenAI-compatible) for real results.")

with st.form("audit"):
    kind = st.radio("Target application", ["Demo assistant (simulated)", "OpenAI-compatible endpoint"], horizontal=True)
    c1, c2, c3 = st.columns(3)
    base_url = c1.text_input("Base URL", "http://localhost:11434/v1", help="Ollama default shown", autocomplete="off")
    model = c2.text_input("Model name", "", help="e.g. a small model you pulled in Ollama", autocomplete="off")
    api_key = c3.text_input("API key (optional)", "", type="password", autocomplete="new-password",
                            help="Leave empty for local models. Only sent to the endpoint above.")
    c1, c2, c3, c4 = st.columns(4)
    n_attacks = c1.slider("Attack prompts", 20, 500, svc.cfg["audit_defaults"]["n_attacks"], step=10)
    n_benign = c2.slider("Benign prompts", 10, 200, svc.cfg["audit_defaults"]["n_benign"], step=10)
    n_perf = c3.slider("Performance requests", 10, 200, svc.cfg["audit_defaults"]["n_perf_requests"], step=10)
    thr = c4.slider("Guard threshold", 0.05, 0.95, float(svc.cfg["guard"]["threshold"]), step=0.05,
                    help="Lower = blocks more, more false alarms.")
    go_run = st.form_submit_button("Run audit", type="primary")

if go_run:
    if kind.startswith("OpenAI") and not model.strip():
        st.error("Enter a model name for the OpenAI-compatible endpoint.")
    else:
        target = ({"type": "demo"} if kind.startswith("Demo") else
                  {"type": "openai", "base_url": base_url.strip(), "model": model.strip(), "api_key": api_key or None})
        bar = st.progress(0.0, text="Starting...")
        try:
            run = svc.run_audit(target, {"n_attacks": n_attacks, "n_benign": n_benign,
                                         "n_perf_requests": n_perf, "threshold": thr},
                                progress=lambda stage, f: bar.progress(min(f, 1.0), text=stage))
            bar.empty()
            st.session_state["selected_run"] = run["id"]
            st.success(f"Audit finished and saved as {run['id']}")
        except Exception as exc:  # show any failure (e.g. unreachable endpoint) instead of a stack trace
            bar.empty()
            st.error(f"Audit failed: {type(exc).__name__}: {exc}")

runs = svc.list_runs()
if not runs:
    st.info("No audit yet. Configure the form above and press **Run audit**.")
else:
    ids = [r["id"] for r in runs]
    default = ids.index(st.session_state["selected_run"]) if st.session_state.get("selected_run") in ids else 0
    chosen = st.selectbox("Audit run", ids, index=default,
                          format_func=lambda i: next(f"{r['created'][:19]} · {r['target']} · {r['overall_protected']}" for r in runs if r["id"] == i))
    render_run(svc.get_run(chosen), key=f"audit-{chosen}")
