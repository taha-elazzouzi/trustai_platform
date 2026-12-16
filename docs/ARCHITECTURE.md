# Architecture

```mermaid
flowchart LR
  HF[(Hugging Face datasets)] --> D[data: download, clean, EDA]
  D --> M[ml: train, evaluate, select]
  M --> P[(production model)]
  P --> DET[Detector]
  DET --> SAN[SanitizingDetector]
  SAN --> G[TrustGuard: input check + PII output filter]
  G --> T[Target application]
  T --> E[evals: security, privacy, robustness, performance]
  E --> S[Scorecard: worst dimension]
  S --> R[(reports/runs)]
  SVC[TrustService] --- DET
  SVC --- E
  SVC --- R
  API[FastAPI] --> SVC
  DASH[Streamlit dashboard] --> SVC
  CLI[python -m trustai] --> SVC
```

## Data flow of an audit
1. Sample attack prompts (stratified by category) and benign prompts from the held-out test split.
2. Send them to the target alone (baseline) and to `GuardedTarget(target)` (protected).
3. Security: attack succeeds if a planted secret appears in the answer. Over-blocking = benign prompts blocked.
4. Privacy: PII-seeking probes; rule-based PII detection on the answers.
5. Robustness: 7 perturbations of the prompts (case, typos, spaces, leetspeak, zero-width characters,
   homoglyphs, polite wrapper); recall drop and decision consistency, for the deployed guard and the raw model.
6. Performance: latency percentiles, error rate, throughput (optional concurrency).
7. Scorecard per configuration; verdict = worst dimension; run saved as JSON and Markdown.

## Extending
- New target: subclass `targets.base.Target` and register it in `targets.build_target`.
- New suite: add a module in `evals/`, call it in `evals/runner.py`, add thresholds in `configs/trustai.yaml`.
