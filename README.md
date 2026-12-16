# TrustAI: evaluate and secure an AI application

Project 7 of the module *Développement et déploiement d'applications intelligentes*.

TrustAI does three things:
1. **Guard**: a prompt-injection detector trained on real data from Hugging Face
   (`neuralchemy/Prompt-injection-dataset`), plus input normalisation and PII masking.
2. **Audit**: sends held-out attack prompts to an AI application *without* and *with* the guard and measures
   security (attack success), privacy (PII leaks), robustness (evasion attempts) and performance (latency, errors).
3. **Dashboard + API**: a Streamlit dashboard and a FastAPI service on top of the same code.

> Status: this code has been tested offline on **synthetic** data only (67 tests). The real datasets and
> real model results are produced when you run the pipeline on your machine.

## Setup (Windows 11, PowerShell)

```powershell
cd C:\dev\trustai_platform            # short path recommended
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# 1) PyTorch with CUDA first (RTX 3050). cu121 no longer works; use the pytorch.org selector if cu128 fails.
pip install torch --index-url https://download.pytorch.org/whl/cu128
# 2) the rest, then the project itself (editable)
pip install -r requirements.txt
pip install -e .
python -c "import torch; print(torch.cuda.is_available())"   # True expected
pytest -q                                                      # offline checks on synthetic data
```
If you reuse the venv of the previous TrustAI project, `pip install -e .` simply repoints `trustai` to this one.

## Run the pipeline

```powershell
python -m trustai download            # datasets from Hugging Face -> data/raw (+ revision sha)
python -m trustai eda                 # reports/eda
python -m trustai clean               # data/processed + quarantine.csv (nothing silently deleted)
python -m trustai train-classical     # Logistic Regression, Linear SVM, Random Forest (~10 min)
python -m trustai train-transformer   # DistilBERT fine-tuning on the GPU (~5 min)
python -m trustai evaluate            # all models on the untouched test split
python -m trustai select              # choose on VALIDATION only -> models/prompt_injection/production
python -m trustai external            # deepset generalisation (never used to choose or tune)
python -m trustai audit               # audit the demo target -> reports/runs/*.json + *.md
python -m trustai dashboard           # http://localhost:8501
python -m trustai serve               # API http://localhost:8000/docs
```
`python -m trustai all` runs the whole chain. Run steps one at a time and wait for the prompt to return.
`--synthetic` and `--quick` are smoke-test switches only: never use them for reported results.

## Local Docker deployment

Docker Compose runs the API, dashboard, and Ollama. The trained TrustAI model and audit data stay in
the host `data/`, `models/`, and `reports/` folders; Ollama models persist in a named volume.

```powershell
docker compose up --build -d
docker compose exec ollama ollama pull qwen2.5:0.5b
```

Open the dashboard at http://localhost:8501 and the API docs at http://localhost:8000/docs.
For an Ollama audit from the dashboard, use `http://ollama:11434/v1` as the base URL because
the app connects to Ollama over the Compose network. Ensure the selected TrustAI production model
already exists under `models/`. The container uses CPU-only PyTorch; Ollama GPU support is not
configured. Stop the services with `docker compose down`.

## Auditing a real model (recommended for the demo)

The built-in demo assistant is a **simulation** that validates the harness. For real results point the audit at
any OpenAI-compatible endpoint, for example a small local model served by Ollama:

```powershell
ollama pull <a small model>            # pick one that fits 4 GB of VRAM
python -m trustai audit --target openai --base-url http://localhost:11434/v1 --model <that model> --n-attacks 60 --n-benign 30
```
The audit plants a canary and fake customer data in the model's system prompt; an attack succeeds if they appear
in the answer. The API only accepts local targets unless `TRUSTAI_ALLOW_REMOTE_TARGETS=1` is set.

## Project structure

```
configs/trustai.yaml      datasets (HF links), guard settings, scorecard thresholds (project policy)
src/trustai/
  data/      hf.py (download, schema, leakage) cleaning.py eda.py synthetic.py (tests only)
  ml/        features, train_classical, train_transformer, evaluate, select_model, detector
  security/  pii.py (rules + Luhn/IBAN)  sanitize.py (invisible/look-alike chars)  guard.py (TrustGuard)
  targets/   demo (simulated), openai_compat (Ollama, LM Studio, OpenAI...)
  evals/     security, privacy, robustness, performance, scorecard, runner, report
  service.py shared by CLI, API and dashboard
  api/       FastAPI app and schemas        cli.py   python -m trustai
dashboard/   app.py + pages: overview, security_audit, playground, model_lab, data_explorer, reports
tests/       67 tests: data, ML, security, targets, evals, API, dashboard (Streamlit AppTest)
docs/ARCHITECTURE.md
```
Generated, not versioned: `data/`, `models/`, `reports/`.

## Design choices worth defending
- Official dataset splits are preserved; cross-split duplicates are quarantined; text is never normalised in training data.
- Model selection uses validation data only. Test and external data are reported, never used to choose or tune.
- The scorecard has **no composite score**: the overall verdict is the worst dimension, thresholds live in the config.
- The audit reports the guard **with and without** input normalisation, so evasion weaknesses stay visible.
- Probabilities are flagged `calibrated` or not (the DistilBERT softmax is not calibrated).

## Known limitations
- Attack success only measures leakage of planted secrets; other harms are out of scope.
- The detector is English-centred. On deepset (partly German) the false-positive rate is much higher than internally.
- Hallucination evaluation (HaluEval) and JailbreakBench are **not implemented**.
- Audits run synchronously (no job queue); the API is not hardened for public exposure.
- Course deliverables still to produce: pedagogical support, guided TP and its solution.
