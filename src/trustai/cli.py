"""python -m trustai <command>   (see README.md)"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

COMMANDS = ["doctor", "download", "eda", "clean", "train-classical", "train-transformer", "evaluate", "select",
            "external", "audit", "serve", "dashboard", "all"]


_NOISY = {"roc_curve", "fpr", "tpr", "all_candidates", "latencies_ms"}


def _brief(obj):
    """Drop bulky curve/point lists from what is printed (full data stays in the saved JSON files)."""
    if isinstance(obj, dict):
        return {k: _brief(v) for k, v in obj.items() if k not in _NOISY}
    if isinstance(obj, list):
        return [_brief(v) for v in obj]
    return obj


def _doctor(root: Path) -> str:
    from .service import TrustService
    from .utils import env_info

    info = env_info()
    lines = ["Environment", f"  python {info['python']} on {info['platform']}",
             f"  scikit-learn {info['scikit_learn']}, torch {info.get('torch')}"]
    if info.get("torch") is None:
        lines.append("  ! PyTorch is not installed (only needed for DistilBERT)")
    elif info.get("cuda_available"):
        lines.append(f"  OK GPU: {info.get('gpu')} ({info.get('gpu_total_mem_gb')} GB)")
    else:
        lines += ["  ! PyTorch cannot see a GPU (CPU-only build installed). Fix:",
                  "      pip uninstall -y torch",
                  "      pip install torch --index-url https://download.pytorch.org/whl/cu128"]
    lines += ["", "Pipeline"]
    for st in TrustService(root).pipeline_status():
        lines.append(f"  {'[x]' if st['done'] else '[ ]'} {st['stage']}" + ("" if st["done"] else f"   ->  {st['hint']}"))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="trustai", description="TrustAI platform")
    ap.add_argument("command", choices=COMMANDS)
    ap.add_argument("--root", default=".")
    ap.add_argument("--config", default="core", help="neuralchemy configuration (core or full)")
    ap.add_argument("--local-dir", help="local neuralchemy files instead of Hugging Face")
    ap.add_argument("--deepset-dir", help="local deepset files instead of Hugging Face")
    ap.add_argument("--synthetic", action="store_true", help="SYNTHETIC smoke-test data only")
    ap.add_argument("--quick", action="store_true", help="reduced grids (smoke test, not for results)")
    ap.add_argument("--models", nargs="*", choices=["logistic_regression", "linear_svm", "random_forest"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--skip-transformer", action="store_true")
    ap.add_argument("--target", choices=["demo", "openai"], default="demo")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--model", help="model name for --target openai")
    ap.add_argument("--api-key")
    ap.add_argument("--n-attacks", type=int)
    ap.add_argument("--n-benign", type=int)
    ap.add_argument("--concurrency", type=int)
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()

    def run(cmd):
        if cmd == "doctor":
            return _doctor(root)
        if cmd == "download":
            from .data.hf import acquire
            return acquire(root, a.config, a.local_dir, a.deepset_dir, a.synthetic)
        if cmd == "eda":
            from .data.eda import run_eda
            return run_eda(root)
        if cmd == "clean":
            from .data.cleaning import run_cleaning
            return run_cleaning(root)
        if cmd == "train-classical":
            from .ml.train_classical import train_classical
            return train_classical(root, a.models, a.quick)
        if cmd == "train-transformer":
            from .ml.train_transformer import train_transformer
            return train_transformer(root, epochs=a.epochs, max_length=a.max_length,
                                     batch_size=a.batch_size, grad_accum=a.grad_accum, allow_cpu=a.allow_cpu)
        if cmd == "evaluate":
            from .ml.evaluate import evaluate_all_on_test
            return evaluate_all_on_test(root)
        if cmd == "select":
            from .ml.select_model import select_model
            return select_model(root)
        if cmd == "external":
            from .ml.evaluate import evaluate_external
            return evaluate_external(root)
        if cmd == "audit":
            from .service import TrustService
            svc = TrustService(root)
            target = {"type": a.target, "base_url": a.base_url, "model": a.model, "api_key": a.api_key}
            settings = {k: v for k, v in {"n_attacks": a.n_attacks, "n_benign": a.n_benign,
                                          "perf_concurrency": a.concurrency, "threshold": a.threshold}.items()
                        if v is not None}
            last = {"stage": ""}

            def progress(stage, frac):
                if stage != last["stage"]:
                    last["stage"] = stage
                    print(f"  [{frac * 100:5.1f}%] {stage}", flush=True)

            from .evals.runner import TargetUnavailable
            try:
                run_ = svc.run_audit(target, settings, progress)
            except TargetUnavailable as exc:
                raise SystemExit(f"\nERROR: {exc}")
            md = root / "reports" / "runs" / f"{run_['id']}.md"
            md.write_text(svc.report_markdown(run_), encoding="utf-8")
            print(f"\nReport: {md}")
            return run_["headline"]
        if cmd == "serve":
            import uvicorn
            from .api.main import create_app
            try:
                uvicorn.run(create_app(str(root)), host=a.host, port=a.port)
            except KeyboardInterrupt:
                pass
            return "stopped"
        if cmd == "dashboard":
            app = root / "dashboard" / "app.py"
            if not app.exists():
                raise SystemExit(f"{app} not found. Run from the project folder or pass --root.")
            env = {**os.environ, "TRUSTAI_ROOT": str(root)}
            try:
                subprocess.run([sys.executable, "-m", "streamlit", "run", str(app)], env=env, check=False)
            except KeyboardInterrupt:           # Ctrl+C in the terminal = normal way to stop
                pass
            return "stopped"

    seq = ["download", "eda", "clean", "train-classical"] + \
          ([] if a.skip_transformer else ["train-transformer"]) + ["evaluate", "select", "external", "audit"] \
        if a.command == "all" else [a.command]
    for c in seq:
        print(f"\n=== {c} ===", flush=True)
        res = run(c)
        print(res if isinstance(res, str) else json.dumps(_brief(res), indent=2, default=str)[:3000])


if __name__ == "__main__":
    main()
