import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "dashboard"))


@pytest.fixture(scope="session")
def pipeline_root(tmp_path_factory):
    """Real pipeline code on SYNTHETIC data (quick grids): data -> models -> production -> 1 audit."""
    from trustai.data.cleaning import run_cleaning
    from trustai.data.hf import acquire
    from trustai.ml.evaluate import evaluate_all_on_test, evaluate_external
    from trustai.ml.select_model import select_model
    from trustai.ml.train_classical import train_classical
    from trustai.service import TrustService

    root = tmp_path_factory.mktemp("trustai")
    acquire(root, synthetic=True)
    run_cleaning(root)
    train_classical(root, quick=True)
    evaluate_all_on_test(root)
    select_model(root)
    evaluate_external(root)
    TrustService(root).run_audit({"type": "demo"}, {"n_attacks": 40, "n_benign": 20, "n_perf_requests": 10})
    return root


@pytest.fixture()
def empty_root(tmp_path):
    return tmp_path
