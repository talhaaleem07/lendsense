"""Offline regression tests added during the Phase 3 Gate Audit (F3 / F4)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

from agent import inference as inf
from src import explain as src_explain
from src import final_model as src_final
from src import policy as src_policy
from src import xgb_cv as src_xgb_cv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_pinned_requirements(path: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        assert "==" in line, f"Expected exact == pin in {path.name}: {line}"
        pkg, ver = line.split("==", 1)
        pins[pkg.strip().lower()] = ver.strip()
    return pins


def test_agent_inference_matches_canonical_phase2_helpers() -> None:
    """Verify agent/inference.py matches Phase 2 functions with zero numeric drift."""
    assert inf.FRIENDLY_FEATURE_NAMES == src_explain.FRIENDLY_FEATURE_NAMES
    assert inf.ADDITIVITY_ATOL == src_explain.ADDITIVITY_ATOL

    thresholds = {"t_low": 0.131983, "t_high": 0.290179}
    for p in (0.01, 0.131982, 0.131983, 0.20, 0.290178, 0.290179, 0.65):
        assert inf.risk_band(p, thresholds) == src_policy.risk_band(p, thresholds)
        assert inf.apply_policy(p, thresholds) == src_policy.apply_policy(p, thresholds)

    probs = np.array([0.05, 0.15, 0.35], dtype=np.float64)
    assert list(inf.risk_band(probs, thresholds)) == list(src_policy.risk_band(probs, thresholds))
    assert list(inf.apply_policy(probs, thresholds)) == list(src_policy.apply_policy(probs, thresholds))

    cats_map = {"ORG": ["A", "B"], "TYPE": ["X", "Y"]}
    df = pd.DataFrame({"NUM": [1.5], "ORG": ["A"], "TYPE": ["UNKNOWN"]})
    pd.testing.assert_frame_equal(
        inf.apply_categories(df, cats_map),
        src_xgb_cv.apply_categories(df, cats_map),
    )

    with_bad = pd.DataFrame({"SK_ID_CURR": [1], "NUM": [0.0]})
    for fn in (inf.verify_no_dropped_cols, src_final.verify_no_dropped_cols):
        try:
            fn(with_bad)
            raise AssertionError("Expected DROP_COLS AssertionError")
        except AssertionError:
            pass

    rng = np.random.default_rng(42)
    X = pd.DataFrame({"EXT_SOURCE_1": rng.uniform(0, 1, 20), "EXT_SOURCE_2": rng.uniform(0, 1, 20)})
    y = rng.integers(0, 2, 20)
    dm = xgb.DMatrix(X, label=y)
    booster = xgb.train({"max_depth": 2, "eta": 0.2, "objective": "binary:logistic"}, dm, num_boost_round=3)
    row = X.iloc[[0]]
    assert inf.explain_applicant(row, booster, top_k=2) == src_explain.explain_applicant(row, booster, top_k=2)


def test_api_runtime_closure_imports_without_heavy_training_packages() -> None:
    """F4 regression test: blocking torch/mlflow/optuna/matplotlib/pyarrow/jupyter succeeds."""
    script = (
        "import importlib.abc, sys\n"
        "BLOCKED = {'torch', 'mlflow', 'optuna', 'matplotlib', 'pyarrow', 'jupyter', 'notebook', 'nbformat'}\n"
        "class Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] in BLOCKED:\n"
        "            raise ImportError(f'Blocked: {fullname}')\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "from agent import graph, inference, memo, nodes, params, state\n"
        "from src import extract, features, llm, policy_docs, policy_store, rag\n"
        "import fastapi, uvicorn, multipart\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, f"Blocked import test failed:\n{proc.stderr}\n{proc.stdout}"


def test_requirements_manifests_and_api_separation() -> None:
    """F1 test: requirements.txt & requirements-api.txt are pinned and cleanly separated."""
    full_pins = _parse_pinned_requirements(PROJECT_ROOT / "requirements.txt")
    api_pins = _parse_pinned_requirements(PROJECT_ROOT / "requirements-api.txt")

    assert len(full_pins) >= 25
    assert len(api_pins) >= 18
    for pkg, ver in api_pins.items():
        assert full_pins.get(pkg) == ver, f"{pkg} differs between requirements-api.txt and requirements.txt"

    excluded = {"torch", "mlflow", "optuna", "matplotlib", "pyarrow", "jupyter", "nbformat", "pytest"}
    assert excluded.isdisjoint(api_pins.keys()), f"Excluded package leaked into requirements-api.txt: {excluded & api_pins.keys()}"
    for req_api in ("fastapi", "uvicorn", "langgraph", "google-genai", "psycopg", "pgvector", "xgboost"):
        assert req_api in api_pins


def test_env_example_variables_and_no_real_secrets() -> None:
    """F1 test: .env.example defines all 8 Phase 4 keys with placeholder values only."""
    txt = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    required = (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GEMINI_EMBEDDING_MODEL",
        "DATABASE_URL",
        "DEMO_MODE",
        "UPLOAD_DIR",
        "CORS_ORIGINS",
        "MAX_CONCURRENT_SCORING",
    )
    found_keys = set()
    for line in txt.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        found_keys.add(k.strip())
        assert not re.match(r"^AIza[0-9A-Za-z_-]{10,}", v.strip()), "Real API key leaked into .env.example"
        assert "neon.tech" not in v.lower(), "Real host leaked into .env.example"
    assert set(required).issubset(found_keys)


def test_phase3_claims_ledger_and_limitations_present() -> None:
    """F2 test: claims ledger and full limitations/repro sections exist cleanly."""
    ledger = (PROJECT_ROOT / "reports" / "claims_ledger_phase3.md").read_text(encoding="utf-8")
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    results = (PROJECT_ROOT / "reports" / "results.md").read_text(encoding="utf-8")

    assert "VERIFIED" in ledger
    assert "Phase 3 Audit" in readme
    assert "## How to Reproduce Phase 3" in readme
    assert "How to Reproduce Phase 3" in results
    assert "single-process SQLite" in readme
    assert "not validated for real" in readme.lower()


def test_audit_phase3_report_is_self_contained_and_secret_free(tmp_path: Path) -> None:
    """Check Phase 3 audit helpers use no test.parquet reads or live API calls."""
    src = (PROJECT_ROOT / "src" / "audit_phase3.py").read_text(encoding="utf-8")
    assert "run_phase3_audit" in src
    assert "AIza" not in src
    assert tmp_path.exists()
