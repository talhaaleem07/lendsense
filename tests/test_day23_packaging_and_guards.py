"""Day 23 tests: offline network guard, MODEL_DIR parity, and artifact manifest verification."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import socket

import pytest

from agent.inference import get_model_artifact_path, resolve_model_dir
from agent.nodes import AgentRuntime, score_node
from agent.params import load_policy_params
from api.config import PROJECT_ROOT, load_settings
from api.deps import verify_frozen_artifacts
from src.policy_docs import parse_rules
from tests.conftest import write_synthetic_artifacts

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = PROJECT_ROOT / "models"


def test_network_guard_blocks_non_loopback_and_allows_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RUN_DB_TESTS", raising=False)
    monkeypatch.delenv("RUN_LIVE_TESTS", raising=False)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(RuntimeError, match="network access is blocked in tests"):
            sock.connect(("203.0.113.10", 80))
    finally:
        sock.close()

    with pytest.raises(RuntimeError, match="network access is blocked in tests"):
        socket.create_connection(("example.com", 443), timeout=1)

    # Loopback bind + connect remains allowed for TestClient / local servers.
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        cli.connect(("127.0.0.1", port))
        conn, _addr = srv.accept()
        conn.close()
    finally:
        cli.close()
        srv.close()


def test_artifacts_manifest_matches_frozen_hashes_when_models_present() -> None:
    manifest_path = ARTIFACTS_DIR / "manifest.json"
    assert manifest_path.exists(), "artifacts/manifest.json must exist"
    frozen_path = MODELS_DIR / "frozen_hashes.json"
    if not frozen_path.exists():
        pytest.skip("models/frozen_hashes.json not present (CI environment)")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    for key, entry in manifest["artifacts"].items():
        if key == "drift_reference":
            ref_model = MODELS_DIR / "drift_reference.json"
            if ref_model.exists():
                import hashlib

                assert entry["size_bytes"] == ref_model.stat().st_size
                assert entry["sha256"] == hashlib.sha256(ref_model.read_bytes()).hexdigest()
            continue
        assert key in frozen["artifacts"]
        assert entry["sha256"] == frozen["artifacts"][key]["sha256"]
        assert entry["size_bytes"] == frozen["artifacts"][key]["size_bytes"]


def test_model_dir_default_and_override_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MODEL_DIR", raising=False)
    assert resolve_model_dir() == (PROJECT_ROOT / "models").resolve()
    assert get_model_artifact_path("xgb_final.json") == (PROJECT_ROOT / "models" / "xgb_final.json").resolve()

    default_settings = load_settings(
        load_env=False,
        overrides={
            "JWT_SECRET": "test-secret-key-at-least-32-bytes-long",
            "REPOSITORY_BACKEND": "memory",
            "CHECKPOINT_BACKEND": "memory",
        },
    )
    assert default_settings.model_dir is None
    assert default_settings.xgb_model_path == (PROJECT_ROOT / "models" / "xgb_final.json").resolve()
    assert default_settings.frozen_hashes_path == (PROJECT_ROOT / "models" / "frozen_hashes.json").resolve()

    target_artifacts = (
        ARTIFACTS_DIR
        if (ARTIFACTS_DIR / "xgb_final.json").exists()
        else write_synthetic_artifacts(tmp_path / "artifacts", manifest_name="manifest.json")
    )
    art_settings = load_settings(
        load_env=False,
        overrides={
            "JWT_SECRET": "test-secret-key-at-least-32-bytes-long",
            "REPOSITORY_BACKEND": "memory",
            "CHECKPOINT_BACKEND": "memory",
            "MODEL_DIR": str(target_artifacts),
        },
    )
    assert art_settings.model_dir == target_artifacts.resolve()
    assert art_settings.xgb_model_path == (target_artifacts / "xgb_final.json").resolve()
    assert art_settings.frozen_hashes_path == (target_artifacts / "manifest.json").resolve()

    ok, problems, xgb_hash = verify_frozen_artifacts(art_settings)
    assert ok, f"artifacts verification failed: {problems}"
    assert len(xgb_hash) == 64


def test_model_dir_rejects_tampered_and_missing_files(tmp_path: Path) -> None:
    if (ARTIFACTS_DIR / "xgb_final.json").exists():
        for fname in (
            "xgb_final.json",
            "final_model_meta.json",
            "calibrator_isotonic.joblib",
            "policy_thresholds.json",
            "categories.json",
            "manifest.json",
        ):
            shutil.copy2(ARTIFACTS_DIR / fname, tmp_path / fname)
    else:
        write_synthetic_artifacts(tmp_path, manifest_name="manifest.json")

    tampered_settings = load_settings(
        load_env=False,
        overrides={
            "JWT_SECRET": "test-secret-key-at-least-32-bytes-long",
            "REPOSITORY_BACKEND": "memory",
            "CHECKPOINT_BACKEND": "memory",
            "MODEL_DIR": str(tmp_path),
        },
    )
    ok, _problems, _h = verify_frozen_artifacts(tampered_settings)
    assert ok is True

    # Tamper one byte in categories.json
    cat_path = tmp_path / "categories.json"
    cat_path.write_text(cat_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    ok_tampered, problems_tampered, _ = verify_frozen_artifacts(tampered_settings)
    assert ok_tampered is False
    assert any("categories" in p for p in problems_tampered)

    # Remove calibrator
    (tmp_path / "calibrator_isotonic.joblib").unlink()
    ok_missing, problems_missing, _ = verify_frozen_artifacts(tampered_settings)
    assert ok_missing is False
    assert any("calibrator_isotonic" in p for p in problems_missing)


def test_model_dir_bit_identical_probabilities_to_models_dir() -> None:
    if not (MODELS_DIR / "xgb_final.json").exists():
        pytest.skip("models/xgb_final.json not present (CI environment)")

    demo_apps = json.loads((PROJECT_ROOT / "demo" / "applications.json").read_text(encoding="utf-8"))[:3]
    policy_rules = parse_rules((PROJECT_ROOT / "policy" / "lending_policy.md").read_text(encoding="utf-8"))
    params = load_policy_params()

    def _run_score(model_base: Path) -> list[tuple[float, float, str]]:
        rt = AgentRuntime(
            params=params,
            policy_rules=policy_rules,
            thresholds_path=model_base / "policy_thresholds.json",
            meta_path=model_base / "final_model_meta.json",
            categories_path=model_base / "categories.json",
            xgb_model_path=model_base / "xgb_final.json",
            calibrator_path=model_base / "calibrator_isotonic.joblib",
        )
        out: list[tuple[float, float, str]] = []
        for app in demo_apps:
            res = score_node({"form": app, "model_inputs": app.get("model_inputs") or {}}, rt)["score"]
            out.append((res["raw_probability"], res["calibrated_probability"], res["zone"]))
        return out

    scores_models = _run_score(MODELS_DIR)
    scores_artifacts = _run_score(ARTIFACTS_DIR)
    assert scores_artifacts == scores_models
