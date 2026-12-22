"""In-memory request latency ring buffer and PSI drift monitoring helpers (Day 24)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import threading
from typing import Any

# Policy Section 11 (R-11.1): PSI >= 0.10 watch alert, PSI >= 0.25 investigation alert.
PSI_WARN_THRESHOLD = 0.10
PSI_ALERT_THRESHOLD = 0.25
PSI_EPSILON = 1e-4


@dataclass(frozen=True)
class LatencySample:
    route: str
    status: int
    latency_ms: float
    cold_start: bool


class LatencyRingBuffer:
    """Thread-safe per-process ring buffer of recent API request latencies (excludes /health)."""

    def __init__(self, max_entries: int = 2000) -> None:
        self._samples: deque[LatencySample] = deque(maxlen=max_entries)
        self._score_durations_ms: deque[float] = deque(maxlen=max_entries)
        self._lock = threading.Lock()
        self.started_at_iso = datetime.now(timezone.utc).isoformat()
        self.started_monotonic = os.times().elapsed if hasattr(os, "times") else 0.0

    def record(self, *, route: str, status: int, latency_ms: float, cold_start: bool) -> None:
        if route == "/health":
            return
        with self._lock:
            self._samples.append(
                LatencySample(
                    route=route,
                    status=int(status),
                    latency_ms=float(latency_ms),
                    cold_start=bool(cold_start),
                )
            )

    def record_score_duration(self, duration_ms: float) -> None:
        with self._lock:
            self._score_durations_ms.append(float(duration_ms))

    @staticmethod
    def _percentile(sorted_vals: list[float], pct: float) -> float:
        if not sorted_vals:
            return 0.0
        if len(sorted_vals) == 1:
            return round(sorted_vals[0], 2)
        idx = (len(sorted_vals) - 1) * (pct / 100.0)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return round(sorted_vals[lo], 2)
        frac = idx - lo
        return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 2)

    def snapshot(self, *, uptime_seconds: float) -> dict[str, Any]:
        with self._lock:
            samples = list(self._samples)
            score_durs = sorted(self._score_durations_ms)

        by_route: dict[str, list[LatencySample]] = {}
        total_429 = 0
        for s in samples:
            by_route.setdefault(s.route, []).append(s)
            if s.status == 429:
                total_429 += 1

        routes_out: list[dict[str, Any]] = []
        for route in sorted(by_route):
            items = by_route[route]
            lats = sorted(i.latency_ms for i in items)
            errors = sum(1 for i in items if i.status >= 400)
            count = len(items)
            routes_out.append(
                {
                    "route": route,
                    "count": count,
                    "error_count": errors,
                    "error_rate": round(errors / count, 4) if count else 0.0,
                    "p50_ms": self._percentile(lats, 50.0),
                    "p95_ms": self._percentile(lats, 95.0),
                    "p99_ms": self._percentile(lats, 99.0),
                }
            )

        rss_mb = _read_linux_rss_mb()
        return {
            "scope_note": "In-memory per-process ring buffer (last 2,000 requests, excluding /health); resets on restart.",
            "process_started_at": self.started_at_iso,
            "uptime_seconds": round(max(0.0, uptime_seconds), 1),
            "resident_memory_mb": rss_mb,
            "buffer_size": len(samples),
            "rate_limited_429_count": total_429,
            "scoring_duration_ms": {
                "count": len(score_durs),
                "p50_ms": self._percentile(score_durs, 50.0),
                "p95_ms": self._percentile(score_durs, 95.0),
                "p99_ms": self._percentile(score_durs, 99.0),
            },
            "routes": routes_out,
        }


def _read_linux_rss_mb() -> float | None:
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        return None
    try:
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    kb = float(parts[1])
                    return round(kb / 1024.0, 1)
    except OSError:
        return None
    return None


def compute_psi(
    reference_props: list[float],
    current_props: list[float],
    *,
    eps: float = PSI_EPSILON,
) -> tuple[float, list[float]]:
    """Compute Population Stability Index sum((cur - ref) * ln(cur / ref)) with epsilon smoothing."""
    if len(reference_props) != len(current_props) or not reference_props:
        raise ValueError("Reference and current proportion vectors must be non-empty and equal length.")

    contributions: list[float] = []
    total = 0.0
    for ref_raw, cur_raw in zip(reference_props, current_props):
        ref = max(float(ref_raw), eps)
        cur = max(float(cur_raw), eps)
        contrib = (cur - ref) * math.log(cur / ref)
        contributions.append(contrib)
        total += contrib
    return total, contributions


def classify_psi(
    psi_value: float,
    *,
    warn_threshold: float = PSI_WARN_THRESHOLD,
    alert_threshold: float = PSI_ALERT_THRESHOLD,
) -> str:
    if psi_value >= alert_threshold:
        return "alert"
    if psi_value >= warn_threshold:
        return "warn"
    return "ok"


def _bin_counts_for_values(values: list[float | None], edges: list[float]) -> tuple[list[int], int]:
    """Bucket values into len(edges)-1 intervals plus a trailing missing bin."""
    n_bins = max(1, len(edges) - 1)
    counts = [0] * n_bins
    missing = 0
    for raw in values:
        if raw is None or (isinstance(raw, float) and not math.isfinite(raw)):
            missing += 1
            continue
        v = float(raw)
        placed = False
        for idx in range(n_bins):
            hi = edges[idx + 1]
            is_last = idx == n_bins - 1
            if is_last or v <= hi:
                counts[idx] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    return counts, missing


def _bin_label(edges: list[float], idx: int, n_numeric_bins: int) -> str:
    if idx == n_numeric_bins:
        return "missing"
    lo = edges[idx]
    hi = edges[idx + 1]
    return f"[{lo:.4g}, {hi:.4g}]"


def load_drift_reference(model_dir: Path | None, default_root: Path) -> dict[str, Any] | None:
    """Load drift_reference.json from active MODEL_DIR or fallback models/ / artifacts/."""
    candidates: list[Path] = []
    if model_dir is not None:
        candidates.append(Path(model_dir) / "drift_reference.json")
    candidates.append(default_root / "models" / "drift_reference.json")
    candidates.append(default_root / "artifacts" / "drift_reference.json")
    for p in candidates:
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "features" in data and "score" in data:
                    return data
            except Exception:
                return None
    return None


def compute_drift_report(
    *,
    reference: dict[str, Any] | None,
    observations: list[dict[str, Any]],
    min_samples: int = 30,
    warn_threshold: float = PSI_WARN_THRESHOLD,
    alert_threshold: float = PSI_ALERT_THRESHOLD,
) -> dict[str, Any]:
    """Compute per-feature + score PSI and zone mix against reference distribution."""
    sample_size = len(observations)
    if reference is None:
        return {
            "status": "reference_unavailable",
            "message": "drift_reference.json is not available in MODEL_DIR.",
            "sample_size": sample_size,
            "min_samples": min_samples,
            "warn_threshold": warn_threshold,
            "alert_threshold": alert_threshold,
            "policy_rule_id": "R-11.1",
            "demo_caveat": (
                "Live demo traffic uses fictional applicants supplying ~13 of 205 model inputs; "
                "large PSI values are expected and demonstrate the monitor rather than a model defect."
            ),
            "zone_mix": None,
            "score_drift": None,
            "features": [],
        }

    ref_zones = reference.get("zone_mix") or {}
    cur_zone_counts = {"low": 0, "medium": 0, "high": 0}
    for obs in observations:
        z = str(obs.get("zone", "")).lower()
        if z in cur_zone_counts:
            cur_zone_counts[z] += 1

    zone_mix = {
        "current_counts": cur_zone_counts,
        "current_proportions": {
            z: round(cur_zone_counts[z] / sample_size, 4) if sample_size else 0.0
            for z in ("low", "medium", "high")
        },
        "reference_proportions": {
            z: round(float(ref_zones.get(z, 0.0)), 4)
            for z in ("low", "medium", "high")
        },
    }

    if sample_size < min_samples:
        return {
            "status": "insufficient_data",
            "message": f"Insufficient data: {sample_size} scored observations recorded (minimum {min_samples} required).",
            "sample_size": sample_size,
            "min_samples": min_samples,
            "warn_threshold": warn_threshold,
            "alert_threshold": alert_threshold,
            "policy_rule_id": "R-11.1",
            "demo_caveat": (
                "Live demo traffic uses fictional applicants supplying ~13 of 205 model inputs; "
                "large PSI values are expected and demonstrate the monitor rather than a model defect."
            ),
            "zone_mix": zone_mix,
            "score_drift": None,
            "features": [],
        }

    def _eval_one(name: str, spec: dict[str, Any], values: list[float | None]) -> dict[str, Any]:
        edges = [float(x) for x in spec["edges"]]
        ref_props = [float(x) for x in spec["proportions"]]
        counts, missing = _bin_counts_for_values(values, edges)
        n_numeric = len(counts)
        cur_counts_all = [*counts, missing] if len(ref_props) == n_numeric + 1 else counts
        cur_props = [c / sample_size for c in cur_counts_all]
        psi_val, contribs = compute_psi(ref_props, cur_props)
        top_idx = sorted(range(len(contribs)), key=lambda i: contribs[i], reverse=True)[:3]
        top_bins = [
            {
                "bin": _bin_label(edges, idx, n_numeric),
                "reference_prop": round(ref_props[idx], 4),
                "current_prop": round(cur_props[idx], 4),
                "contribution": round(contribs[idx], 4),
            }
            for idx in top_idx
        ]
        return {
            "name": name,
            "psi": round(psi_val, 4),
            "status": classify_psi(psi_val, warn_threshold=warn_threshold, alert_threshold=alert_threshold),
            "sample_size": sample_size,
            "missing_count": missing,
            "top_contributing_bins": top_bins,
        }

    score_vals = [
        float(obs["calibrated_probability"]) if obs.get("calibrated_probability") is not None else None
        for obs in observations
    ]
    score_drift = _eval_one("calibrated_probability", reference["score"], score_vals)

    features_out: list[dict[str, Any]] = []
    for feat_name, feat_spec in (reference.get("features") or {}).items():
        vals = [
            float(obs["inputs"][feat_name])
            if isinstance(obs.get("inputs"), dict) and obs["inputs"].get(feat_name) is not None
            else None
            for obs in observations
        ]
        features_out.append(_eval_one(feat_name, feat_spec, vals))

    overall = "ok"
    all_statuses = [score_drift["status"], *[f["status"] for f in features_out]]
    if "alert" in all_statuses:
        overall = "alert"
    elif "warn" in all_statuses:
        overall = "warn"

    return {
        "status": overall,
        "message": "PSI computed against frozen training reference.",
        "sample_size": sample_size,
        "min_samples": min_samples,
        "warn_threshold": warn_threshold,
        "alert_threshold": alert_threshold,
        "policy_rule_id": "R-11.1",
        "demo_caveat": (
            "Live demo traffic uses fictional applicants supplying ~13 of 205 model inputs; "
            "large PSI values are expected and demonstrate the monitor rather than a model defect."
        ),
        "zone_mix": zone_mix,
        "score_drift": score_drift,
        "features": features_out,
    }


def extract_monitored_drift_inputs(
    *,
    model_inputs: dict[str, Any] | None,
    requested_loan_amount: float,
    declared_monthly_income: float,
    verified_net_salary: float | None,
    loan_term_months: int,
    employment_years: float,
) -> dict[str, float | None]:
    """Extract only numeric mapped model inputs (no PII, no document text) for PSI drift."""
    mi = model_inputs or {}

    def _num(val: Any) -> float | None:
        if val is None:
            return None
        try:
            f = float(val)
            return f if math.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    amt_credit = _num(requested_loan_amount)
    monthly = _num(verified_net_salary) if verified_net_salary is not None else _num(declared_monthly_income)
    amt_income = (monthly * 12.0) if monthly is not None else None
    amt_annuity = (
        (amt_credit / float(loan_term_months)) * 1.10
        if (amt_credit is not None and loan_term_months > 0)
        else None
    )
    days_employed = (-float(employment_years) * 365.25) if math.isfinite(float(employment_years)) else None
    bu_loans = _num(mi.get("bureau_loans_count"))
    bu_active = _num(mi.get("active_credit_lines"))

    return {
        "EXT_SOURCE_1": _num(mi.get("ext_source_1")),
        "EXT_SOURCE_2": _num(mi.get("ext_source_2")),
        "EXT_SOURCE_3": _num(mi.get("ext_source_3")),
        "CC_UTILIZATION_MEAN_12M": _num(mi.get("credit_utilization")),
        "INS_LATE_SHARE_365D": _num(mi.get("late_payment_share")),
        "PA_N_REFUSED": _num(mi.get("previous_refusals")),
        "BU_BUREAU_LOANS": bu_loans,
        "BU_N_ACTIVE": bu_active,
        "AMT_CREDIT": amt_credit,
        "AMT_INCOME_TOTAL": amt_income,
        "AMT_ANNUITY": amt_annuity,
        "DAYS_EMPLOYED": days_employed,
        "CREDIT_INCOME": (amt_credit / amt_income) if (amt_credit and amt_income and amt_income > 0) else None,
        "ANNUITY_INCOME": (amt_annuity / amt_income) if (amt_annuity and amt_income and amt_income > 0) else None,
        "TERM": (amt_credit / amt_annuity) if (amt_credit and amt_annuity and amt_annuity > 0) else None,
        "BU_ACTIVE_RATIO": (bu_active / bu_loans) if (bu_active is not None and bu_loans and bu_loans > 0) else None,
    }
