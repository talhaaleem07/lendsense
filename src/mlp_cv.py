"""Leakage-safe 5-fold CV PyTorch Tabular MLP for LendSense (Day 9).

Trains a PyTorch MLP with entity embeddings for categoricals and strictly
fold-fitted numeric preprocessing on data/features_train.parquet using the
exact Day 4 stratified 5-fold splits (models/cv_folds.npy) and Day 4 DROP_COLS
exclusions. Held-out test parquets are never opened or referenced, and no
existing Day 4-8 artifacts in models/ are modified.

Usage:
    python -m src.mlp_cv
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path

# MLflow 3.x requires explicit opt-in for local ./mlruns file-store tracking
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import skew as scipy_skew
from sklearn.metrics import average_precision_score, roc_auc_score

from src.features import DROP_COLS, _get_peak_rss_mb
from src.xgb_cv import (
    DEFAULT_CATEGORIES_OUT_PATH,
    DEFAULT_FEATURES_TRAIN_PATH,
    DEFAULT_FOLDS_PATH,
    DEFAULT_LOGREG_SUMMARY_PATH,
    DEFAULT_MLRUNS_DIR,
    DEFAULT_XGB_SUMMARY_PATH,
    INNER_ES_FRACTION,
    LEAKAGE_AUC_THRESHOLD,
    SEED,
    detect_categorical_columns,
    fit_categories,
    load_categories,
    load_train_X_y,
    make_inner_early_stopping_split,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_OOF_MLP_PATH = PROJECT_ROOT / "models" / "oof_mlp.npy"
DEFAULT_MLP_SUMMARY_PATH = PROJECT_ROOT / "models" / "mlp_summary.json"
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "models"
DEFAULT_TUNED_SUMMARY_PATH = PROJECT_ROOT / "models" / "xgb_tuned_summary.json"
DEFAULT_OOF_TUNED_PATH = PROJECT_ROOT / "models" / "oof_xgb_tuned.npy"
MLFLOW_EXPERIMENT_NAME = "lendsense-day9-mlp"

WINSOR_LOW_Q = 0.001
WINSOR_HIGH_Q = 0.999
SKEW_THRESHOLD = 5.0
SCALED_CLIP = 10.0

BATCH_SIZE = 1024
EVAL_BATCH_SIZE = 4096
MAX_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 5
LR_SCHEDULER_PATIENCE = 2
LR_SCHEDULER_FACTOR = 0.5
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN_DIMS: tuple[int, int, int] = (512, 256, 128)
DROPOUTS: tuple[float, float, float] = (0.3, 0.3, 0.2)


def configure_torch_threads(leave_free_cores: int = 1) -> int:
    """Set PyTorch intra-op threads sensibly while leaving at least one core free."""
    n_cpus = os.cpu_count() or 2
    n_threads = max(1, min(3, n_cpus - leave_free_cores))
    torch.set_num_threads(n_threads)
    return n_threads


def set_all_seeds(seed: int = SEED) -> None:
    """Seed Python, NumPy, and PyTorch deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode_categoricals_with_vocab(
    X_cat: pd.DataFrame,
    categories_map: dict[str, list[str]],
) -> tuple[np.ndarray, list[int]]:
    """Map categorical columns to int16 indices (0 = missing/unseen, 1..V = known)."""
    cat_cols = list(categories_map.keys())
    if not cat_cols:
        return np.zeros((len(X_cat), 0), dtype=np.int16), []

    codes_arr = np.empty((len(X_cat), len(cat_cols)), dtype=np.int16)
    num_embeddings: list[int] = []
    for j, col in enumerate(cat_cols):
        if col not in X_cat.columns:
            raise KeyError(f"Expected categorical column {col!r} in DataFrame.")
        cats_list = [str(v) for v in categories_map[col]]
        s = X_cat[col]
        if pd.api.types.is_object_dtype(s.dtype):
            non_null = s.notna()
            if non_null.any() and not all(isinstance(v, str) for v in s[non_null]):
                s = s.where(s.isna(), s.astype(str))
        elif isinstance(s.dtype, pd.CategoricalDtype):
            s = s.astype(object)
            non_null = s.notna()
            if non_null.any() and not all(isinstance(v, str) for v in s[non_null]):
                s = s.where(s.isna(), s.astype(str))

        cat_dtype = pd.CategoricalDtype(categories=cats_list, ordered=False)
        cat_series = s.where(s.isin(cats_list)).astype(cat_dtype)
        # cat.codes is -1 for NaN/unseen -> +1 shifts missing/unseen to index 0
        codes_arr[:, j] = cat_series.cat.codes.to_numpy(dtype=np.int16) + np.int16(1)
        num_embeddings.append(len(cats_list) + 1)
    return codes_arr, num_embeddings


class FoldNumericPreprocessor:
    """Leakage-safe numeric preprocessor fit strictly on one training fold.

    Steps fit on training rows only:
      1. Winsorize each numeric column at training [0.1%, 99.9%] percentiles.
      2. For columns with |skew| > 5: log1p if training min >= 0, else signed log1p.
      3. Record binary missing indicators for columns with missing training values.
      4. Impute missing values using training-fold medians.
      5. Drop constant columns inferred from the training fold.
      6. Fit StandardScaler (mean/std) on training fold and clip scaled outputs to [-10, 10].
    """

    def __init__(
        self,
        winsor_low_q: float = WINSOR_LOW_Q,
        winsor_high_q: float = WINSOR_HIGH_Q,
        skew_threshold: float = SKEW_THRESHOLD,
        scaled_clip: float = SCALED_CLIP,
    ) -> None:
        self.winsor_low_q = float(winsor_low_q)
        self.winsor_high_q = float(winsor_high_q)
        self.skew_threshold = float(skew_threshold)
        self.scaled_clip = float(scaled_clip)

        self.input_cols_: list[str] = []
        self.kept_cols_: list[str] = []
        self.dropped_constant_cols_: list[str] = []
        self.q_low_: dict[str, float] = {}
        self.q_high_: dict[str, float] = {}
        self.skew_vals_: dict[str, float] = {}
        self.log_transforms_: dict[str, str] = {}
        self.missing_indicator_cols_: list[str] = []
        self.medians_: dict[str, float] = {}
        self.scaler_mean_: np.ndarray | None = None
        self.scaler_std_: np.ndarray | None = None
        self.output_feature_names_: list[str] = []

    def fit(self, X_num: pd.DataFrame) -> "FoldNumericPreprocessor":
        """Compute all numeric preprocessing statistics from X_num (training fold only)."""
        self.input_cols_ = list(X_num.columns)
        self.kept_cols_ = []
        self.dropped_constant_cols_ = []
        self.q_low_ = {}
        self.q_high_ = {}
        self.skew_vals_ = {}
        self.log_transforms_ = {}
        self.missing_indicator_cols_ = []
        self.medians_ = {}

        transformed_cols: list[np.ndarray] = []
        indicator_arrays: list[np.ndarray] = []

        for col in self.input_cols_:
            vals = X_num[col].to_numpy(dtype=np.float64, copy=True)
            if np.isinf(vals).any():
                raise AssertionError(f"Numeric column {col!r} contains +/-inf values.")
            nan_mask = np.isnan(vals)
            valid = vals[~nan_mask]
            if len(valid) == 0:
                self.dropped_constant_cols_.append(col)
                continue

            q_lo, q_hi = np.quantile(valid, [self.winsor_low_q, self.winsor_high_q])
            q_lo_f = float(q_lo)
            q_hi_f = float(q_hi)

            vals_w = np.where(nan_mask, np.nan, np.clip(vals, q_lo_f, q_hi_f))
            valid_w = vals_w[~nan_mask]
            if float(np.ptp(valid_w)) <= 1e-12:
                self.dropped_constant_cols_.append(col)
                continue

            col_skew = float(scipy_skew(valid_w, bias=False)) if len(valid_w) >= 3 else 0.0
            if not np.isfinite(col_skew):
                col_skew = 0.0

            if abs(col_skew) > self.skew_threshold:
                if q_lo_f >= 0.0 and float(valid_w.min()) >= 0.0:
                    transform_kind = "log1p"
                    vals_t = np.where(nan_mask, np.nan, np.log1p(np.maximum(vals_w, 0.0)))
                else:
                    transform_kind = "signed_log"
                    vals_t = np.where(nan_mask, np.nan, np.sign(vals_w) * np.log1p(np.abs(vals_w)))
            else:
                transform_kind = "none"
                vals_t = vals_w

            med = float(np.nanmedian(vals_t))
            vals_imp = np.where(nan_mask, med, vals_t)
            if float(np.std(vals_imp)) <= 1e-12:
                self.dropped_constant_cols_.append(col)
                continue

            self.kept_cols_.append(col)
            self.q_low_[col] = q_lo_f
            self.q_high_[col] = q_hi_f
            self.skew_vals_[col] = col_skew
            self.log_transforms_[col] = transform_kind
            self.medians_[col] = med
            transformed_cols.append(vals_imp.astype(np.float32))

            if nan_mask.any():
                self.missing_indicator_cols_.append(col)
                indicator_arrays.append(nan_mask.astype(np.float32))

        if not transformed_cols and not indicator_arrays:
            raise AssertionError("All numeric columns were dropped as constant/empty in training fold.")

        all_blocks = transformed_cols + indicator_arrays
        mat = np.column_stack(all_blocks).astype(np.float64)

        means = mat.mean(axis=0)
        stds = mat.std(axis=0, ddof=0)
        stds = np.where(stds > 1e-12, stds, 1.0)

        self.scaler_mean_ = means.astype(np.float32)
        self.scaler_std_ = stds.astype(np.float32)
        self.output_feature_names_ = list(self.kept_cols_) + [f"{c}__isnan" for c in self.missing_indicator_cols_]
        return self

    def transform(self, X_num: pd.DataFrame) -> np.ndarray:
        """Apply training-fitted winsorization, log, missing indicators, median, and scaling."""
        if self.scaler_mean_ is None or self.scaler_std_ is None:
            raise RuntimeError("FoldNumericPreprocessor must be fit before calling transform().")

        n_rows = len(X_num)
        n_kept = len(self.kept_cols_)
        n_ind = len(self.missing_indicator_cols_)
        out = np.empty((n_rows, n_kept + n_ind), dtype=np.float32)

        ind_idx_map = {col: n_kept + pos for pos, col in enumerate(self.missing_indicator_cols_)}
        for j, col in enumerate(self.kept_cols_):
            vals = X_num[col].to_numpy(dtype=np.float64, copy=True)
            if np.isinf(vals).any():
                raise AssertionError(f"Numeric column {col!r} contains +/-inf values.")
            nan_mask = np.isnan(vals)
            if col in ind_idx_map:
                out[:, ind_idx_map[col]] = nan_mask.astype(np.float32)

            vals_w = np.where(nan_mask, np.nan, np.clip(vals, self.q_low_[col], self.q_high_[col]))
            kind = self.log_transforms_[col]
            if kind == "log1p":
                vals_t = np.where(nan_mask, np.nan, np.log1p(np.maximum(vals_w, 0.0)))
            elif kind == "signed_log":
                vals_t = np.where(nan_mask, np.nan, np.sign(vals_w) * np.log1p(np.abs(vals_w)))
            else:
                vals_t = vals_w

            vals_imp = np.where(nan_mask, self.medians_[col], vals_t)
            out[:, j] = vals_imp.astype(np.float32)

        out -= self.scaler_mean_
        out /= self.scaler_std_
        np.clip(out, -self.scaled_clip, self.scaled_clip, out=out)

        if not np.all(np.isfinite(out)):
            raise AssertionError("Preprocessed numeric matrix contains NaN or infinite values.")
        return out

    def fit_transform(self, X_num: pd.DataFrame) -> np.ndarray:
        """Fit on X_num and return transformed float32 matrix."""
        return self.fit(X_num).transform(X_num)


class TabularRiskMLP(nn.Module):
    """Tabular MLP combining learned entity embeddings with standardized numerics."""

    def __init__(
        self,
        num_numeric_features: int,
        cat_cardinalities: list[int],
        *,
        hidden_dims: tuple[int, int, int] = HIDDEN_DIMS,
        dropouts: tuple[float, float, float] = DROPOUTS,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList()
        emb_total_dim = 0
        for card in cat_cardinalities:
            dim = max(2, min(16, (int(card) + 1) // 2))
            self.embeddings.append(nn.Embedding(int(card), dim))
            emb_total_dim += dim

        in_dim = int(num_numeric_features) + emb_total_dim
        h1, h2, h3 = (int(hidden_dims[0]), int(hidden_dims[1]), int(hidden_dims[2]))
        d1, d2, d3 = (float(dropouts[0]), float(dropouts[1]), float(dropouts[2]))

        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(),
            nn.Dropout(d1),
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(),
            nn.Dropout(d2),
            nn.Linear(h2, h3),
            nn.ReLU(),
            nn.Dropout(d3),
            nn.Linear(h3, 1),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        if len(self.embeddings) > 0:
            emb_parts = [emb(x_cat[:, j]) for j, emb in enumerate(self.embeddings)]
            x = torch.cat([x_num, *emb_parts], dim=1)
        else:
            x = x_num
        return self.net(x).squeeze(-1)


def _predict_in_batches(
    model: TabularRiskMLP,
    X_num: np.ndarray,
    X_cat: np.ndarray,
    *,
    batch_size: int = EVAL_BATCH_SIZE,
) -> np.ndarray:
    """Predict sigmoid probabilities in small CPU mini-batches with torch.no_grad()."""
    model.eval()
    n_rows = len(X_num)
    preds = np.empty(n_rows, dtype=np.float64)
    with torch.no_grad():
        for start in range(0, n_rows, batch_size):
            end = min(start + batch_size, n_rows)
            xb_n = torch.from_numpy(X_num[start:end])
            xb_c = torch.from_numpy(X_cat[start:end]).long()
            logits = model(xb_n, xb_c)
            probs = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
            preds[start:end] = probs
    return preds


def train_mlp_fold(
    X_num_tr: np.ndarray,
    X_cat_tr: np.ndarray,
    y_tr: np.ndarray,
    X_num_es: np.ndarray,
    X_cat_es: np.ndarray,
    y_es: np.ndarray,
    cat_cardinalities: list[int],
    *,
    hidden_dims: tuple[int, int, int] = HIDDEN_DIMS,
    dropouts: tuple[float, float, float] = DROPOUTS,
    batch_size: int = BATCH_SIZE,
    max_epochs: int = MAX_EPOCHS,
    early_stopping_patience: int = EARLY_STOPPING_PATIENCE,
    lr: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    seed: int = SEED,
    fold_label: str = "Fold",
) -> tuple[TabularRiskMLP, dict[str, object]]:
    """Train TabularRiskMLP on inner train set with early stopping on inner ES ROC-AUC."""
    if not np.all(np.isfinite(X_num_tr)) or not np.all(np.isfinite(X_num_es)):
        raise AssertionError("NaN or inf reached PyTorch training/ES numeric tensors.")

    set_all_seeds(seed)
    model = TabularRiskMLP(
        num_numeric_features=X_num_tr.shape[1],
        cat_cardinalities=cat_cardinalities,
        hidden_dims=hidden_dims,
        dropouts=dropouts,
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=LR_SCHEDULER_FACTOR,
        patience=LR_SCHEDULER_PATIENCE,
    )

    n_train = len(X_num_tr)
    gen = torch.Generator().manual_seed(seed)
    y_tr_f32 = y_tr.astype(np.float32, copy=False)

    best_es_auc = -1.0
    best_epoch = 1
    best_state_dict: dict[str, torch.Tensor] | None = None
    no_improve_epochs = 0
    epoch_history: list[dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        perm = torch.randperm(n_train, generator=gen).numpy()

        total_loss = 0.0
        total_samples = 0
        for start in range(0, n_train, batch_size):
            end = min(start + batch_size, n_train)
            idx = perm[start:end]
            # BatchNorm1d cannot update running stats on a 1-sample final batch
            if len(idx) == 1 and n_train > 1:
                continue

            xb_n = torch.from_numpy(X_num_tr[idx])
            xb_c = torch.from_numpy(X_cat_tr[idx]).long()
            yb = torch.from_numpy(y_tr_f32[idx])

            optimizer.zero_grad()
            logits = model(xb_n, xb_c)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            bs_actual = len(idx)
            total_loss += float(loss.item()) * bs_actual
            total_samples += bs_actual

        train_loss = total_loss / max(1, total_samples)
        es_proba = _predict_in_batches(model, X_num_es, X_cat_es)
        es_auc = float(roc_auc_score(y_es, es_proba))
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(es_auc)

        ep_secs = float(time.perf_counter() - t_ep)
        epoch_history.append({
            "epoch": int(epoch),
            "train_loss": round(train_loss, 6),
            "inner_es_roc_auc": round(es_auc, 6),
            "lr": current_lr,
            "epoch_seconds": round(ep_secs, 2),
        })
        print(
            f"  [{fold_label} | Epoch {epoch:02d}/{max_epochs}] "
            f"train_loss={train_loss:.5f} | inner_es_auc={es_auc:.4f} | lr={current_lr:.2e} | {ep_secs:.1f}s",
            flush=True,
        )

        if es_auc > best_es_auc:
            best_es_auc = es_auc
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= early_stopping_patience:
                print(
                    f"  [{fold_label}] Early stopping at epoch {epoch} "
                    f"(best_epoch={best_epoch}, best_inner_es_auc={best_es_auc:.4f})",
                    flush=True,
                )
                break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    return model, {
        "best_epoch": int(best_epoch),
        "best_inner_es_auc": float(best_es_auc),
        "n_epochs_ran": len(epoch_history),
        "epoch_history": epoch_history,
    }


def _save_fold_checkpoint(
    checkpoint_path: Path,
    outer_val_idx: np.ndarray,
    val_proba: np.ndarray,
    fold_metrics: dict[str, object],
) -> Path:
    """Atomically save completed fold validation predictions and metadata to .npz."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_path.with_suffix(".tmp.npz")
    with open(tmp_path, "wb") as f:
        np.savez(
            f,
            outer_val_idx=np.asarray(outer_val_idx, dtype=np.int64),
            val_proba=np.asarray(val_proba, dtype=np.float64),
            metrics_json=np.array(json.dumps(fold_metrics)),
        )
    os.replace(tmp_path, checkpoint_path)
    return checkpoint_path


def _load_fold_checkpoint(
    checkpoint_path: Path,
    expected_val_idx: np.ndarray,
) -> tuple[np.ndarray, dict[str, object]]:
    """Load and validate an existing fold checkpoint .npz file."""
    with np.load(checkpoint_path, allow_pickle=False) as z:
        saved_idx = z["outer_val_idx"]
        val_proba = z["val_proba"].astype(np.float64)
        metrics = json.loads(str(z["metrics_json"].item()))

    if not np.array_equal(saved_idx, expected_val_idx):
        raise AssertionError(f"Checkpoint {checkpoint_path} outer_val_idx mismatch!")
    if not np.all(np.isfinite(val_proba)) or np.any((val_proba < 0.0) | (val_proba > 1.0)):
        raise AssertionError(f"Checkpoint {checkpoint_path} contains invalid probabilities.")
    return val_proba, metrics


def run_single_mlp_fold(
    X_num_df: pd.DataFrame,
    X_cat_codes: np.ndarray,
    cat_cardinalities: list[int],
    y_arr: np.ndarray,
    fold_arr: np.ndarray,
    fold_idx: int,
    *,
    hidden_dims: tuple[int, int, int] = HIDDEN_DIMS,
    dropouts: tuple[float, float, float] = DROPOUTS,
    batch_size: int = BATCH_SIZE,
    max_epochs: int = MAX_EPOCHS,
    early_stopping_patience: int = EARLY_STOPPING_PATIENCE,
    lr: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    inner_es_fraction: float = INNER_ES_FRACTION,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Preprocess strictly inside fold, train MLP, and evaluate untouched outer val fold."""
    t_fold_start = time.perf_counter()
    outer_val_idx = np.flatnonzero(fold_arr == fold_idx)
    outer_train_idx = np.flatnonzero(fold_arr != fold_idx)

    inner_train_idx, inner_es_idx = make_inner_early_stopping_split(
        outer_train_idx,
        y_arr,
        es_size=inner_es_fraction,
        random_state=seed,
    )

    if np.any(fold_arr[inner_train_idx] == fold_idx) or np.any(fold_arr[inner_es_idx] == fold_idx):
        raise AssertionError(f"Fold {fold_idx}: outer validation indices leaked into inner split.")
    if np.intersect1d(inner_train_idx, inner_es_idx).size > 0:
        raise AssertionError(f"Fold {fold_idx}: inner train and inner ES indices overlap.")

    prep = FoldNumericPreprocessor()
    X_num_tr = prep.fit_transform(X_num_df.iloc[inner_train_idx])
    X_num_es = prep.transform(X_num_df.iloc[inner_es_idx])

    X_cat_tr = X_cat_codes[inner_train_idx]
    X_cat_es = X_cat_codes[inner_es_idx]
    y_tr = y_arr[inner_train_idx]
    y_es = y_arr[inner_es_idx]

    t_train_start = time.perf_counter()
    model, train_info = train_mlp_fold(
        X_num_tr,
        X_cat_tr,
        y_tr,
        X_num_es,
        X_cat_es,
        y_es,
        cat_cardinalities,
        hidden_dims=hidden_dims,
        dropouts=dropouts,
        batch_size=batch_size,
        max_epochs=max_epochs,
        early_stopping_patience=early_stopping_patience,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
        fold_label=f"Fold {fold_idx}",
    )
    train_seconds = float(time.perf_counter() - t_train_start)

    del X_num_tr, X_num_es, X_cat_tr, X_cat_es, y_tr, y_es
    gc.collect()

    # Transform and score untouched outer validation fold ONLY after training finishes
    X_num_val = prep.transform(X_num_df.iloc[outer_val_idx])
    if not np.all(np.isfinite(X_num_val)):
        raise AssertionError(f"Fold {fold_idx}: NaN or inf in outer validation numeric tensor.")
    X_cat_val = X_cat_codes[outer_val_idx]
    y_val = y_arr[outer_val_idx]

    val_proba = _predict_in_batches(model, X_num_val, X_cat_val)
    if not np.all(np.isfinite(val_proba)) or np.any((val_proba < 0.0) | (val_proba > 1.0)):
        raise AssertionError(f"Fold {fold_idx}: invalid outer validation probabilities.")

    fold_roc = float(roc_auc_score(y_val, val_proba))
    fold_pr = float(average_precision_score(y_val, val_proba))
    fold_seconds = float(time.perf_counter() - t_fold_start)

    fold_metrics: dict[str, object] = {
        "fold": int(fold_idx),
        "n_outer_train": int(len(outer_train_idx)),
        "n_inner_train": int(len(inner_train_idx)),
        "n_inner_es": int(len(inner_es_idx)),
        "n_outer_val": int(len(outer_val_idx)),
        "n_input_numeric_raw": int(len(prep.input_cols_)),
        "n_kept_numeric": int(len(prep.kept_cols_)),
        "n_dropped_constant": int(len(prep.dropped_constant_cols_)),
        "n_missing_indicators": int(len(prep.missing_indicator_cols_)),
        "n_preprocessed_numeric_dim": int(X_num_val.shape[1]),
        "n_log1p_cols": sum(1 for v in prep.log_transforms_.values() if v == "log1p"),
        "n_signed_log_cols": sum(1 for v in prep.log_transforms_.values() if v == "signed_log"),
        "best_epoch": int(train_info["best_epoch"]),
        "best_inner_es_auc": float(train_info["best_inner_es_auc"]),
        "n_epochs_ran": int(train_info["n_epochs_ran"]),
        "roc_auc": fold_roc,
        "pr_auc": fold_pr,
        "train_seconds": round(train_seconds, 2),
        "fold_seconds": round(fold_seconds, 2),
        "epoch_history": train_info["epoch_history"],
    }

    del X_num_val, X_cat_val, y_val, model, prep
    gc.collect()

    return outer_val_idx, val_proba, fold_metrics


def evaluate_mlp_cv(
    X: pd.DataFrame,
    y: np.ndarray | pd.Series,
    fold_ids: np.ndarray,
    categories_map: dict[str, list[str]],
    *,
    checkpoint_dir: Path | None = None,
    checkpoint_prefix: str = "mlp_fold",
    hidden_dims: tuple[int, int, int] = HIDDEN_DIMS,
    dropouts: tuple[float, float, float] = DROPOUTS,
    batch_size: int = BATCH_SIZE,
    max_epochs: int = MAX_EPOCHS,
    early_stopping_patience: int = EARLY_STOPPING_PATIENCE,
    lr: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    inner_es_fraction: float = INNER_ES_FRACTION,
    leakage_auc_threshold: float | None = LEAKAGE_AUC_THRESHOLD,
    seed: int = SEED,
) -> dict[str, object]:
    """Run resumable K-fold PyTorch MLP CV with strict fold-inside preprocessing."""
    y_arr = np.asarray(y, dtype=np.int64)
    fold_arr = np.asarray(fold_ids)
    if len(X) != len(y_arr) or len(fold_arr) != len(y_arr):
        raise ValueError(f"Length mismatch: X={len(X)}, y={len(y_arr)}, fold_ids={len(fold_arr)}")

    leaked = [col for col in DROP_COLS if col in X.columns]
    if leaked or "TARGET" in X.columns:
        raise AssertionError(f"Forbidden columns present in X: {leaked}")

    unique_folds = sorted(int(v) for v in np.unique(fold_arr))
    n_splits = len(unique_folds)
    if unique_folds != list(range(n_splits)):
        raise ValueError(f"Expected contiguous fold IDs 0..{n_splits - 1}, got {unique_folds}")

    cat_cols = list(categories_map.keys())
    cat_set = set(cat_cols)
    num_cols = [c for c in X.columns if c not in cat_set]

    X_cat_codes, cat_cardinalities = encode_categoricals_with_vocab(X[cat_cols], categories_map)
    X_num_df = X[num_cols]

    oof_preds = np.full(len(y_arr), np.nan, dtype=np.float64)
    fold_metrics: list[dict[str, object]] = []
    resumed_folds: list[int] = []

    for fold_idx in range(n_splits):
        expected_val_idx = np.flatnonzero(fold_arr == fold_idx)
        ckpt_path = (checkpoint_dir / f"{checkpoint_prefix}_{fold_idx}.npz") if checkpoint_dir is not None else None

        if ckpt_path is not None and ckpt_path.exists():
            val_proba, fm = _load_fold_checkpoint(ckpt_path, expected_val_idx)
            oof_preds[expected_val_idx] = val_proba
            fold_metrics.append(fm)
            resumed_folds.append(fold_idx)
            print(
                f"[Fold {fold_idx}/{n_splits - 1}] RESUMED from {ckpt_path.name} | "
                f"ROC-AUC={float(fm['roc_auc']):.4f} | PR-AUC={float(fm['pr_auc']):.4f} | "
                f"best_epoch={fm['best_epoch']}",
                flush=True,
            )
            continue

        outer_val_idx, val_proba, fm = run_single_mlp_fold(
            X_num_df,
            X_cat_codes,
            cat_cardinalities,
            y_arr,
            fold_arr,
            fold_idx,
            hidden_dims=hidden_dims,
            dropouts=dropouts,
            batch_size=batch_size,
            max_epochs=max_epochs,
            early_stopping_patience=early_stopping_patience,
            lr=lr,
            weight_decay=weight_decay,
            inner_es_fraction=inner_es_fraction,
            seed=seed,
        )
        oof_preds[outer_val_idx] = val_proba
        fold_metrics.append(fm)

        if ckpt_path is not None:
            _save_fold_checkpoint(ckpt_path, outer_val_idx, val_proba, fm)

        print(
            f"[Fold {fold_idx}/{n_splits - 1}] ROC-AUC={float(fm['roc_auc']):.4f} | "
            f"PR-AUC={float(fm['pr_auc']):.4f} | best_epoch={fm['best_epoch']} "
            f"(inner_es_auc={float(fm['best_inner_es_auc']):.4f}) | "
            f"num_dim={fm['n_preprocessed_numeric_dim']} | train={fm['train_seconds']:.1f}s | "
            f"total={fm['fold_seconds']:.1f}s",
            flush=True,
        )
        gc.collect()

    if not np.all(np.isfinite(oof_preds)):
        raise AssertionError("OOF MLP predictions contain NaN or infinite values.")
    if np.any((oof_preds < 0.0) | (oof_preds > 1.0)):
        raise AssertionError("OOF MLP predictions fall outside [0, 1].")

    rocs = [float(m["roc_auc"]) for m in fold_metrics]
    prs = [float(m["pr_auc"]) for m in fold_metrics]
    best_epochs = [int(m["best_epoch"]) for m in fold_metrics]

    cv_roc_mean = float(np.mean(rocs))
    cv_roc_std = float(np.std(rocs, ddof=1)) if n_splits > 1 else 0.0
    cv_pr_mean = float(np.mean(prs))
    cv_pr_std = float(np.std(prs, ddof=1)) if n_splits > 1 else 0.0

    oof_roc = float(roc_auc_score(y_arr, oof_preds))
    oof_pr = float(average_precision_score(y_arr, oof_preds))

    if leakage_auc_threshold is not None and cv_roc_mean > leakage_auc_threshold:
        raise RuntimeError(
            f"Mean CV ROC-AUC {cv_roc_mean:.4f} exceeds {leakage_auc_threshold:.2f}; "
            "stop and investigate target leakage!"
        )

    emb_dims = [max(2, min(16, (c + 1) // 2)) for c in cat_cardinalities]
    return {
        "oof_preds": oof_preds,
        "fold_metrics": fold_metrics,
        "resumed_folds": resumed_folds,
        "cv_roc_auc_mean": cv_roc_mean,
        "cv_roc_auc_std": cv_roc_std,
        "cv_pr_auc_mean": cv_pr_mean,
        "cv_pr_auc_std": cv_pr_std,
        "oof_roc_auc": oof_roc,
        "oof_pr_auc": oof_pr,
        "default_rate": float(y_arr.mean()),
        "mean_oof_pred": float(oof_preds.mean()),
        "best_epochs": best_epochs,
        "best_epoch_mean": float(np.mean(best_epochs)),
        "best_epoch_median": float(np.median(best_epochs)),
        "cat_cardinalities": cat_cardinalities,
        "emb_dims": emb_dims,
    }


def compute_reference_comparisons(
    mlp_fold_metrics: list[dict[str, object]],
    *,
    xgb_tuned_summary_path: Path = DEFAULT_TUNED_SUMMARY_PATH,
    xgb_day7_summary_path: Path = DEFAULT_XGB_SUMMARY_PATH,
    logreg_summary_path: Path = DEFAULT_LOGREG_SUMMARY_PATH,
) -> dict[str, object]:
    """Compute paired per-fold ROC-AUC and PR-AUC deltas vs XGBoost tuned, Day 7, and LR."""
    def _compare_against(ref_path: Path, label: str, *, nested_best: bool = False) -> dict[str, object]:
        with open(ref_path, encoding="utf-8") as f:
            payload = json.load(f)
        container = payload["best_metrics"] if nested_best else payload
        ref_by_fold = {int(fm["fold"]): fm for fm in container["fold_metrics"]}

        per_fold: list[dict[str, object]] = []
        roc_deltas: list[float] = []
        pr_deltas: list[float] = []
        for fm in mlp_fold_metrics:
            fid = int(fm["fold"])
            ref_roc = float(ref_by_fold[fid]["roc_auc"])
            ref_pr = float(ref_by_fold[fid]["pr_auc"])
            mlp_roc = float(fm["roc_auc"])
            mlp_pr = float(fm["pr_auc"])
            rd = mlp_roc - ref_roc
            pd_val = mlp_pr - ref_pr
            roc_deltas.append(rd)
            pr_deltas.append(pd_val)
            per_fold.append({
                "fold": fid,
                "mlp_roc_auc": mlp_roc,
                "ref_roc_auc": ref_roc,
                "roc_auc_delta": rd,
                "mlp_pr_auc": mlp_pr,
                "ref_pr_auc": ref_pr,
                "pr_auc_delta": pd_val,
            })

        return {
            "reference_model": label,
            "ref_cv_roc_auc_mean": float(container["cv_roc_auc_mean"]),
            "ref_cv_pr_auc_mean": float(container["cv_pr_auc_mean"]),
            "per_fold": per_fold,
            "mean_roc_auc_delta": float(np.mean(roc_deltas)),
            "mean_pr_auc_delta": float(np.mean(pr_deltas)),
        }

    out: dict[str, object] = {}
    if xgb_tuned_summary_path.exists():
        out["vs_xgb_tuned"] = _compare_against(xgb_tuned_summary_path, "XGBoost (tuned)")
    if xgb_day7_summary_path.exists():
        out["vs_xgb_day7"] = _compare_against(xgb_day7_summary_path, "XGBoost (Day 7)")
    if logreg_summary_path.exists():
        out["vs_logreg_full"] = _compare_against(logreg_summary_path, "Logistic Regression + all tables", nested_best=True)
    return out


def compute_informational_blends(
    y: np.ndarray,
    oof_mlp: np.ndarray,
    oof_xgb_tuned_path: Path = DEFAULT_OOF_TUNED_PATH,
) -> dict[str, object] | None:
    """Evaluate fixed informational probability blends (no selection on outer folds)."""
    if not oof_xgb_tuned_path.exists():
        return None
    oof_xgb = np.load(oof_xgb_tuned_path)
    if oof_xgb.shape != oof_mlp.shape:
        raise AssertionError(f"OOF blend shape mismatch: {oof_xgb.shape} != {oof_mlp.shape}")

    b50 = 0.5 * oof_xgb + 0.5 * oof_mlp
    b70 = 0.7 * oof_xgb + 0.3 * oof_mlp
    return {
        "note": "Informational only (fixed weights, not selected on outer folds, not the official model).",
        "xgb_tuned_only": {
            "oof_roc_auc": float(roc_auc_score(y, oof_xgb)),
            "oof_pr_auc": float(average_precision_score(y, oof_xgb)),
        },
        "mlp_only": {
            "oof_roc_auc": float(roc_auc_score(y, oof_mlp)),
            "oof_pr_auc": float(average_precision_score(y, oof_mlp)),
        },
        "blend_0.5_xgb_0.5_mlp": {
            "oof_roc_auc": float(roc_auc_score(y, b50)),
            "oof_pr_auc": float(average_precision_score(y, b50)),
        },
        "blend_0.7_xgb_0.3_mlp": {
            "oof_roc_auc": float(roc_auc_score(y, b70)),
            "oof_pr_auc": float(average_precision_score(y, b70)),
        },
    }


def _log_mlp_to_mlflow(
    cv_results: dict[str, object],
    sanity: dict[str, object],
    comparisons: dict[str, object],
    blends: dict[str, object] | None,
    mlruns_dir: Path,
    total_runtime_seconds: float,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
) -> str:
    """Log PyTorch MLP hyperparameters, per-fold metrics, mean metrics, and best epochs."""
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlruns_dir.as_uri())
    mlflow.set_experiment(experiment_name)

    params_dict: dict[str, object] = {
        "model": "TabularRiskMLP",
        "torch_version": torch.__version__,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "torch_num_threads": torch.get_num_threads(),
        "hidden_dims": json.dumps(list(HIDDEN_DIMS)),
        "dropouts": json.dumps(list(DROPOUTS)),
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "lr": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "lr_scheduler": f"ReduceLROnPlateau(factor={LR_SCHEDULER_FACTOR},patience={LR_SCHEDULER_PATIENCE})",
        "loss": "BCEWithLogitsLoss(pos_weight=None)",
        "seed": SEED,
        "n_splits": len(cv_results["fold_metrics"]),  # type: ignore[arg-type]
        "inner_es_fraction": INNER_ES_FRACTION,
        "n_rows": int(sanity["n_rows"]),
        "n_raw_features": int(sanity["n_raw_features"]),
        "n_num_features": int(sanity["n_num_features"]),
        "n_cat_features": int(sanity["n_cat_features"]),
        "best_epochs": json.dumps(cv_results["best_epochs"]),
    }

    metrics_dict: dict[str, float] = {
        "cv_roc_auc_mean": float(cv_results["cv_roc_auc_mean"]),
        "cv_roc_auc_std": float(cv_results["cv_roc_auc_std"]),
        "cv_pr_auc_mean": float(cv_results["cv_pr_auc_mean"]),
        "cv_pr_auc_std": float(cv_results["cv_pr_auc_std"]),
        "oof_roc_auc": float(cv_results["oof_roc_auc"]),
        "oof_pr_auc": float(cv_results["oof_pr_auc"]),
        "pr_auc_baseline": float(cv_results["default_rate"]),
        "mean_oof_pred": float(cv_results["mean_oof_pred"]),
        "best_epoch_mean": float(cv_results["best_epoch_mean"]),
        "best_epoch_median": float(cv_results["best_epoch_median"]),
        "total_runtime_seconds": float(total_runtime_seconds),
    }

    for fm in cv_results["fold_metrics"]:  # type: ignore[attr-defined]
        fid = int(fm["fold"])
        metrics_dict[f"fold_{fid}_roc_auc"] = float(fm["roc_auc"])
        metrics_dict[f"fold_{fid}_pr_auc"] = float(fm["pr_auc"])
        metrics_dict[f"fold_{fid}_best_epoch"] = float(fm["best_epoch"])
        metrics_dict[f"fold_{fid}_inner_es_auc"] = float(fm["best_inner_es_auc"])
        metrics_dict[f"fold_{fid}_train_seconds"] = float(fm["train_seconds"])

    if "vs_xgb_tuned" in comparisons:
        c = comparisons["vs_xgb_tuned"]  # type: ignore[assignment]
        metrics_dict["delta_roc_vs_xgb_tuned"] = float(c["mean_roc_auc_delta"])  # type: ignore[index]
        metrics_dict["delta_pr_vs_xgb_tuned"] = float(c["mean_pr_auc_delta"])  # type: ignore[index]
    if "vs_xgb_day7" in comparisons:
        c = comparisons["vs_xgb_day7"]  # type: ignore[assignment]
        metrics_dict["delta_roc_vs_xgb_day7"] = float(c["mean_roc_auc_delta"])  # type: ignore[index]
    if "vs_logreg_full" in comparisons:
        c = comparisons["vs_logreg_full"]  # type: ignore[assignment]
        metrics_dict["delta_roc_vs_logreg"] = float(c["mean_roc_auc_delta"])  # type: ignore[index]
        metrics_dict["delta_pr_vs_logreg"] = float(c["mean_pr_auc_delta"])  # type: ignore[index]

    if blends is not None:
        metrics_dict["blend_50_50_oof_roc_auc"] = float(blends["blend_0.5_xgb_0.5_mlp"]["oof_roc_auc"])  # type: ignore[index]
        metrics_dict["blend_50_50_oof_pr_auc"] = float(blends["blend_0.5_xgb_0.5_mlp"]["oof_pr_auc"])  # type: ignore[index]
        metrics_dict["blend_70_30_oof_roc_auc"] = float(blends["blend_0.7_xgb_0.3_mlp"]["oof_roc_auc"])  # type: ignore[index]
        metrics_dict["blend_70_30_oof_pr_auc"] = float(blends["blend_0.7_xgb_0.3_mlp"]["oof_pr_auc"])  # type: ignore[index]

    with mlflow.start_run(run_name="pytorch_mlp_5fold_cv") as run:
        mlflow.log_params(params_dict)
        mlflow.log_metrics(metrics_dict)
        return str(run.info.run_id)


def run_mlp_cv(
    *,
    features_train_path: Path = DEFAULT_FEATURES_TRAIN_PATH,
    folds_path: Path = DEFAULT_FOLDS_PATH,
    categories_path: Path | None = DEFAULT_CATEGORIES_OUT_PATH,
    checkpoint_dir: Path | None = DEFAULT_CHECKPOINT_DIR,
    oof_out: Path = DEFAULT_OOF_MLP_PATH,
    summary_out: Path = DEFAULT_MLP_SUMMARY_PATH,
    xgb_tuned_summary_path: Path = DEFAULT_TUNED_SUMMARY_PATH,
    xgb_day7_summary_path: Path = DEFAULT_XGB_SUMMARY_PATH,
    logreg_summary_path: Path = DEFAULT_LOGREG_SUMMARY_PATH,
    oof_xgb_tuned_path: Path = DEFAULT_OOF_TUNED_PATH,
    mlruns_dir: Path | None = DEFAULT_MLRUNS_DIR,
    hidden_dims: tuple[int, int, int] = HIDDEN_DIMS,
    dropouts: tuple[float, float, float] = DROPOUTS,
    batch_size: int = BATCH_SIZE,
    max_epochs: int = MAX_EPOCHS,
    early_stopping_patience: int = EARLY_STOPPING_PATIENCE,
    leakage_auc_threshold: float | None = LEAKAGE_AUC_THRESHOLD,
    seed: int = SEED,
    X_y_folds: tuple[pd.DataFrame, np.ndarray, np.ndarray] | None = None,
) -> dict[str, object]:
    """End-to-end resumable Day 9 PyTorch MLP 5-fold CV training and evaluation."""
    t_start = time.perf_counter()
    n_threads = configure_torch_threads()
    device_str = "cuda" if torch.cuda.is_available() else "cpu"

    if X_y_folds is not None:
        X, y, fold_ids = X_y_folds
        cat_cols = detect_categorical_columns(X)
        num_cols = [c for c in X.columns if c not in set(cat_cols)]
    else:
        if not folds_path.exists():
            raise FileNotFoundError(f"Expected Day 4 CV folds at {folds_path}")
        X, y, num_cols, cat_cols = load_train_X_y(features_train_path)
        fold_ids = np.load(folds_path)
        if len(fold_ids) != len(y):
            raise AssertionError(f"Fold array length {len(fold_ids)} != train rows {len(y)}")

    if categories_path is not None and categories_path.exists():
        categories_map = load_categories(categories_path)
        if set(categories_map.keys()) != set(cat_cols):
            raise AssertionError(
                f"Saved categories keys {sorted(categories_map)} != detected {sorted(cat_cols)}"
            )
    else:
        categories_map = fit_categories(X, cat_cols=cat_cols)

    sanity = {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": device_str,
        "torch_num_threads": n_threads,
        "n_rows": int(len(X)),
        "n_raw_features": int(X.shape[1]),
        "n_num_features": len(num_cols),
        "n_cat_features": len(cat_cols),
        "drop_cols_verified_absent": all(c not in X.columns for c in DROP_COLS),
        "target_verified_absent": "TARGET" not in X.columns,
        "fold_inside_fit_functions": [
            "make_inner_early_stopping_split",
            "FoldNumericPreprocessor.fit",
            "FoldNumericPreprocessor.fit_transform",
            "train_mlp_fold",
            "run_single_mlp_fold",
        ],
        "x_memory_mb": round(float(X.memory_usage(deep=True).sum()) / (1024.0 ** 2), 2),
    }

    print("=== Day 9 PyTorch MLP Sanity & Leakage Pre-Checks ===", flush=True)
    print(f"PyTorch / device      : {sanity['torch_version']} | cuda={sanity['cuda_available']} | threads={n_threads}", flush=True)
    print(f"Train rows            : {sanity['n_rows']:,}", flush=True)
    print(f"Model matrix features : {sanity['n_raw_features']} ({sanity['n_num_features']} numeric, {sanity['n_cat_features']} categorical)", flush=True)
    print(f"DROP_COLS & TARGET    : verified absent ({sanity['drop_cols_verified_absent'] and sanity['target_verified_absent']})", flush=True)
    print(f"Fold-inside fit funcs : {sanity['fold_inside_fit_functions']}", flush=True)
    print(f"X memory footprint    : {sanity['x_memory_mb']:.2f} MB", flush=True)

    cv_results = evaluate_mlp_cv(
        X,
        y,
        fold_ids,
        categories_map,
        checkpoint_dir=checkpoint_dir,
        hidden_dims=hidden_dims,
        dropouts=dropouts,
        batch_size=batch_size,
        max_epochs=max_epochs,
        early_stopping_patience=early_stopping_patience,
        leakage_auc_threshold=leakage_auc_threshold,
        seed=seed,
    )

    y_arr = np.asarray(y, dtype=np.int64)
    if X_y_folds is None:
        del X, y
        gc.collect()

    oof_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(oof_out, cv_results["oof_preds"])

    comparisons = compute_reference_comparisons(
        cv_results["fold_metrics"],  # type: ignore[arg-type]
        xgb_tuned_summary_path=xgb_tuned_summary_path,
        xgb_day7_summary_path=xgb_day7_summary_path,
        logreg_summary_path=logreg_summary_path,
    )
    blends = compute_informational_blends(
        y_arr,
        cv_results["oof_preds"],  # type: ignore[arg-type]
        oof_xgb_tuned_path=oof_xgb_tuned_path,
    )

    total_runtime = float(time.perf_counter() - t_start)
    peak_rss_mb = _get_peak_rss_mb()

    mlflow_run_id = (
        _log_mlp_to_mlflow(
            cv_results,
            sanity,
            comparisons,
            blends,
            mlruns_dir,
            total_runtime,
        )
        if mlruns_dir is not None
        else None
    )

    fold_summaries_compact = [
        {k: v for k, v in fm.items() if k != "epoch_history"}  # type: ignore[union-attr]
        for fm in cv_results["fold_metrics"]  # type: ignore[attr-defined]
    ]
    oof_mean = float(cv_results["mean_oof_pred"])
    default_rate = float(cv_results["default_rate"])

    summary_payload = {
        "model": "PyTorch MLP",
        "architecture": {
            "hidden_dims": list(hidden_dims),
            "dropouts": list(dropouts),
            "batch_norm": [True, True, False],
            "cat_cardinalities": cv_results["cat_cardinalities"],
            "cat_emb_dims": cv_results["emb_dims"],
            "loss": "BCEWithLogitsLoss",
            "pos_weight": None,
            "optimizer": "AdamW",
            "lr": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "early_stopping_patience": early_stopping_patience,
            "lr_scheduler_patience": LR_SCHEDULER_PATIENCE,
            "lr_scheduler_factor": LR_SCHEDULER_FACTOR,
        },
        "environment": {
            "torch_version": sanity["torch_version"],
            "cuda_available": sanity["cuda_available"],
            "device": device_str,
            "torch_num_threads": n_threads,
        },
        "seed": seed,
        "n_splits": len(fold_summaries_compact),
        "inner_es_fraction": INNER_ES_FRACTION,
        "n_rows": sanity["n_rows"],
        "n_raw_features": sanity["n_raw_features"],
        "n_num_features": sanity["n_num_features"],
        "n_cat_features": sanity["n_cat_features"],
        "pr_auc_baseline": default_rate,
        "mean_oof_pred": oof_mean,
        "mean_oof_abs_diff_vs_default_rate": abs(oof_mean - default_rate),
        "cv_roc_auc_mean": cv_results["cv_roc_auc_mean"],
        "cv_roc_auc_std": cv_results["cv_roc_auc_std"],
        "cv_pr_auc_mean": cv_results["cv_pr_auc_mean"],
        "cv_pr_auc_std": cv_results["cv_pr_auc_std"],
        "oof_roc_auc": cv_results["oof_roc_auc"],
        "oof_pr_auc": cv_results["oof_pr_auc"],
        "best_epochs": cv_results["best_epochs"],
        "best_epoch_mean": cv_results["best_epoch_mean"],
        "best_epoch_median": cv_results["best_epoch_median"],
        "resumed_folds": cv_results["resumed_folds"],
        "fold_metrics": fold_summaries_compact,
        "comparisons": comparisons,
        "informational_blends": blends,
        "leakage_checks": {
            "drop_cols_verified_absent": sanity["drop_cols_verified_absent"],
            "target_verified_absent": sanity["target_verified_absent"],
            "fold_inside_fit_functions": sanity["fold_inside_fit_functions"],
            "cv_roc_auc_threshold": leakage_auc_threshold,
            "cv_roc_auc_above_threshold": bool(
                leakage_auc_threshold is not None and float(cv_results["cv_roc_auc_mean"]) > leakage_auc_threshold
            ),
        },
        "mlflow_experiment": MLFLOW_EXPERIMENT_NAME,
        "mlflow_run_id": mlflow_run_id,
        "runtime_seconds": round(total_runtime, 2),
        "peak_rss_mb": round(peak_rss_mb, 1) if peak_rss_mb is not None else None,
    }
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    return summary_payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 5-fold CV PyTorch Tabular MLP on data/features_train.parquet.")
    parser.add_argument("--features-train-path", type=Path, default=DEFAULT_FEATURES_TRAIN_PATH)
    parser.add_argument("--folds-path", type=Path, default=DEFAULT_FOLDS_PATH)
    parser.add_argument("--categories-path", type=Path, default=DEFAULT_CATEGORIES_OUT_PATH)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--oof-out", type=Path, default=DEFAULT_OOF_MLP_PATH)
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_MLP_SUMMARY_PATH)
    parser.add_argument("--mlruns-dir", type=Path, default=DEFAULT_MLRUNS_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    summary = run_mlp_cv(
        features_train_path=args.features_train_path,
        folds_path=args.folds_path,
        categories_path=args.categories_path,
        checkpoint_dir=args.checkpoint_dir,
        oof_out=args.oof_out,
        summary_out=args.summary_out,
        mlruns_dir=args.mlruns_dir,
    )

    print("\n=== Day 9 PyTorch MLP 5-Fold CV Summary ===", flush=True)
    print(f"Mean CV ROC-AUC : {summary['cv_roc_auc_mean']:.4f} +/- {summary['cv_roc_auc_std']:.4f}", flush=True)
    print(f"Mean CV PR-AUC  : {summary['cv_pr_auc_mean']:.4f} +/- {summary['cv_pr_auc_std']:.4f}", flush=True)
    print(f"Overall OOF     : ROC-AUC = {summary['oof_roc_auc']:.4f} | PR-AUC = {summary['oof_pr_auc']:.4f}", flush=True)
    print(
        f"Mean OOF pred   : {summary['mean_oof_pred']:.6f} (train default rate = {summary['pr_auc_baseline']:.6f}, "
        f"abs diff = {summary['mean_oof_abs_diff_vs_default_rate']:.6f})",
        flush=True,
    )
    print(
        f"best_epoch      : {summary['best_epochs']} | mean = {summary['best_epoch_mean']:.1f} | "
        f"median = {summary['best_epoch_median']:.1f}",
        flush=True,
    )

    cmps = summary.get("comparisons") or {}
    for key, label in (("vs_xgb_tuned", "XGBoost (tuned)"), ("vs_xgb_day7", "XGBoost (Day 7)"), ("vs_logreg_full", "Logistic Regression")):
        if key in cmps:  # type: ignore[operator]
            c = cmps[key]  # type: ignore[index]
            print(f"\n=== Paired Comparison vs {label} ===", flush=True)
            for row in c["per_fold"]:
                print(
                    f"  Fold {row['fold']}: MLP={row['mlp_roc_auc']:.4f} vs Ref={row['ref_roc_auc']:.4f} "
                    f"(delta={row['roc_auc_delta']:+.4f}) | PR delta={row['pr_auc_delta']:+.4f}",
                    flush=True,
                )
            print(
                f"Mean ROC-AUC delta : {c['mean_roc_auc_delta']:+.4f} ({c['ref_cv_roc_auc_mean']:.4f} -> {summary['cv_roc_auc_mean']:.4f})",
                flush=True,
            )
            print(
                f"Mean PR-AUC  delta : {c['mean_pr_auc_delta']:+.4f} ({c['ref_cv_pr_auc_mean']:.4f} -> {summary['cv_pr_auc_mean']:.4f})",
                flush=True,
            )

    blends = summary.get("informational_blends")
    if blends:
        print("\n=== Informational Fixed Blends (NOT Official Model) ===", flush=True)
        for bname in ("xgb_tuned_only", "mlp_only", "blend_0.5_xgb_0.5_mlp", "blend_0.7_xgb_0.3_mlp"):
            b = blends[bname]  # type: ignore[index]
            print(f"  {bname:24s}: OOF ROC-AUC = {b['oof_roc_auc']:.4f} | OOF PR-AUC = {b['oof_pr_auc']:.4f}", flush=True)

    print(f"\nSaved artifacts : {args.oof_out}, {args.summary_out}, MLflow ({args.mlruns_dir})", flush=True)
    print(f"Total runtime   : {summary['runtime_seconds']:.1f}s | Peak RSS: {summary['peak_rss_mb']} MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
