#!/usr/bin/env python3
"""Causal validation, NumPy LSTM training with explicit BPTT, evaluation, and bridge export."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

LOOKBACK = 12
HIDDEN_SIZE = 16
EPOCHS = 14
BATCH_SIZE = 128
LEARNING_RATE = 0.003
GRAD_CLIP = 1.0
SEED = 2026


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class NumpyLSTM:
    """Pure-NumPy single-layer LSTM with linear scalar head and explicit BPTT."""

    def __init__(
        self,
        lookback: int = LOOKBACK,
        hidden_size: int = HIDDEN_SIZE,
        seed: int = SEED,
        residual: bool = False,
    ) -> None:
        self.lookback = int(lookback)
        self.hidden_size = int(hidden_size)
        self.seed = int(seed)
        self.residual = bool(residual)

        rng = np.random.default_rng(self.seed)
        h = self.hidden_size
        # Glorot/Xavier uniform initialization
        limit_x = math.sqrt(6.0 / (1 + h))
        limit_h = math.sqrt(6.0 / (h + h))
        limit_y = math.sqrt(6.0 / (h + 1))

        bias = np.zeros(4 * h, dtype=np.float64)
        if self.residual:
            # Forget-gate bias = 1.0 preserves memory cell gradients across long windows
            bias[h : 2 * h] = 1.0

        self.params: dict[str, np.ndarray] = {
            "W_x": rng.uniform(-limit_x, limit_x, size=(1, 4 * h)).astype(np.float64),
            "W_h": rng.uniform(-limit_h, limit_h, size=(h, 4 * h)).astype(np.float64),
            "b": bias,
            "W_y": rng.uniform(-limit_y, limit_y, size=(h, 1)).astype(np.float64),
            "b_y": np.zeros(1, dtype=np.float64),
        }

    def clone_params(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}

    def load_params(self, params: dict[str, np.ndarray]) -> None:
        for k in self.params:
            self.params[k] = params[k].astype(np.float64, copy=True)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Run forward pass on x of shape (B, lookback) or (B, lookback, 1)."""
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 2:
            x_arr = x_arr[:, :, np.newaxis]
        if x_arr.ndim != 3 or x_arr.shape[1] != self.lookback or x_arr.shape[2] != 1:
            raise ValueError(
                f"Expected input shape (B, {self.lookback}, 1), got {x_arr.shape}"
            )

        batch_size = x_arr.shape[0]
        h_dim = self.hidden_size
        W_x = self.params["W_x"]
        W_h = self.params["W_h"]
        b = self.params["b"]
        W_y = self.params["W_y"]
        b_y = self.params["b_y"]

        h_t = np.zeros((batch_size, h_dim), dtype=np.float64)
        c_t = np.zeros((batch_size, h_dim), dtype=np.float64)

        steps: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for s in range(self.lookback):
            x_s = x_arr[:, s, :]  # (B, 1)
            z = x_s @ W_x + h_t @ W_h + b
            i_g = sigmoid(z[:, 0:h_dim])
            f_g = sigmoid(z[:, h_dim : 2 * h_dim])
            g_g = np.tanh(z[:, 2 * h_dim : 3 * h_dim])
            o_g = sigmoid(z[:, 3 * h_dim : 4 * h_dim])

            c_next = f_g * c_t + i_g * g_g
            tanh_c = np.tanh(c_next)
            h_next = o_g * tanh_c

            steps.append((x_s, h_t, c_t, i_g, f_g, g_g, o_g, tanh_c))
            h_t = h_next
            c_t = c_next

        y_hat = (h_t @ W_y + b_y).reshape(-1)
        if self.residual:
            y_hat = y_hat + x_arr[:, -1, 0]
        cache = {"steps": steps, "h_last": h_t}
        return y_hat, cache

    def backward(
        self,
        y_hat: np.ndarray,
        y_true: np.ndarray,
        cache: dict[str, Any],
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Compute MSE loss and exact BPTT gradients."""
        y_true_arr = np.asarray(y_true, dtype=np.float64).reshape(-1)
        batch_size = y_true_arr.shape[0]
        diff = y_hat - y_true_arr
        loss = float(np.mean(diff * diff))

        dy = (2.0 * diff / batch_size)[:, np.newaxis]  # (B, 1)
        h_last = cache["h_last"]
        W_h = self.params["W_h"]
        W_y = self.params["W_y"]

        dW_y = h_last.T @ dy
        db_y = np.sum(dy, axis=0)
        dh_next = dy @ W_y.T
        dc_next = np.zeros_like(dh_next)

        dW_x = np.zeros_like(self.params["W_x"])
        dW_h = np.zeros_like(W_h)
        db = np.zeros_like(self.params["b"])

        for x_s, h_prev, c_prev, i_g, f_g, g_g, o_g, tanh_c in reversed(cache["steps"]):
            do = dh_next * tanh_c
            dc = dc_next + dh_next * o_g * (1.0 - tanh_c * tanh_c)

            df = dc * c_prev
            di = dc * g_g
            dg = dc * i_g
            dc_prev = dc * f_g

            dz_i = di * i_g * (1.0 - i_g)
            dz_f = df * f_g * (1.0 - f_g)
            dz_g = dg * (1.0 - g_g * g_g)
            dz_o = do * o_g * (1.0 - o_g)
            dz = np.concatenate([dz_i, dz_f, dz_g, dz_o], axis=1)

            dW_x += x_s.T @ dz
            dW_h += h_prev.T @ dz
            db += np.sum(dz, axis=0)

            dh_next = dz @ W_h.T
            dc_next = dc_prev

        grads = {
            "W_x": dW_x,
            "W_h": dW_h,
            "b": db,
            "W_y": dW_y,
            "b_y": db_y,
        }
        return loss, grads

    def predict(self, x: np.ndarray) -> np.ndarray:
        y_hat, _ = self.forward(x)
        return y_hat


def save_checkpoint(
    path: Path,
    model: NumpyLSTM,
    scaler_offset: float,
    scaler_scale: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        W_x=model.params["W_x"],
        W_h=model.params["W_h"],
        b=model.params["b"],
        W_y=model.params["W_y"],
        b_y=model.params["b_y"],
        scaler_offset=np.array(scaler_offset, dtype=np.float64),
        scaler_scale=np.array(scaler_scale, dtype=np.float64),
        lookback=np.array(model.lookback, dtype=np.int64),
        hidden_size=np.array(model.hidden_size, dtype=np.int64),
        seed=np.array(model.seed, dtype=np.int64),
        residual_mode=np.array(1 if model.residual else 0, dtype=np.int64),
    )


def load_checkpoint(path: Path) -> tuple[NumpyLSTM, float, float]:
    with np.load(path, allow_pickle=False) as data:
        lookback = int(data["lookback"].item())
        hidden_size = int(data["hidden_size"].item())
        seed = int(data["seed"].item())
        residual = bool(int(data["residual_mode"].item())) if "residual_mode" in data else False
        model = NumpyLSTM(lookback=lookback, hidden_size=hidden_size, seed=seed, residual=residual)
        model.load_params(
            {
                "W_x": data["W_x"],
                "W_h": data["W_h"],
                "b": data["b"],
                "W_y": data["W_y"],
                "b_y": data["b_y"],
            }
        )
        offset = float(data["scaler_offset"].item())
        scale = float(data["scaler_scale"].item())
    return model, offset, scale


def load_and_validate_trace(csv_path: Path) -> tuple[list[int], int, dict[tuple[int, int], float]]:
    """Load and strictly validate normalized input CSV (tick,vm_id,cpu_fraction)."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Input trace not found: {csv_path}")

    observations: dict[tuple[int, int], float] = {}
    vm_ids_set: set[int] = set()
    ticks_set: set[int] = set()

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"{csv_path}: CSV file is empty.") from exc

        if header != ["tick", "vm_id", "cpu_fraction"]:
            raise ValueError(
                f"{csv_path}: invalid header {header!r}; expected ['tick', 'vm_id', 'cpu_fraction']"
            )

        for row_num, row in enumerate(reader, start=2):
            if len(row) != 3:
                raise ValueError(f"{csv_path} line {row_num}: expected 3 columns, got {len(row)}")
            tick_str, vm_str, cpu_str = row[0].strip(), row[1].strip(), row[2].strip()
            try:
                tick = int(tick_str)
                vm_id = int(vm_str)
            except ValueError as exc:
                raise ValueError(
                    f"{csv_path} line {row_num}: tick and vm_id must be integers, got {row!r}"
                ) from exc
            if tick < 0 or vm_id < 0:
                raise ValueError(
                    f"{csv_path} line {row_num}: tick and vm_id must be nonnegative, got ({tick}, {vm_id})"
                )

            key = (tick, vm_id)
            if key in observations:
                raise ValueError(f"{csv_path} line {row_num}: duplicate (tick, vm_id) pair {key}")

            vm_ids_set.add(vm_id)
            ticks_set.add(tick)

            if cpu_str == "":
                # Explicit blank observation treated as missing telemetry for causal input handling
                observations[key] = math.nan
                continue

            try:
                cpu = float(cpu_str)
            except ValueError as exc:
                raise ValueError(
                    f"{csv_path} line {row_num}: non-numeric cpu_fraction {cpu_str!r}"
                ) from exc
            if not math.isfinite(cpu) or cpu < 0.0 or cpu > 1.0:
                raise ValueError(
                    f"{csv_path} line {row_num}: cpu_fraction must be finite in [0, 1], got {cpu}"
                )
            observations[key] = cpu

    if not observations:
        raise ValueError(f"{csv_path}: no data rows found.")

    vm_ids = sorted(vm_ids_set)
    min_tick = min(ticks_set)
    max_tick = max(ticks_set)
    if min_tick != 0:
        raise ValueError(f"{csv_path}: ticks must start at 0, found min_tick={min_tick}")
    num_ticks = max_tick + 1
    if num_ticks < LOOKBACK + 3:
        raise ValueError(f"{csv_path}: insufficient tick horizon ({num_ticks} ticks)")

    return vm_ids, num_ticks, observations


def build_causal_series(
    vm_ids: list[int],
    num_ticks: int,
    observations: dict[tuple[int, int], float],
) -> tuple[dict[int, list[float | None]], dict[int, list[float | None]], dict[str, Any]]:
    """Build raw target truth and causally forward-filled input series per VM."""
    raw_series: dict[int, list[float | None]] = {}
    causal_series: dict[int, list[float | None]] = {}
    missing_raw_count = 0
    forward_filled_count = 0

    for vm_id in vm_ids:
        raw_list: list[float | None] = []
        causal_list: list[float | None] = []
        last_valid: float | None = None
        for t in range(num_ticks):
            val = observations.get((t, vm_id), math.nan)
            if math.isnan(val):
                raw_list.append(None)
                missing_raw_count += 1
                causal_list.append(last_valid)
                if last_valid is not None:
                    forward_filled_count += 1
            else:
                raw_list.append(val)
                last_valid = val
                causal_list.append(val)
        raw_series[vm_id] = raw_list
        causal_series[vm_id] = causal_list

    stats = {
        "missing_raw_observations": missing_raw_count,
        "forward_filled_inputs": forward_filled_count,
    }
    return raw_series, causal_series, stats


def compute_split_boundaries(num_ticks: int) -> tuple[int, int]:
    """Chronological boundaries across all VMs: earliest 65% train, through 82% val, final 18% test."""
    train_end = int(num_ticks * 0.65)
    val_end = int(num_ticks * 0.82)
    if train_end <= LOOKBACK or val_end <= train_end or num_ticks <= val_end:
        raise ValueError(
            f"Unsupported tick count {num_ticks} for chronological split: "
            f"train_end={train_end}, val_end={val_end}"
        )
    return train_end, val_end


def fit_train_scaler(
    vm_ids: list[int],
    raw_series: dict[int, list[float | None]],
    train_end: int,
) -> tuple[float, float]:
    """Fit min/max scaler strictly on observed training-split values only."""
    train_vals = [
        val
        for vm_id in vm_ids
        for val in raw_series[vm_id][:train_end]
        if val is not None
    ]
    if not train_vals:
        raise ValueError("No valid training observations found to fit scaler.")
    offset = float(min(train_vals))
    scale = float(max(max(train_vals) - offset, 1e-8))
    return offset, scale


def build_split_windows(
    vm_ids: list[int],
    raw_series: dict[int, list[float | None]],
    causal_series: dict[int, list[float | None]],
    start_tick: int,
    end_tick: int,
    scaler_offset: float,
    scaler_scale: float,
    lookback: int = LOOKBACK,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Construct causal sliding windows [t-lookback .. t-1] -> t for ticks in [start_tick, end_tick)."""
    x_list: list[list[float]] = []
    y_scaled_list: list[float] = []
    meta_rows: list[tuple[int, int, float, float]] = []  # (tick, vm_id, observed_t_minus_1, actual_t)
    exclusions: list[dict[str, Any]] = []

    effective_start = max(lookback, start_tick)
    for t in range(effective_start, end_tick):
        for vm_id in vm_ids:
            target = raw_series[vm_id][t]
            if target is None:
                exclusions.append({"tick": t, "vm_id": vm_id, "reason": "missing_target_truth"})
                continue
            window_vals = causal_series[vm_id][t - lookback : t]
            if len(window_vals) != lookback or any(v is None for v in window_vals):
                exclusions.append({"tick": t, "vm_id": vm_id, "reason": "insufficient_causal_history"})
                continue

            obs_prev = float(window_vals[-1])
            scaled_window = [(float(v) - scaler_offset) / scaler_scale for v in window_vals]
            x_list.append(scaled_window)
            y_scaled_list.append((float(target) - scaler_offset) / scaler_scale)
            meta_rows.append((t, vm_id, obs_prev, float(target)))

    if not x_list:
        return (
            np.empty((0, lookback), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
            np.empty((0, 2), dtype=np.int64),
            np.empty((0, 2), dtype=np.float64),
            exclusions,
        )

    x_arr = np.asarray(x_list, dtype=np.float64)
    y_arr = np.asarray(y_scaled_list, dtype=np.float64)
    keys_arr = np.asarray([(r[0], r[1]) for r in meta_rows], dtype=np.int64)
    raw_ref_arr = np.asarray([(r[2], r[3]) for r in meta_rows], dtype=np.float64)
    return x_arr, y_arr, keys_arr, raw_ref_arr, exclusions


def compute_metrics(preds: np.ndarray, actuals: np.ndarray) -> dict[str, float]:
    err = preds - actuals
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err * err))
    rmse = float(math.sqrt(mse))
    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "mae_pct_points": mae * 100.0,
        "rmse_pct_points": rmse * 100.0,
    }


def train_lstm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    grad_clip: float = GRAD_CLIP,
    seed: int = SEED,
    variant: str = "baseline",
    patience: int | None = None,
) -> tuple[NumpyLSTM, int, float, list[dict[str, float]]]:
    """Train NumPy LSTM with Adam and persist lowest-validation-MSE checkpoint."""
    if variant not in ("baseline", "residual"):
        raise ValueError(f"Unsupported LSTM variant: {variant!r}")
    model = NumpyLSTM(
        lookback=x_train.shape[1],
        hidden_size=HIDDEN_SIZE,
        seed=seed,
        residual=(variant == "residual"),
    )
    rng = np.random.default_rng(seed)

    # Adam state
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    m_state = {k: np.zeros_like(v) for k, v in model.params.items()}
    v_state = {k: np.zeros_like(v) for k, v in model.params.items()}
    step_t = 0

    best_val_mse = float("inf")
    best_epoch = 0
    best_params = model.clone_params()
    history: list[dict[str, float]] = []
    epochs_without_improvement = 0

    n_train = x_train.shape[0]
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n_train)
        epoch_losses: list[float] = []
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[idx]
            yb = y_train[idx]

            y_hat, cache = model.forward(xb)
            loss, grads = model.backward(y_hat, yb, cache)
            epoch_losses.append(loss)

            step_t += 1
            for name, param in model.params.items():
                g = np.clip(grads[name], -grad_clip, grad_clip)
                m_state[name] = beta1 * m_state[name] + (1.0 - beta1) * g
                v_state[name] = beta2 * v_state[name] + (1.0 - beta2) * (g * g)
                m_hat = m_state[name] / (1.0 - beta1**step_t)
                v_hat = v_state[name] / (1.0 - beta2**step_t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)

        val_hat = model.predict(x_val)
        val_diff = val_hat - y_val
        val_mse = float(np.mean(val_diff * val_diff))
        train_mse = float(np.mean(epoch_losses))

        history.append({"epoch": epoch, "train_scaled_mse": train_mse, "val_scaled_mse": val_mse})
        if val_mse < best_val_mse - 1e-9:
            best_val_mse = val_mse
            best_epoch = epoch
            best_params = model.clone_params()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if patience is not None and patience > 0 and epochs_without_improvement >= patience:
                break

    model.load_params(best_params)
    return model, best_epoch, best_val_mse, history


def write_bridge_csv(
    path: Path,
    keys: np.ndarray,
    obs_preds: np.ndarray,
    lstm_preds: np.ndarray,
    actuals: np.ndarray,
) -> None:
    """Write Bridge CSV v1 sorted by ascending (tick, vm_id)."""
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["tick", "vm_id", "observed_cpu", "forecast_cpu", "actual_cpu"])
        for idx in order:
            writer.writerow(
                [
                    int(keys[idx, 0]),
                    int(keys[idx, 1]),
                    f"{obs_preds[idx]:.6f}",
                    f"{lstm_preds[idx]:.6f}",
                    f"{actuals[idx]:.6f}",
                ]
            )


def run_forecast_pipeline(
    input_csv: Path = Path("data/planetlab.csv"),
    out_dir: Path = Path("results"),
    manifest_path: Path | None = Path("data/planetlab.manifest.json"),
    require_complete_test: bool = True,
    epochs: int = EPOCHS,
    variant: str = "baseline",
    patience: int | None = None,
    export_val: bool = False,
) -> dict[str, Any]:
    vm_ids, num_ticks, observations = load_and_validate_trace(input_csv)
    raw_series, causal_series, causal_stats = build_causal_series(vm_ids, num_ticks, observations)
    train_end, val_end = compute_split_boundaries(num_ticks)
    scaler_offset, scaler_scale = fit_train_scaler(vm_ids, raw_series, train_end)

    x_train, y_train, _, _, excl_train = build_split_windows(
        vm_ids, raw_series, causal_series, 0, train_end, scaler_offset, scaler_scale
    )
    x_val, y_val, val_keys, val_refs, excl_val = build_split_windows(
        vm_ids, raw_series, causal_series, train_end, val_end, scaler_offset, scaler_scale
    )
    x_test, _, test_keys, test_refs, excl_test = build_split_windows(
        vm_ids, raw_series, causal_series, val_end, num_ticks, scaler_offset, scaler_scale
    )

    if x_train.shape[0] == 0 or x_val.shape[0] == 0 or x_test.shape[0] == 0:
        raise ValueError(
            f"Empty split windows: train={x_train.shape[0]}, val={x_val.shape[0]}, test={x_test.shape[0]}"
        )
    if require_complete_test and excl_test:
        raise ValueError(
            f"Incomplete test coverage ({len(excl_test)} excluded test VM-ticks); "
            "benchmark replay requires known realized workloads for all VMs/ticks."
        )

    model, best_epoch, best_val_mse, history = train_lstm(
        x_train, y_train, x_val, y_val, epochs=epochs, variant=variant, patience=patience
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "lstm.npz"
    save_checkpoint(checkpoint_path, model, scaler_offset, scaler_scale)

    # Reload checkpoint without pickle to verify serialization round-trip directly
    loaded_model, loaded_offset, loaded_scale = load_checkpoint(checkpoint_path)
    test_scaled_preds = loaded_model.predict(x_test)
    lstm_preds = np.clip(test_scaled_preds * loaded_scale + loaded_offset, 0.0, 1.0)
    persistence_preds = np.clip(test_refs[:, 0], 0.0, 1.0)
    actuals = test_refs[:, 1]

    if not (np.all(np.isfinite(lstm_preds)) and np.all(np.isfinite(persistence_preds))):
        raise RuntimeError("Non-finite forecast values encountered.")

    lstm_metrics = compute_metrics(lstm_preds, actuals)
    persistence_metrics = compute_metrics(persistence_preds, actuals)

    bridge_path = out_dir / "forecast.csv"
    write_bridge_csv(bridge_path, test_keys, persistence_preds, lstm_preds, actuals)

    if export_val and not excl_val:
        val_scaled_preds = loaded_model.predict(x_val)
        val_lstm_preds = np.clip(val_scaled_preds * loaded_scale + loaded_offset, 0.0, 1.0)
        val_pers_preds = np.clip(val_refs[:, 0], 0.0, 1.0)
        write_bridge_csv(out_dir / "forecast_val.csv", val_keys, val_pers_preds, val_lstm_preds, val_refs[:, 1])

    dataset_meta: dict[str, Any] = {}
    if manifest_path and manifest_path.exists():
        dataset_meta = json.loads(manifest_path.read_text(encoding="utf-8"))

    forecast_summary: dict[str, Any] = {
        "schema_version": "forecast.v1",
        "input_csv": str(input_csv).replace("\\", "/"),
        "input_sha256": sha256_file(input_csv),
        "dataset_manifest": dataset_meta,
        "vm_count": len(vm_ids),
        "total_ticks": num_ticks,
        "splits": {
            "train_ticks": [0, train_end - 1],
            "val_ticks": [train_end, val_end - 1],
            "test_ticks": [val_end, num_ticks - 1],
            "train_samples": int(x_train.shape[0]),
            "val_samples": int(x_val.shape[0]),
            "test_samples": int(x_test.shape[0]),
        },
        "causal_preprocessing": {
            **causal_stats,
            "excluded_train_windows": len(excl_train),
            "excluded_val_windows": len(excl_val),
            "excluded_test_windows": len(excl_test),
        },
        "scaler": {
            "type": "min_max_train_only",
            "offset": loaded_offset,
            "scale": loaded_scale,
        },
        "model": {
            "type": f"numpy_lstm_bptt_{variant}",
            "variant": variant,
            "lookback": LOOKBACK,
            "hidden_size": HIDDEN_SIZE,
            "epochs": epochs,
            "epochs_run": len(history),
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "grad_clip": GRAD_CLIP,
            "seed": SEED,
            "best_epoch": best_epoch,
            "best_val_scaled_mse": best_val_mse,
            "checkpoint": str(checkpoint_path).replace("\\", "/"),
            "training_history": history,
        },
        "units": {
            "mae": "cpu_fraction",
            "mse": "cpu_fraction^2",
            "rmse": "cpu_fraction",
            "mae_pct_points": "percentage_points",
            "rmse_pct_points": "percentage_points",
        },
        "evaluation": {
            "test_samples": int(x_test.shape[0]),
            "test_ticks_count": int(num_ticks - val_end),
            "lstm": lstm_metrics,
            "persistence": persistence_metrics,
        },
        "bridge_csv": str(bridge_path).replace("\\", "/"),
        "bridge_csv_sha256": sha256_file(bridge_path),
    }

    json_path = out_dir / "forecast.json"
    json_path.write_text(json.dumps(forecast_summary, indent=2) + "\n", encoding="utf-8")
    return forecast_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NumPy LSTM and export forecast bridge.")
    parser.add_argument("--input", type=Path, default=Path("data/planetlab.csv"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--manifest", type=Path, default=Path("data/planetlab.manifest.json"))
    parser.add_argument("--allow-incomplete-test", action="store_true")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--variant", choices=["baseline", "residual"], default="baseline")
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--export-val", action="store_true")
    args = parser.parse_args()

    manifest = args.manifest if args.manifest.exists() else None
    summary = run_forecast_pipeline(
        input_csv=args.input,
        out_dir=args.out,
        manifest_path=manifest,
        require_complete_test=not args.allow_incomplete_test,
        epochs=args.epochs,
        variant=args.variant,
        patience=args.patience if args.patience > 0 else None,
        export_val=args.export_val,
    )
    lstm_eval = summary["evaluation"]["lstm"]
    pers_eval = summary["evaluation"]["persistence"]
    print(
        f"LSTM (best epoch {summary['model']['best_epoch']}): "
        f"MAE={lstm_eval['mae_pct_points']:.2f} pp, RMSE={lstm_eval['rmse_pct_points']:.2f} pp | "
        f"Persistence: MAE={pers_eval['mae_pct_points']:.2f} pp, RMSE={pers_eval['rmse_pct_points']:.2f} pp"
    )


if __name__ == "__main__":
    main()
