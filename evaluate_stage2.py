#!/usr/bin/env python3
"""Stage 2 unseen-date generalization evaluation using a frozen LSTM checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from deps import resolve_java_dependencies
from fetch_trace import fetch_and_normalize
from forecast import (
    LOOKBACK,
    build_causal_series,
    build_split_windows,
    compute_metrics,
    load_and_validate_trace,
    load_checkpoint,
    sha256_file,
    write_bridge_csv,
)
from report import generate_reports
from run import compile_simulator, run_simulator


def evaluate_unseen_date(
    trace_date: str = "20110306",
    model_path: Path = Path("results_improved/lstm.npz"),
    out_dir: Path = Path("results_stage2"),
    weights: list[float] | None = None,
    hysteresis: float = 0.80,
    stress: float = 4.0,
    include_da: bool = True,
) -> dict[str, Any]:
    if weights is None:
        weights = [0.45, 0.15, 1.4, 0.1]
    if not model_path.exists():
        raise FileNotFoundError(f"Frozen model checkpoint not found: {model_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_path, out_dir / "lstm.npz")
    data_csv = Path(f"data/planetlab_{trace_date}.csv")
    data_manifest = Path(f"data/planetlab_{trace_date}.manifest.json")
    cache_dir = Path(f"data/raw/planetlab_{trace_date}")

    manifest = fetch_and_normalize(
        out_csv=data_csv,
        out_manifest=data_manifest,
        cache_dir=cache_dir,
        trace_date=trace_date,
    )

    vm_ids, num_ticks, observations = load_and_validate_trace(data_csv)
    raw_series, causal_series, causal_stats = build_causal_series(vm_ids, num_ticks, observations)

    # Load FROZEN checkpoint & scaler without retraining or refitting
    model, offset, scale = load_checkpoint(model_path)
    x_eval, _, eval_keys, eval_refs, excl = build_split_windows(
        vm_ids, raw_series, causal_series, LOOKBACK, num_ticks, offset, scale, lookback=model.lookback
    )
    if excl:
        raise RuntimeError(f"Unexpected exclusions on unseen date {trace_date}: {len(excl)}")

    scaled_preds = model.predict(x_eval)
    lstm_preds = np.clip(scaled_preds * scale + offset, 0.0, 1.0)
    persistence_preds = np.clip(eval_refs[:, 0], 0.0, 1.0)
    actuals = eval_refs[:, 1]

    lstm_metrics = compute_metrics(lstm_preds, actuals)
    pers_metrics = compute_metrics(persistence_preds, actuals)

    bridge_path = out_dir / "forecast.csv"
    write_bridge_csv(bridge_path, eval_keys, persistence_preds, lstm_preds, actuals)

    forecast_summary = {
        "schema_version": "forecast.v1",
        "stage": "stage2_frozen_unseen_date",
        "input_csv": str(data_csv).replace("\\", "/"),
        "input_sha256": sha256_file(data_csv),
        "dataset_manifest": manifest,
        "vm_count": len(vm_ids),
        "total_ticks": num_ticks,
        "splits": {
            "train_ticks": [0, 0],
            "val_ticks": [0, 0],
            "test_ticks": [LOOKBACK, num_ticks - 1],
            "train_samples": 0,
            "val_samples": 0,
            "test_samples": int(x_eval.shape[0]),
        },
        "causal_preprocessing": causal_stats,
        "scaler": {"type": "frozen_from_stage1_train", "offset": offset, "scale": scale},
        "model": {
            "type": f"frozen_numpy_lstm_{'residual' if model.residual else 'baseline'}",
            "lookback": model.lookback,
            "hidden_size": model.hidden_size,
            "epochs": 0,
            "best_epoch": 0,
            "seed": model.seed,
            "checkpoint": str(model_path).replace("\\", "/"),
        },
        "evaluation": {
            "test_samples": int(x_eval.shape[0]),
            "test_ticks_count": int(num_ticks - LOOKBACK),
            "lstm": lstm_metrics,
            "persistence": pers_metrics,
        },
        "bridge_csv": str(bridge_path).replace("\\", "/"),
        "bridge_csv_sha256": sha256_file(bridge_path),
    }
    (out_dir / "forecast.json").write_text(json.dumps(forecast_summary, indent=2) + "\n", encoding="utf-8")

    jars_dir = Path(".cache/jars")
    ecj_jar, cp_jars = resolve_java_dependencies(jars_dir)
    build_dir = Path("simulator/build")
    compile_simulator(ecj_jar, cp_jars, build_dir)

    run_simulator(
        build_dir=build_dir,
        jars_dir=jars_dir,
        forecast_csv=bridge_path,
        out_dir=out_dir / "natural",
        stress=1.0,
        weights=weights,
        hysteresis=hysteresis,
        include_da=include_da,
    )
    run_simulator(
        build_dir=build_dir,
        jars_dir=jars_dir,
        forecast_csv=bridge_path,
        out_dir=out_dir / "stress",
        stress=stress,
        weights=weights,
        hysteresis=hysteresis,
        include_da=include_da,
    )
    generate_reports(out_dir=out_dir)

    # Write concise Stage 2 summary markdown
    def load_metrics_rows(p: Path) -> list[dict[str, str]]:
        with p.open("r", newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    nat_rows = load_metrics_rows(out_dir / "natural" / "metrics.csv")
    str_rows = load_metrics_rows(out_dir / "stress" / "metrics.csv")

    lines = [
        f"# Stage 2 Unseen-Date Generalization Report (PlanetLab {trace_date})",
        "",
        f"- **Frozen Checkpoint**: `{model_path}` (no retraining, scaler frozen at `offset={offset}`, `scale={scale}`)",
        f"- **Unseen Dataset**: `PlanetLab {trace_date}` (`{len(vm_ids)}` VMs, ticks `{LOOKBACK}–{num_ticks - 1}`, `{x_eval.shape[0]}` forecasts)",
        f"- **LSTM**: MAE **{lstm_metrics['mae_pct_points']:.2f} pp**, RMSE **{lstm_metrics['rmse_pct_points']:.2f} pp**",
        f"- **Persistence (`t−1`)**: MAE **{pers_metrics['mae_pct_points']:.2f} pp**, RMSE **{pers_metrics['rmse_pct_points']:.2f} pp**",
        "",
        "## Natural (1.0×)",
        "| Policy | Energy (kWh) | SLA Miss (%) | Logical Migrations | Mean Response (s) |",
        "|---|---|---|---|---|",
    ]
    for r in nat_rows:
        lines.append(
            f"| `{r['policy']}` | {float(r['modeled_energy_kwh']):.3f} | {float(r['sla_miss_rate_pct']):.2f}% | "
            f"{r['logical_migrations']} | {float(r['mean_response_sec']):.2f} |"
        )
    lines.extend(
        [
            "",
            f"## Stress ({stress}×)",
            "| Policy | Energy (kWh) | SLA Miss (%) | Logical Migrations | Mean Response (s) |",
            "|---|---|---|---|---|",
        ]
    )
    for r in str_rows:
        lines.append(
            f"| `{r['policy']}` | {float(r['modeled_energy_kwh']):.3f} | {float(r['sla_miss_rate_pct']):.2f}% | "
            f"{r['logical_migrations']} | {float(r['mean_response_sec']):.2f} |"
        )
    (out_dir / "STAGE2-REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {"forecast": forecast_summary, "natural": nat_rows, "stress": str_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 unseen-date evaluation with frozen LSTM.")
    parser.add_argument("--date", default="20110306")
    parser.add_argument("--model", type=Path, default=Path("results_improved/lstm.npz"))
    parser.add_argument("--out", type=Path, default=Path("results_stage2"))
    parser.add_argument("--weights", nargs=4, type=float, default=[0.45, 0.15, 1.4, 0.1])
    parser.add_argument("--hysteresis", type=float, default=0.80)
    parser.add_argument("--stress", type=float, default=4.0)
    parser.add_argument("--no-da", action="store_true")
    args = parser.parse_args()

    res = evaluate_unseen_date(
        trace_date=args.date,
        model_path=args.model,
        out_dir=args.out,
        weights=args.weights,
        hysteresis=args.hysteresis,
        stress=args.stress,
        include_da=not args.no_da,
    )
    lm = res["forecast"]["evaluation"]["lstm"]
    pm = res["forecast"]["evaluation"]["persistence"]
    print(
        f"Stage 2 ({args.date}): LSTM MAE={lm['mae_pct_points']:.2f} pp (RMSE={lm['rmse_pct_points']:.2f} pp) | "
        f"Persistence MAE={pm['mae_pct_points']:.2f} pp (RMSE={pm['rmse_pct_points']:.2f} pp)"
    )


if __name__ == "__main__":
    main()
