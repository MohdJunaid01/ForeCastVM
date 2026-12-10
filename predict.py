#!/usr/bin/env python3
"""Run single-step CPU prediction from a saved lstm.npz checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from forecast import load_checkpoint


def predict_from_series(model_path: Path, series: list[float]) -> float:
    model, offset, scale = load_checkpoint(model_path)
    if len(series) < model.lookback:
        raise ValueError(
            f"Expected at least {model.lookback} chronological readings, got {len(series)}"
        )
    window = np.asarray(series[-model.lookback :], dtype=np.float64)
    if not np.all(np.isfinite(window)) or np.any(window < 0.0) or np.any(window > 1.0):
        raise ValueError("All input readings must be finite CPU fractions in [0, 1].")

    scaled = ((window - offset) / scale)[np.newaxis, :]
    y_scaled = model.predict(scaled)[0]
    pred = float(np.clip(y_scaled * scale + offset, 0.0, 1.0))
    if not math.isfinite(pred):
        raise RuntimeError("Model produced non-finite prediction.")
    return pred


def parse_series_arg(values_arg: list[str] | None, csv_arg: Path | None, vm_id: int) -> list[float]:
    if values_arg:
        raw_tokens: list[str] = []
        for item in values_arg:
            raw_tokens.extend(tok.strip() for tok in item.split(",") if tok.strip())
        return [float(tok) for tok in raw_tokens]

    if csv_arg is not None:
        rows: list[tuple[int, float]] = []
        with csv_arg.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if "vm_id" in row and int(row["vm_id"]) != vm_id:
                    continue
                val = float(row["cpu_fraction"])
                tick = int(row["tick"]) if "tick" in row else len(rows)
                rows.append((tick, val))
        rows.sort(key=lambda r: r[0])
        return [r[1] for r in rows]

    raise ValueError("Provide either --values or --csv.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict next 5-minute CPU fraction for one VM.")
    parser.add_argument("--model", type=Path, default=Path("results/lstm.npz"))
    parser.add_argument("--values", nargs="+", help="12 or more chronological CPU fractions in [0, 1]")
    parser.add_argument("--csv", type=Path, help="Normalized trace CSV (with tick,vm_id,cpu_fraction)")
    parser.add_argument("--vm-id", type=int, default=0, help="VM ID to extract when using --csv")
    args = parser.parse_args()

    series = parse_series_arg(args.values, args.csv, args.vm_id)
    pred = predict_from_series(args.model, series)
    print(json.dumps({"forecast_cpu": round(pred, 6), "lookback_used": len(series[-12:])}))


if __name__ == "__main__":
    main()
