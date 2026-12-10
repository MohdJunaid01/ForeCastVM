#!/usr/bin/env python3
"""Validation-split-only tuner for predictive weights and migration hysteresis."""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path
from typing import Any

from deps import resolve_java_dependencies
from forecast import run_forecast_pipeline
from run import compile_simulator, run_simulator


def read_policy_metrics(metrics_csv: Path, policy: str = "PREDICTIVE") -> dict[str, float]:
    with metrics_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["policy"] == policy:
                return {
                    "energy": float(row["modeled_energy_kwh"]),
                    "sla_miss": float(row["sla_miss_rate_pct"]),
                    "migrations": float(row["logical_migrations"]),
                }
    raise KeyError(f"Policy {policy} not found in {metrics_csv}")


def tune_on_validation(
    input_csv: Path = Path("data/planetlab.csv"),
    out_dir: Path = Path("results_improved"),
    variant: str = "residual",
    epochs: int = 40,
    patience: int = 8,
    stress: float = 4.0,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jars_dir = Path(".cache/jars")
    ecj_jar, cp_jars = resolve_java_dependencies(jars_dir)
    build_dir = Path("simulator/build")
    compile_simulator(ecj_jar, cp_jars, build_dir)

    # Export validation bridge forecast_val.csv strictly from ticks 187..235
    run_forecast_pipeline(
        input_csv=input_csv,
        out_dir=out_dir,
        manifest_path=Path("data/planetlab.manifest.json") if Path("data/planetlab.manifest.json").exists() else None,
        epochs=epochs,
        variant=variant,
        patience=patience,
        export_val=True,
    )
    val_bridge = out_dir / "forecast_val.csv"
    if not val_bridge.exists():
        raise FileNotFoundError(f"Expected validation bridge CSV at {val_bridge}")

    candidates = [
        {"weights": [0.45, 0.15, 1.40, 0.10], "hysteresis": 0.00},  # Stage 1 baseline config
        {"weights": [0.45, 0.15, 1.40, 0.10], "hysteresis": 0.75},
        {"weights": [0.45, 0.15, 1.40, 0.10], "hysteresis": 0.80},
        {"weights": [0.45, 0.15, 1.40, 0.10], "hysteresis": 0.85},
        {"weights": [0.45, 0.35, 1.60, 0.05], "hysteresis": 0.80},
        {"weights": [0.35, 0.35, 1.80, 0.00], "hysteresis": 0.80},
        {"weights": [0.55, 0.25, 1.40, 0.05], "hysteresis": 0.75},
    ]

    trials: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for idx, cand in enumerate(candidates):
            nat_dir = tmp_path / f"cand_{idx}_nat"
            str_dir = tmp_path / f"cand_{idx}_str"
            run_simulator(
                build_dir=build_dir,
                jars_dir=jars_dir,
                forecast_csv=val_bridge,
                out_dir=nat_dir,
                stress=1.0,
                weights=cand["weights"],
                hysteresis=cand["hysteresis"],
                include_da=False,
            )
            run_simulator(
                build_dir=build_dir,
                jars_dir=jars_dir,
                forecast_csv=val_bridge,
                out_dir=str_dir,
                stress=stress,
                weights=cand["weights"],
                hysteresis=cand["hysteresis"],
                include_da=False,
            )
            nat_m = read_policy_metrics(nat_dir / "metrics.csv", "PREDICTIVE")
            str_m = read_policy_metrics(str_dir / "metrics.csv", "PREDICTIVE")
            trials.append({"candidate": cand, "natural": nat_m, "stress": str_m})

    base = trials[0]
    for tr in trials:
        # Balanced validation objective normalized to baseline trial[0]
        nat_e_ratio = tr["natural"]["energy"] / max(base["natural"]["energy"], 1e-6)
        str_e_ratio = tr["stress"]["energy"] / max(base["stress"]["energy"], 1e-6)
        nat_sla_delta = tr["natural"]["sla_miss"] - base["natural"]["sla_miss"]
        str_sla_delta = tr["stress"]["sla_miss"] - base["stress"]["sla_miss"]
        # Penalize SLA misses strongly while rewarding lower energy across both scenarios
        tr["val_objective"] = (
            0.35 * nat_e_ratio
            + 0.35 * str_e_ratio
            + 0.15 * nat_sla_delta
            + 0.08 * str_sla_delta
        )

    best = min(trials, key=lambda t: t["val_objective"])
    report = {
        "split_used": "validation_only_no_test_leakage",
        "variant": variant,
        "best_candidate": best["candidate"],
        "best_validation_metrics": {"natural": best["natural"], "stress": best["stress"]},
        "baseline_validation_metrics": {"natural": base["natural"], "stress": base["stress"]},
        "trials": trials,
    }
    tuning_path = out_dir / "tuning_val.json"
    tuning_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune predictive weights and hysteresis strictly on validation split.")
    parser.add_argument("--input", type=Path, default=Path("data/planetlab.csv"))
    parser.add_argument("--out", type=Path, default=Path("results_improved"))
    parser.add_argument("--variant", choices=["baseline", "residual"], default="residual")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--stress", type=float, default=4.0)
    args = parser.parse_args()

    res = tune_on_validation(
        input_csv=args.input,
        out_dir=args.out,
        variant=args.variant,
        epochs=args.epochs,
        patience=args.patience,
        stress=args.stress,
    )
    bc = res["best_candidate"]
    bm = res["best_validation_metrics"]
    print(
        f"Best val config: weights={bc['weights']} hysteresis={bc['hysteresis']} | "
        f"Nat: {bm['natural']['energy']:.3f} kWh, {bm['natural']['sla_miss']:.2f}% SLA, {int(bm['natural']['migrations'])} mig | "
        f"Str: {bm['stress']['energy']:.3f} kWh, {bm['stress']['sla_miss']:.2f}% SLA, {int(bm['stress']['migrations'])} mig"
    )


if __name__ == "__main__":
    main()
