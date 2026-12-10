#!/usr/bin/env python3
"""End-to-end ForeCastVM Stage 1 orchestrator: data -> LSTM -> CloudSim Plus -> SQLite/dashboard."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from deps import resolve_java_dependencies
from fetch_trace import fetch_and_normalize
from forecast import run_forecast_pipeline
from report import generate_reports


def compile_simulator(ecj_jar: Path, classpath_jars: list[Path], build_dir: Path) -> None:
    java_src = Path("simulator/src/main/java/forecastvm/Simulator.java")
    if not java_src.exists():
        raise FileNotFoundError(f"Missing Java simulator source: {java_src}")

    build_dir.mkdir(parents=True, exist_ok=True)
    cp_sep = os.pathsep.join(str(p) for p in classpath_jars)
    cmd = [
        "java",
        "-jar",
        str(ecj_jar),
        "-17",
        "-cp",
        cp_sep,
        "-d",
        str(build_dir),
        str(java_src),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"ECJ compilation failed (exit {res.returncode}):\n{res.stdout}\n{res.stderr}"
        )


def run_simulator(
    build_dir: Path,
    jars_dir: Path,
    forecast_csv: Path,
    out_dir: Path,
    stress: float,
    weights: list[float],
    step_seconds: float = 300.0,
    hysteresis: float = 0.0,
    include_da: bool = False,
) -> None:
    cp_sep = os.pathsep.join([str(build_dir), str(jars_dir / "*")])
    cmd = [
        "java",
        "-cp",
        cp_sep,
        "forecastvm.Simulator",
        "--forecast",
        str(forecast_csv),
        "--out",
        str(out_dir),
        "--stress",
        str(stress),
        "--step-seconds",
        str(step_seconds),
        "--hysteresis",
        str(hysteresis),
        "--weights",
        *[str(w) for w in weights],
    ]
    if include_da:
        cmd.append("--include-da")
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"CloudSim Plus simulator failed (stress={stress}, exit={res.returncode}):\n"
            f"{res.stdout}\n{res.stderr}"
        )
    if res.stdout.strip():
        print(res.stdout.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full ForeCastVM Stage 1 pipeline.")
    parser.add_argument(
        "--weights",
        nargs=4,
        type=float,
        default=[0.45, 0.15, 1.4, 0.1],
        metavar=("W_ENERGY", "W_MIGRATION", "W_SLA", "W_UTIL"),
        help="Predictive scheduler weights (default: 0.45 0.15 1.4 0.1)",
    )
    parser.add_argument(
        "--stress",
        type=float,
        default=4.0,
        help="Stress scenario multiplier (default: 4.0)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results"),
        help="Output directory for generated artifacts (default: results)",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/planetlab.csv"),
        help="Input normalized trace CSV (default: data/planetlab.csv)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/planetlab.manifest.json"),
        help="Input dataset manifest JSON",
    )
    parser.add_argument("--skip-fetch", action="store_true", help="Skip fetching trace if CSV already exists")
    parser.add_argument("--skip-train", action="store_true", help="Skip LSTM training if forecast artifacts exist")
    parser.add_argument("--variant", choices=["baseline", "residual"], default="baseline")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--hysteresis", type=float, default=0.0)
    parser.add_argument("--include-da", action="store_true")
    parser.add_argument("--export-val", action="store_true")
    args = parser.parse_args()

    for w in args.weights:
        if w < 0:
            raise ValueError(f"All predictive weights must be nonnegative, got {args.weights}")
    if args.stress <= 0:
        raise ValueError(f"Stress multiplier must be > 0, got {args.stress}")
    if args.hysteresis < 0:
        raise ValueError(f"Hysteresis must be >= 0, got {args.hysteresis}")

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Resolving Java dependencies and compiling Simulator.java with ECJ 3.38.0...")
    jars_dir = Path(".cache/jars")
    ecj_jar, cp_jars = resolve_java_dependencies(jars_dir)
    build_dir = Path("simulator/build")
    compile_simulator(ecj_jar, cp_jars, build_dir)

    default_input = Path("data/planetlab.csv")
    if args.input == default_input and not args.skip_fetch:
        print("[2/5] Fetching/verifying pinned PlanetLab 20110303 trace...")
        fetch_and_normalize(
            out_csv=default_input,
            out_manifest=args.manifest,
            cache_dir=Path("data/raw/planetlab_20110303"),
        )
    else:
        print(f"[2/5] Using existing trace input: {args.input}")
        if not args.input.exists():
            raise FileNotFoundError(f"Input trace not found: {args.input}")

    forecast_csv = out_dir / "forecast.csv"
    forecast_json = out_dir / "forecast.json"
    if args.skip_train and forecast_csv.exists() and forecast_json.exists():
        print("[3/5] Reusing existing forecast artifacts...")
    else:
        print("[3/5] Training NumPy LSTM and generating forecast bridge...")
        manifest_path = args.manifest if args.manifest.exists() else None
        summary = run_forecast_pipeline(
            input_csv=args.input,
            out_dir=out_dir,
            manifest_path=manifest_path,
            require_complete_test=True,
            epochs=args.epochs,
            variant=args.variant,
            patience=args.patience if args.patience > 0 else None,
            export_val=args.export_val,
        )
        lstm_m = summary["evaluation"]["lstm"]
        pers_m = summary["evaluation"]["persistence"]
        print(
            f"      LSTM MAE={lstm_m['mae_pct_points']:.2f} pp (RMSE={lstm_m['rmse_pct_points']:.2f} pp) | "
            f"Persistence MAE={pers_m['mae_pct_points']:.2f} pp (RMSE={pers_m['rmse_pct_points']:.2f} pp)"
        )

    print("[4/5] Running CloudSim Plus 6.4.3 simulator (natural 1.0x and stress replay)...")
    run_simulator(
        build_dir=build_dir,
        jars_dir=jars_dir,
        forecast_csv=forecast_csv,
        out_dir=out_dir / "natural",
        stress=1.0,
        weights=args.weights,
        hysteresis=args.hysteresis,
        include_da=args.include_da,
    )
    run_simulator(
        build_dir=build_dir,
        jars_dir=jars_dir,
        forecast_csv=forecast_csv,
        out_dir=out_dir / "stress",
        stress=args.stress,
        weights=args.weights,
        hysteresis=args.hysteresis,
        include_da=args.include_da,
    )

    print("[5/5] Generating SQLite database and offline HTML dashboard...")
    artifacts = generate_reports(out_dir=out_dir)
    print(f"Done. Outputs written to {out_dir}/ (dashboard: {artifacts['dashboard']})")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
