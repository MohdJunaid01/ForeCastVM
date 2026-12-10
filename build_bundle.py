#!/usr/bin/env python3
"""Bundle verified Stage 1 and Improved simulation exports into compressed JSON for desktop_app.py."""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_run_bundle(run_dir: Path) -> dict[str, Any]:
    fjson = json.loads((run_dir / "forecast.json").read_text(encoding="utf-8"))
    with (run_dir / "forecast.csv").open("r", newline="", encoding="utf-8") as f:
        frows = list(csv.DictReader(f))

    by_tick: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
    forecast_inputs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in frows:
        t = int(r["tick"])
        obs = float(r["observed_cpu"])
        fc = float(r["forecast_cpu"])
        act = float(r["actual_cpu"])
        by_tick[t].append((act, fc, obs))
        forecast_inputs[str(t)].append(
            {"vm": int(r["vm_id"]), "obs": round(obs, 6), "fc": round(fc, 6), "act": round(act, 6)}
        )

    agg_series = []
    for t in sorted(by_tick):
        items = by_tick[t]
        n = len(items)
        agg_series.append(
            {
                "tick": t,
                "actual_pct": round(100.0 * sum(x[0] for x in items) / n, 3),
                "lstm_pct": round(100.0 * sum(x[1] for x in items) / n, 3),
                "pers_pct": round(100.0 * sum(x[2] for x in items) / n, 3),
            }
        )

    scenarios: dict[str, Any] = {}
    for scen in ("natural", "stress"):
        sdir = run_dir / scen
        sim_json = json.loads((sdir / "simulation.json").read_text(encoding="utf-8"))
        with (sdir / "metrics.csv").open("r", newline="", encoding="utf-8") as f:
            metrics = list(csv.DictReader(f))
        with (sdir / "timeline.csv").open("r", newline="", encoding="utf-8") as f:
            timeline = list(csv.DictReader(f))
        with (sdir / "decisions.csv").open("r", newline="", encoding="utf-8") as f:
            decisions = list(csv.DictReader(f))

        # Group compactly: policy -> tick -> list of compact VM tuples [vm, host, mig, act_cpu, work_mi, sla_met]
        dec_by_pol: dict[str, dict[str, list[list[Any]]]] = defaultdict(lambda: defaultdict(list))
        for d in decisions:
            sla_val = -1 if d["sla_met"] == "" else int(d["sla_met"])
            dec_by_pol[d["policy"]][d["tick"]].append(
                [
                    int(d["vm_id"]),
                    int(d["actual_host"]),
                    int(d["migrated"]),
                    round(float(d["actual_cpu"]), 4),
                    int(d["work_mi"]),
                    sla_val,
                ]
            )

        tl_by_pol: dict[str, dict[str, list[Any]]] = defaultdict(dict)
        for tl in timeline:
            tl_by_pol[tl["policy"]][tl["tick"]] = [
                round(float(tl["energy_kwh"]), 6),
                int(tl["active_hosts"]),
                int(tl["overloaded_hosts"]),
                int(tl["sla_misses"]),
                int(tl["logical_migrations"]),
            ]

        scenarios[scen] = {
            "simulation": sim_json,
            "metrics": metrics,
            "timeline_by_policy": dict(tl_by_pol),
            "decisions_by_policy": {k: dict(v) for k, v in dec_by_pol.items()},
        }

    return {
        "evaluation": fjson["evaluation"],
        "splits": fjson["splits"],
        "model": {k: v for k, v in fjson["model"].items() if k != "training_history"},
        "aggregate_series": agg_series,
        "forecast_inputs": dict(forecast_inputs),
        "scenarios": scenarios,
    }


def build_bundle(out_path: Path = Path("bundled_sim_data.json.gz")) -> Path:
    bundle: dict[str, Any] = {}
    for label, dirname in (("improved", "results_improved"), ("baseline", "results")):
        p = Path(dirname)
        if p.exists():
            bundle[label] = load_run_bundle(p)
    if not bundle:
        raise FileNotFoundError("No results/ or results_improved/ found to bundle.")

    raw_bytes = json.dumps(bundle, separators=(",", ":")).encode("utf-8")
    with gzip.open(out_path, "wb", compresslevel=6) as f:
        f.write(raw_bytes)
    print(f"Built {out_path} ({out_path.stat().st_size:,} bytes compressed)")
    return out_path


if __name__ == "__main__":
    build_bundle()
