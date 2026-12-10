#!/usr/bin/env python3
"""Generate SQLite database (experiments.sqlite) and offline HTML dashboard (dashboard.html)."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TEMPLATE_PATH = Path("web/dashboard.html")
DATA_PLACEHOLDER = "/*__FORECASTVM_DATA__*/null"


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_sqlite(
    db_path: Path,
    forecast_json: dict[str, Any],
    forecast_rows: list[dict[str, str]],
    scenarios: dict[str, dict[str, Any]],
) -> None:
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE experiments (
                scenario TEXT PRIMARY KEY,
                schema_version TEXT NOT NULL,
                simulator_version TEXT NOT NULL,
                step_seconds REAL NOT NULL,
                stress_multiplier REAL NOT NULL,
                tick_count INTEGER NOT NULL,
                weights_json TEXT NOT NULL,
                units_json TEXT NOT NULL,
                forecast_input_sha256 TEXT NOT NULL,
                bridge_csv_sha256 TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE predictions (
                tick INTEGER NOT NULL,
                vm_id INTEGER NOT NULL,
                observed_cpu REAL NOT NULL,
                forecast_cpu REAL NOT NULL,
                actual_cpu REAL NOT NULL,
                unit TEXT NOT NULL,
                PRIMARY KEY (tick, vm_id)
            );

            CREATE TABLE metrics (
                scenario TEXT NOT NULL,
                policy TEXT NOT NULL,
                modeled_energy_kwh REAL NOT NULL,
                sla_miss_rate_pct REAL NOT NULL,
                logical_migrations INTEGER NOT NULL,
                overloaded_host_ticks INTEGER NOT NULL,
                active_cpu_utilization_pct REAL NOT NULL,
                active_host_share_pct REAL NOT NULL,
                mean_response_sec REAL NOT NULL,
                on_time_throughput_per_hr REAL NOT NULL,
                submitted_positive_jobs INTEGER NOT NULL,
                on_time_jobs INTEGER NOT NULL,
                total_decision_rows INTEGER NOT NULL,
                PRIMARY KEY (scenario, policy)
            );

            CREATE TABLE timeline (
                scenario TEXT NOT NULL,
                policy TEXT NOT NULL,
                tick INTEGER NOT NULL,
                energy_kwh REAL NOT NULL,
                active_hosts INTEGER NOT NULL,
                overloaded_hosts INTEGER NOT NULL,
                positive_work_jobs INTEGER NOT NULL,
                on_time_jobs INTEGER NOT NULL,
                sla_misses INTEGER NOT NULL,
                logical_migrations INTEGER NOT NULL,
                active_cpu_utilization_pct REAL NOT NULL,
                mean_response_sec REAL NOT NULL,
                PRIMARY KEY (scenario, policy, tick)
            );

            CREATE TABLE decisions (
                scenario TEXT NOT NULL,
                policy TEXT NOT NULL,
                tick INTEGER NOT NULL,
                vm_id INTEGER NOT NULL,
                planned_host INTEGER NOT NULL,
                actual_host INTEGER NOT NULL,
                previous_host INTEGER,
                score REAL NOT NULL,
                migrated INTEGER NOT NULL,
                observed_cpu REAL NOT NULL,
                forecast_cpu REAL NOT NULL,
                actual_cpu REAL NOT NULL,
                work_mi INTEGER NOT NULL,
                effective_vm_mips REAL NOT NULL,
                finish_time_s REAL,
                sla_met INTEGER,
                PRIMARY KEY (scenario, policy, tick, vm_id)
            );
            """
        )

        created_at = datetime.now(timezone.utc).isoformat()
        cur.executemany(
            "INSERT INTO predictions (tick, vm_id, observed_cpu, forecast_cpu, actual_cpu, unit) VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    int(r["tick"]),
                    int(r["vm_id"]),
                    float(r["observed_cpu"]),
                    float(r["forecast_cpu"]),
                    float(r["actual_cpu"]),
                    "cpu_fraction",
                )
                for r in forecast_rows
            ],
        )

        for scen_name, sdata in scenarios.items():
            sim = sdata["simulation"]
            cur.execute(
                """
                INSERT INTO experiments (
                    scenario, schema_version, simulator_version, step_seconds, stress_multiplier,
                    tick_count, weights_json, units_json, forecast_input_sha256, bridge_csv_sha256, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scen_name,
                    sim["schema_version"],
                    sim["simulator_version"],
                    float(sim["step_seconds"]),
                    float(sim["stress_multiplier"]),
                    int(sim["tick_count"]),
                    json.dumps(sim["weights"]),
                    json.dumps(sim["units"]),
                    forecast_json["input_sha256"],
                    forecast_json["bridge_csv_sha256"],
                    created_at,
                ),
            )

            cur.executemany(
                """
                INSERT INTO metrics (
                    scenario, policy, modeled_energy_kwh, sla_miss_rate_pct, logical_migrations,
                    overloaded_host_ticks, active_cpu_utilization_pct, active_host_share_pct,
                    mean_response_sec, on_time_throughput_per_hr, submitted_positive_jobs,
                    on_time_jobs, total_decision_rows
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        scen_name,
                        r["policy"],
                        float(r["modeled_energy_kwh"]),
                        float(r["sla_miss_rate_pct"]),
                        int(r["logical_migrations"]),
                        int(r["overloaded_host_ticks"]),
                        float(r["active_cpu_utilization_pct"]),
                        float(r["active_host_share_pct"]),
                        float(r["mean_response_sec"]),
                        float(r["on_time_throughput_per_hr"]),
                        int(r["submitted_positive_jobs"]),
                        int(r["on_time_jobs"]),
                        int(r["total_decision_rows"]),
                    )
                    for r in sdata["metrics"]
                ],
            )

            cur.executemany(
                """
                INSERT INTO timeline (
                    scenario, policy, tick, energy_kwh, active_hosts, overloaded_hosts,
                    positive_work_jobs, on_time_jobs, sla_misses, logical_migrations,
                    active_cpu_utilization_pct, mean_response_sec
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        scen_name,
                        r["policy"],
                        int(r["tick"]),
                        float(r["energy_kwh"]),
                        int(r["active_hosts"]),
                        int(r["overloaded_hosts"]),
                        int(r["positive_work_jobs"]),
                        int(r["on_time_jobs"]),
                        int(r["sla_misses"]),
                        int(r["logical_migrations"]),
                        float(r["active_cpu_utilization_pct"]),
                        float(r["mean_response_sec"]),
                    )
                    for r in sdata["timeline"]
                ],
            )

            cur.executemany(
                """
                INSERT INTO decisions (
                    scenario, policy, tick, vm_id, planned_host, actual_host, previous_host,
                    score, migrated, observed_cpu, forecast_cpu, actual_cpu, work_mi,
                    effective_vm_mips, finish_time_s, sla_met
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        scen_name,
                        r["policy"],
                        int(r["tick"]),
                        int(r["vm_id"]),
                        int(r["planned_host"]),
                        int(r["actual_host"]),
                        None if r["previous_host"] == "" else int(r["previous_host"]),
                        float(r["score"]),
                        int(r["migrated"]),
                        float(r["observed_cpu"]),
                        float(r["forecast_cpu"]),
                        float(r["actual_cpu"]),
                        int(r["work_mi"]),
                        float(r["effective_vm_mips"]),
                        None if r["finish_time_s"] == "" else float(r["finish_time_s"]),
                        None if r["sla_met"] == "" else int(r["sla_met"]),
                    )
                    for r in sdata["decisions"]
                ],
            )

        conn.commit()
    finally:
        conn.close()


def build_dashboard_payload(
    out_dir: Path,
    forecast_json: dict[str, Any],
    forecast_rows: list[dict[str, str]],
    scenarios: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    # Aggregate per-tick mean CPU across VMs for chart
    by_tick: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
    for r in forecast_rows:
        by_tick[int(r["tick"])].append(
            (float(r["actual_cpu"]), float(r["forecast_cpu"]), float(r["observed_cpu"]))
        )

    agg_series = []
    for tick in sorted(by_tick):
        items = by_tick[tick]
        n = len(items)
        agg_series.append(
            {
                "tick": tick,
                "actual_pct": round(100.0 * sum(x[0] for x in items) / n, 4),
                "lstm_pct": round(100.0 * sum(x[1] for x in items) / n, 4),
                "persistence_pct": round(100.0 * sum(x[2] for x in items) / n, 4),
            }
        )

    scenario_payloads: dict[str, Any] = {}
    for scen_name, sdata in scenarios.items():
        scen_dir = out_dir / scen_name
        metrics_typed = [
            {
                "policy": r["policy"],
                "modeled_energy_kwh": float(r["modeled_energy_kwh"]),
                "sla_miss_rate_pct": float(r["sla_miss_rate_pct"]),
                "logical_migrations": int(r["logical_migrations"]),
                "overloaded_host_ticks": int(r["overloaded_host_ticks"]),
                "active_cpu_utilization_pct": float(r["active_cpu_utilization_pct"]),
                "active_host_share_pct": float(r["active_host_share_pct"]),
                "mean_response_sec": float(r["mean_response_sec"]),
                "on_time_throughput_per_hr": float(r["on_time_throughput_per_hr"]),
                "submitted_positive_jobs": int(r["submitted_positive_jobs"]),
                "on_time_jobs": int(r["on_time_jobs"]),
                "total_decision_rows": int(r["total_decision_rows"]),
            }
            for r in sdata["metrics"]
        ]
        timeline_typed = [
            {
                "policy": r["policy"],
                "tick": int(r["tick"]),
                "energy_kwh": float(r["energy_kwh"]),
                "active_hosts": int(r["active_hosts"]),
                "overloaded_hosts": int(r["overloaded_hosts"]),
                "sla_misses": int(r["sla_misses"]),
                "logical_migrations": int(r["logical_migrations"]),
            }
            for r in sdata["timeline"]
        ]
        scenario_payloads[scen_name] = {
            "simulation": sdata["simulation"],
            "metrics": metrics_typed,
            "timeline": timeline_typed,
            "csv_exports": {
                "metrics_csv": (scen_dir / "metrics.csv").read_text(encoding="utf-8"),
                "decisions_csv": (scen_dir / "decisions.csv").read_text(encoding="utf-8"),
            },
        }

    return {
        "schema_version": "dashboard.v1",
        "forecast": {
            "input_csv": forecast_json["input_csv"],
            "input_sha256": forecast_json["input_sha256"],
            "dataset_manifest": {
                "dataset": forecast_json.get("dataset_manifest", {}).get("dataset", "Custom Trace"),
                "source_commit": forecast_json.get("dataset_manifest", {}).get("source_commit", ""),
                "cadence_seconds": forecast_json.get("dataset_manifest", {}).get("cadence_seconds", 300),
            },
            "vm_count": forecast_json["vm_count"],
            "total_ticks": forecast_json["total_ticks"],
            "splits": forecast_json["splits"],
            "model": {
                "type": forecast_json["model"]["type"],
                "lookback": forecast_json["model"]["lookback"],
                "hidden_size": forecast_json["model"]["hidden_size"],
                "epochs": forecast_json["model"]["epochs"],
                "best_epoch": forecast_json["model"]["best_epoch"],
                "seed": forecast_json["model"]["seed"],
            },
            "evaluation": forecast_json["evaluation"],
            "aggregate_series": agg_series,
            "forecast_csv": (out_dir / "forecast.csv").read_text(encoding="utf-8"),
        },
        "scenarios": scenario_payloads,
    }


def generate_reports(out_dir: Path = Path("results"), template_path: Path = TEMPLATE_PATH) -> dict[str, Path]:
    if not template_path.exists():
        raise FileNotFoundError(f"Dashboard template missing: {template_path}")

    forecast_json = json.loads((out_dir / "forecast.json").read_text(encoding="utf-8"))
    forecast_rows = read_csv_dicts(out_dir / "forecast.csv")

    scenarios: dict[str, dict[str, Any]] = {}
    for scen_name in ("natural", "stress"):
        sdir = out_dir / scen_name
        scenarios[scen_name] = {
            "simulation": json.loads((sdir / "simulation.json").read_text(encoding="utf-8")),
            "metrics": read_csv_dicts(sdir / "metrics.csv"),
            "timeline": read_csv_dicts(sdir / "timeline.csv"),
            "decisions": read_csv_dicts(sdir / "decisions.csv"),
        }

    db_path = out_dir / "experiments.sqlite"
    build_sqlite(db_path, forecast_json, forecast_rows, scenarios)

    payload = build_dashboard_payload(out_dir, forecast_json, forecast_rows, scenarios)
    payload_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")

    template_html = template_path.read_text(encoding="utf-8")
    if DATA_PLACEHOLDER not in template_html:
        raise ValueError(f"Template {template_path} missing placeholder {DATA_PLACEHOLDER!r}")
    rendered_html = template_html.replace(DATA_PLACEHOLDER, payload_json, 1)

    dashboard_path = out_dir / "dashboard.html"
    dashboard_path.write_text(rendered_html, encoding="utf-8")

    return {"sqlite": db_path, "dashboard": dashboard_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SQLite database and offline HTML dashboard.")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--template", type=Path, default=TEMPLATE_PATH)
    args = parser.parse_args()

    paths = generate_reports(out_dir=args.out, template_path=args.template)
    print(f"Generated {paths['sqlite']} and {paths['dashboard']}")


if __name__ == "__main__":
    main()
