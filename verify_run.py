#!/usr/bin/env python3
"""Reproducibility, invariant, and mathematical reconciliation checks for a ForeCastVM run."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

HOST_COUNT = 8
HOST_SLOTS = 12
HOST_RAM_MB = 6144
HOST_BW = 1200
HOST_STORAGE_MB = 12000
VM_RAM_MB = 512
VM_BW = 100
VM_STORAGE_MB = 1000
LOGICAL_BUDGETS = [1800.0, 2100.0, 2400.0, 2700.0, 1800.0, 2100.0, 2400.0, 2700.0]
IDLE_WATTS = [108.0, 118.0, 124.0, 135.0, 108.0, 118.0, 124.0, 135.0]
MAX_WATTS = [188.0, 208.0, 220.0, 240.0, 188.0, 208.0, 220.0, 240.0]
SLEEP_WATTS = 12.0
MIGRATION_ENERGY_KWH = 0.002
EXPECTED_POLICIES = ["FIRST_FIT", "MBFD", "PREDICTIVE", "PREDICTIVE_PERSISTENCE"]
OPTIONAL_POLICIES = {"PREDICTIVE_DA"}


def assert_finite(val: float, label: str) -> None:
    if not math.isfinite(val):
        raise AssertionError(f"Non-finite value for {label}: {val}")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required artifact: {path}")
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify_forecast_artifacts(out_dir: Path) -> dict:
    for fname in ("lstm.npz", "forecast.json", "forecast.csv", "experiments.sqlite", "dashboard.html"):
        if not (out_dir / fname).exists():
            raise FileNotFoundError(f"Missing expected output artifact: {out_dir / fname}")

    fjson = json.loads((out_dir / "forecast.json").read_text(encoding="utf-8"))
    splits = fjson["splits"]
    tr0, tr1 = splits["train_ticks"]
    va0, va1 = splits["val_ticks"]
    te0, te1 = splits["test_ticks"]
    if fjson.get("stage") == "stage2_frozen_unseen_date":
        if not (0 <= te0 <= te1):
            raise AssertionError(f"Invalid Stage 2 test split: {splits}")
    elif not (0 <= tr0 <= tr1 < va0 <= va1 < te0 <= te1):
        raise AssertionError(f"Invalid non-chronological splits: {splits}")

    frows = read_csv_rows(out_dir / "forecast.csv")
    if len(frows) != splits["test_samples"]:
        raise AssertionError(
            f"forecast.csv row count {len(frows)} != forecast.json test_samples {splits['test_samples']}"
        )

    prev_key = None
    for r in frows:
        t = int(r["tick"])
        v = int(r["vm_id"])
        if not (te0 <= t <= te1):
            raise AssertionError(f"forecast.csv tick {t} outside test range [{te0}, {te1}]")
        key = (t, v)
        if prev_key is not None and key <= prev_key:
            raise AssertionError(f"forecast.csv not strictly sorted by (tick, vm_id): {prev_key} -> {key}")
        prev_key = key
        for col in ("observed_cpu", "forecast_cpu", "actual_cpu"):
            val = float(r[col])
            assert_finite(val, f"forecast.csv:{col}")
            if not (0.0 <= val <= 1.0):
                raise AssertionError(f"forecast.csv {col} out of [0,1]: {val}")

    return fjson


def verify_scenario(out_dir: Path, scenario: str, frows: list[dict[str, str]]) -> dict:
    sdir = out_dir / scenario
    sim_json = json.loads((sdir / "simulation.json").read_text(encoding="utf-8"))
    metrics_rows = read_csv_rows(sdir / "metrics.csv")
    timeline_rows = read_csv_rows(sdir / "timeline.csv")
    decision_rows = read_csv_rows(sdir / "decisions.csv")

    step_sec = float(sim_json["step_seconds"])
    stress = float(sim_json["stress_multiplier"])
    tick_count = int(sim_json["tick_count"])
    actual_by_key = {(int(r["tick"]), int(r["vm_id"])): float(r["actual_cpu"]) for r in frows}

    policies_seen = [r["policy"] for r in metrics_rows]
    if policies_seen[:4] != EXPECTED_POLICIES or any(p not in OPTIONAL_POLICIES for p in policies_seen[4:]):
        raise AssertionError(f"{scenario}: unexpected policies {policies_seen}")

    min_tick = min(k[0] for k in actual_by_key)

    # Group decisions by policy & tick to reconcile against timeline & metrics
    by_pol_tick: dict[str, dict[int, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for d in decision_rows:
        pol = d["policy"]
        t = int(d["tick"])
        vm = int(d["vm_id"])
        planned_h = int(d["planned_host"])
        actual_h = int(d["actual_host"])
        if planned_h != actual_h:
            raise AssertionError(f"{scenario}/{pol} t={t} vm={vm}: planned_host={planned_h} != actual_host={actual_h}")
        if t == min_tick and int(d["migrated"]) != 0:
            raise AssertionError(f"{scenario}/{pol} t={t} vm={vm}: migration flagged at initial slot!")

        act_cpu = float(d["actual_cpu"])
        assert_finite(act_cpu, "actual_cpu")
        if abs(act_cpu - actual_by_key[(t, vm)]) > 1e-5:
            raise AssertionError(
                f"{scenario}/{pol} t={t} vm={vm}: actual_cpu={act_cpu} mismatches bridge={actual_by_key[(t, vm)]}"
            )
        if int(d["work_mi"]) == 0 and d["finish_time_s"] != "":
            raise AssertionError(f"{scenario}/{pol} t={t} vm={vm}: zero-work VM has non-blank finish_time_s")
        by_pol_tick[pol][t].append(d)

    timeline_map = {(r["policy"], int(r["tick"])): r for r in timeline_rows}
    metrics_map = {r["policy"]: r for r in metrics_rows}

    for pol in policies_seen:
        tot_energy = 0.0
        tot_mig = 0
        tot_overloaded = 0
        tot_active_slots = 0
        sum_active_util = 0.0
        tot_pos = 0
        tot_ontime = 0
        sum_resp = 0.0
        tot_dec = 0

        for t in sorted(by_pol_tick[pol]):
            rows = by_pol_tick[pol][t]
            tot_dec += len(rows)

            host_counts = [0] * HOST_COUNT
            host_loads = [0.0] * HOST_COUNT
            tick_mig = 0
            tick_pos = 0
            tick_ontime = 0
            tick_resp = 0.0

            for r in rows:
                h = int(r["actual_host"])
                host_counts[h] += 1
                demand_mips = 1000.0 * min(1.0, float(r["actual_cpu"]) * stress)
                host_loads[h] += demand_mips
                tick_mig += int(r["migrated"])
                if int(r["work_mi"]) > 0:
                    tick_pos += 1
                    ft = float(r["finish_time_s"])
                    assert_finite(ft, "finish_time_s")
                    tick_resp += ft
                    tick_ontime += int(r["sla_met"])

            # Verify fixed capacity hard constraints
            for h in range(HOST_COUNT):
                if host_counts[h] > HOST_SLOTS:
                    raise AssertionError(f"{scenario}/{pol} t={t} host={h}: slots {host_counts[h]} > {HOST_SLOTS}")
                if host_counts[h] * VM_RAM_MB > HOST_RAM_MB:
                    raise AssertionError(f"{scenario}/{pol} t={t} host={h}: RAM exceeded")
                if host_counts[h] * VM_BW > HOST_BW:
                    raise AssertionError(f"{scenario}/{pol} t={t} host={h}: BW exceeded")
                if host_counts[h] * VM_STORAGE_MB > HOST_STORAGE_MB:
                    raise AssertionError(f"{scenario}/{pol} t={t} host={h}: Storage exceeded")

            watts = 0.0
            tick_active = 0
            tick_over = 0
            tick_util_sum = 0.0
            for h in range(HOST_COUNT):
                if host_counts[h] > 0:
                    tick_active += 1
                    capped = min(1.0, host_loads[h] / LOGICAL_BUDGETS[h])
                    tick_util_sum += capped
                    watts += IDLE_WATTS[h] + (MAX_WATTS[h] - IDLE_WATTS[h]) * capped
                else:
                    watts += SLEEP_WATTS
                if host_loads[h] > LOGICAL_BUDGETS[h] + 1e-9:
                    tick_over += 1

            tick_energy = (watts * step_sec) / 3_600_000.0 + tick_mig * MIGRATION_ENERGY_KWH

            tl = timeline_map[(pol, t)]
            if abs(float(tl["energy_kwh"]) - tick_energy) > 1e-4:
                raise AssertionError(f"{scenario}/{pol} t={t}: timeline energy mismatch")
            if int(tl["logical_migrations"]) != tick_mig:
                raise AssertionError(f"{scenario}/{pol} t={t}: timeline migration mismatch")
            if int(tl["sla_misses"]) != (tick_pos - tick_ontime):
                raise AssertionError(f"{scenario}/{pol} t={t}: timeline SLA miss mismatch")

            tot_energy += tick_energy
            tot_mig += tick_mig
            tot_overloaded += tick_over
            tot_active_slots += tick_active
            sum_active_util += tick_util_sum
            tot_pos += tick_pos
            tot_ontime += tick_ontime
            sum_resp += tick_resp

        m = metrics_map[pol]
        exp_miss_pct = 100.0 * (tot_pos - tot_ontime) / tot_pos if tot_pos else 0.0
        exp_active_util = 100.0 * sum_active_util / tot_active_slots if tot_active_slots else 0.0
        exp_host_share = 100.0 * tot_active_slots / (HOST_COUNT * tick_count)
        exp_resp = sum_resp / tot_pos if tot_pos else 0.0
        exp_thru = tot_ontime / (tick_count * step_sec / 3600.0)

        if abs(float(m["modeled_energy_kwh"]) - tot_energy) > 1e-3:
            raise AssertionError(f"{scenario}/{pol}: metrics energy {m['modeled_energy_kwh']} != {tot_energy}")
        if abs(float(m["sla_miss_rate_pct"]) - exp_miss_pct) > 1e-3:
            raise AssertionError(f"{scenario}/{pol}: metrics SLA miss {m['sla_miss_rate_pct']} != {exp_miss_pct}")
        if int(m["logical_migrations"]) != tot_mig:
            raise AssertionError(f"{scenario}/{pol}: metrics migrations mismatch")
        if int(m["overloaded_host_ticks"]) != tot_overloaded:
            raise AssertionError(f"{scenario}/{pol}: metrics overloaded host-ticks mismatch")
        if abs(float(m["active_cpu_utilization_pct"]) - exp_active_util) > 1e-3:
            raise AssertionError(f"{scenario}/{pol}: active CPU util mismatch")
        if abs(float(m["active_host_share_pct"]) - exp_host_share) > 1e-3:
            raise AssertionError(f"{scenario}/{pol}: active host share mismatch")
        if abs(float(m["mean_response_sec"]) - exp_resp) > 1e-3:
            raise AssertionError(f"{scenario}/{pol}: mean response mismatch")
        if abs(float(m["on_time_throughput_per_hr"]) - exp_thru) > 1e-3:
            raise AssertionError(f"{scenario}/{pol}: throughput mismatch")
        if int(m["total_decision_rows"]) != tot_dec:
            raise AssertionError(f"{scenario}/{pol}: decision row count mismatch")

    return {"metrics": metrics_rows, "decisions_count": len(decision_rows)}


def verify_sqlite_and_dashboard(out_dir: Path, fjson: dict, scen_info: dict) -> None:
    conn = sqlite3.connect(str(out_dir / "experiments.sqlite"))
    try:
        cur = conn.cursor()
        pred_count = cur.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        if pred_count != fjson["splits"]["test_samples"]:
            raise AssertionError(f"SQLite predictions count {pred_count} != {fjson['splits']['test_samples']}")

        dec_count = cur.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
        expected_dec = sum(v["decisions_count"] for v in scen_info.values())
        if dec_count != expected_dec:
            raise AssertionError(f"SQLite decisions count {dec_count} != {expected_dec}")

        for scen_name, info in scen_info.items():
            for m in info["metrics"]:
                row = cur.execute(
                    "SELECT modeled_energy_kwh, sla_miss_rate_pct, logical_migrations FROM metrics WHERE scenario=? AND policy=?",
                    (scen_name, m["policy"]),
                ).fetchone()
                if row is None:
                    raise AssertionError(f"SQLite missing metrics row for {scen_name}/{m['policy']}")
                if abs(row[0] - float(m["modeled_energy_kwh"])) > 1e-6:
                    raise AssertionError(f"SQLite energy mismatch for {scen_name}/{m['policy']}")
                if abs(row[1] - float(m["sla_miss_rate_pct"])) > 1e-6:
                    raise AssertionError(f"SQLite SLA miss mismatch for {scen_name}/{m['policy']}")
                if int(row[2]) != int(m["logical_migrations"]):
                    raise AssertionError(f"SQLite migrations mismatch for {scen_name}/{m['policy']}")
    finally:
        conn.close()

    html = (out_dir / "dashboard.html").read_text(encoding="utf-8")
    if "http://" in html or "https://" in html:
        raise AssertionError("dashboard.html must be strictly offline with zero external URLs.")
    if "/*__FORECASTVM_DATA__*/null" in html:
        raise AssertionError("dashboard.html still has unreplaced data placeholder.")


def verify_run(out_dir: Path) -> None:
    fjson = verify_forecast_artifacts(out_dir)
    frows = read_csv_rows(out_dir / "forecast.csv")
    scen_info = {
        "natural": verify_scenario(out_dir, "natural", frows),
        "stress": verify_scenario(out_dir, "stress", frows),
    }
    verify_sqlite_and_dashboard(out_dir, fjson, scen_info)
    total_decisions = sum(v["decisions_count"] for v in scen_info.values())
    print(
        f"VERIFIED {out_dir}: {len(frows)} forecasts, "
        f"{total_decisions} cross-scenario/policy decision rows, SQLite & dashboard reconciled."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ForeCastVM run artifacts and invariants.")
    parser.add_argument("out_dir", nargs="?", type=Path, default=Path("results"))
    args = parser.parse_args()
    verify_run(args.out_dir)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"VERIFICATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
