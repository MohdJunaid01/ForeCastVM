#!/usr/bin/env python3
"""ForeCastVM Desktop Simulator & Dashboard (Tkinter standalone app)."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

HOST_COUNT = 8
HOST_SLOTS = 12
LOGICAL_BUDGETS = [1800.0, 2100.0, 2400.0, 2700.0, 1800.0, 2100.0, 2400.0, 2700.0]
IDLE_WATTS = [108.0, 118.0, 124.0, 135.0, 108.0, 118.0, 124.0, 135.0]
MAX_WATTS = [188.0, 208.0, 220.0, 240.0, 188.0, 208.0, 220.0, 240.0]
SLEEP_WATTS = 12.0
MIGRATION_DELAY_SEC = 15.0
MIGRATION_ENERGY_KWH = 0.002
STEP_SECONDS = 300.0

POLICY_LABELS = {
    "PREDICTIVE_DA": "Predictive (LSTM + DA)",
    "PREDICTIVE": "Predictive (LSTM)",
    "PREDICTIVE_PERSISTENCE": "Predictive (Last Reading)",
    "MBFD": "MBFD-style",
    "FIRST_FIT": "First Fit",
}


def resolve_bundle_path() -> Path:
    base_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    candidate = base_dir / "bundled_sim_data.json.gz"
    if candidate.exists():
        return candidate
    local = Path("bundled_sim_data.json.gz")
    if local.exists():
        return local
    raise FileNotFoundError("Could not locate bundled_sim_data.json.gz")


def load_bundled_data() -> dict[str, Any]:
    path = resolve_bundle_path()
    with gzip.open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def run_fast_custom_sim(
    forecast_inputs: dict[str, list[dict[str, Any]]],
    stress: float,
    hysteresis: float,
    mode: str = "balanced",
) -> dict[str, Any]:
    """Run an instant interactive simulation inside the desktop app using the ForeCastVM cost model."""
    if mode == "balanced":
        w_e, w_m, w_s, w_u = (0.25, 0.15, 3.20, 0.05)
        overload_wall = 6.0
    else:
        w_e, w_m, w_s, w_u = (0.35, 0.35, 1.80, 0.0)
        overload_wall = 0.0
    ticks = sorted(int(t) for t in forecast_inputs)
    prior_host: dict[int, int] = {}

    dec_by_tick: dict[str, list[list[Any]]] = {}
    tl_by_tick: dict[str, list[Any]] = {}
    tot_energy = 0.0
    tot_mig = 0
    tot_over = 0
    tot_pos = 0
    tot_on_time = 0
    sum_resp = 0.0

    for tick in ticks:
        items = sorted(forecast_inputs[str(tick)], key=lambda r: (-r["fc"], r["vm"]))
        slots_used = [0] * HOST_COUNT
        planned_mips = [0.0] * HOST_COUNT

        # Precompute total forecasted load on each prior host so hysteresis never locks an overloaded host
        prior_total_mips = [0.0] * HOST_COUNT
        for item in items:
            prev = prior_host.get(item["vm"])
            if prev is not None:
                prior_total_mips[prev] += 1000.0 * min(1.0, item["fc"] * stress)

        chosen_map: dict[int, int] = {}
        mig_map: dict[int, int] = {}
        act_map: dict[int, float] = {item["vm"]: item["act"] for item in items}
        cand_map: dict[int, float] = {item["vm"]: 1000.0 * min(1.0, item["fc"] * stress) for item in items}

        for item in items:
            vm = item["vm"]
            cand_mips = cand_map[vm]
            prev = prior_host.get(vm)
            chosen = -1
            prev_host_healthy = (
                prev is not None
                and slots_used[prev] < HOST_SLOTS
                and (
                    (prior_total_mips[prev] / LOGICAL_BUDGETS[prev] <= hysteresis)
                    if mode == "balanced"
                    else ((planned_mips[prev] + cand_mips) / LOGICAL_BUDGETS[prev] <= hysteresis)
                )
            )
            if hysteresis > 0.0 and prev_host_healthy:
                chosen = prev
            else:
                best_score = float("inf")
                for h in range(HOST_COUNT):
                    if slots_used[h] >= HOST_SLOTS:
                        continue
                    wb = (
                        SLEEP_WATTS
                        if slots_used[h] == 0
                        else IDLE_WATTS[h]
                        + (MAX_WATTS[h] - IDLE_WATTS[h]) * min(1.0, planned_mips[h] / LOGICAL_BUDGETS[h])
                    )
                    pu = (planned_mips[h] + cand_mips) / LOGICAL_BUDGETS[h]
                    wa = IDLE_WATTS[h] + (MAX_WATTS[h] - IDLE_WATTS[h]) * min(1.0, pu)
                    balance_term = 1.5 * (pu * pu) if mode == "balanced" else 0.0
                    score = (
                        w_e * ((wa - wb) / 200.0)
                        + w_m * (1.0 if prev is not None and prev != h else 0.0)
                        + w_s * (max(0.0, pu - 0.80) ** 2)
                        + overload_wall * (max(0.0, pu - 1.00) ** 2)
                        + balance_term
                        - w_u * min(0.80, pu)
                    )
                    if score < best_score:
                        best_score = score
                        chosen = h
            slots_used[chosen] += 1
            planned_mips[chosen] += cand_mips
            chosen_map[vm] = chosen

        # Proactive rebalance pass in balanced mode: offload from hosts >85% onto least-loaded host
        if mode == "balanced":
            for _ in range(16):
                utils = [planned_mips[h] / LOGICAL_BUDGETS[h] for h in range(HOST_COUNT)]
                src_h = max(range(HOST_COUNT), key=lambda h: utils[h])
                if utils[src_h] <= 0.85:
                    break
                dst_h = min(
                    (h for h in range(HOST_COUNT) if slots_used[h] < HOST_SLOTS),
                    key=lambda h: utils[h],
                    default=-1,
                )
                if dst_h < 0 or dst_h == src_h:
                    break
                src_vms = [v for v, h in chosen_map.items() if h == src_h and cand_map[v] > 0]
                if not src_vms:
                    break
                # Move the VM that best equalizes src_h and dst_h without pushing dst_h above src_h
                best_vm = min(
                    src_vms,
                    key=lambda v: max(
                        (planned_mips[src_h] - cand_map[v]) / LOGICAL_BUDGETS[src_h],
                        (planned_mips[dst_h] + cand_map[v]) / LOGICAL_BUDGETS[dst_h],
                    ),
                )
                new_max = max(
                    (planned_mips[src_h] - cand_map[best_vm]) / LOGICAL_BUDGETS[src_h],
                    (planned_mips[dst_h] + cand_map[best_vm]) / LOGICAL_BUDGETS[dst_h],
                )
                if new_max >= utils[src_h] - 1e-4:
                    break
                chosen_map[best_vm] = dst_h
                slots_used[src_h] -= 1
                slots_used[dst_h] += 1
                planned_mips[src_h] -= cand_map[best_vm]
                planned_mips[dst_h] += cand_map[best_vm]

        assigned = []
        for vm in sorted(chosen_map):
            h = chosen_map[vm]
            prev = prior_host.get(vm)
            mig = 1 if (prev is not None and prev != h) else 0
            assigned.append((vm, h, mig, act_map[vm]))

        realized_load = [0.0] * HOST_COUNT
        host_vms = [0] * HOST_COUNT
        for vm, h, _, act in assigned:
            realized_load[h] += 1000.0 * min(1.0, act * stress)
            host_vms[h] += 1

        eff_mips = [
            max(
                10.0,
                min(
                    1000.0,
                    1000.0 * (1.0 if realized_load[h] <= 0 else min(1.0, LOGICAL_BUDGETS[h] / realized_load[h])),
                ),
            )
            for h in range(HOST_COUNT)
        ]

        tick_rows = []
        tick_mig = 0
        tick_misses = 0
        for vm, h, mig, act in sorted(assigned, key=lambda x: x[0]):
            prior_host[vm] = h
            tick_mig += mig
            demand = 1000.0 * min(1.0, act * stress)
            work_mi = round(demand * STEP_SECONDS)
            if work_mi > 0:
                tot_pos += 1
                finish = work_mi / eff_mips[h] + (MIGRATION_DELAY_SEC if mig else 0.0)
                sum_resp += finish
                on_time = 1 if finish <= STEP_SECONDS + 1e-9 else 0
                tot_on_time += on_time
                if on_time == 0:
                    tick_misses += 1
            else:
                on_time = -1
            tick_rows.append([vm, h, mig, round(act, 4), work_mi, on_time])

        watts = 0.0
        active_h = 0
        over_h = 0
        for h in range(HOST_COUNT):
            if host_vms[h] > 0:
                active_h += 1
                watts += IDLE_WATTS[h] + (MAX_WATTS[h] - IDLE_WATTS[h]) * min(
                    1.0, realized_load[h] / LOGICAL_BUDGETS[h]
                )
            else:
                watts += SLEEP_WATTS
            if realized_load[h] > LOGICAL_BUDGETS[h] + 1e-9:
                over_h += 1

        e_kwh = (watts * STEP_SECONDS) / 3_600_000.0 + tick_mig * MIGRATION_ENERGY_KWH
        tot_energy += e_kwh
        tot_mig += tick_mig
        tot_over += over_h
        dec_by_tick[str(tick)] = tick_rows
        tl_by_tick[str(tick)] = [round(e_kwh, 6), active_h, over_h, tick_misses, tick_mig]

    sla_pct = 100.0 * (tot_pos - tot_on_time) / tot_pos if tot_pos else 0.0
    mean_resp = sum_resp / tot_pos if tot_pos else 0.0
    return {
        "stress": stress,
        "hysteresis": hysteresis,
        "mode": mode,
        "decisions_by_tick": dec_by_tick,
        "timeline_by_tick": tl_by_tick,
        "summary": {
            "policy": f"CUSTOM_{mode.upper()} ({stress:.1f}x)",
            "modeled_energy_kwh": f"{tot_energy:.6f}",
            "sla_miss_rate_pct": f"{sla_pct:.6f}",
            "logical_migrations": str(tot_mig),
            "overloaded_host_ticks": str(tot_over),
            "mean_response_sec": f"{mean_resp:.6f}",
        },
    }


class ForeCastVMDesktopApp:
    def __init__(self, root: tk.Tk, bundle: dict[str, Any]) -> None:
        self.root = root
        self.bundle = bundle
        self.root.title("ForeCastVM | Interactive Datacenter & LSTM Simulation")
        self.root.geometry("1340x860")
        self.root.minsize(1100, 720)
        self.root.configure(bg="#f1f5f9")

        self.run_var = tk.StringVar(value="improved" if "improved" in bundle else "baseline")
        self.scen_var = tk.StringVar(value="natural")
        self.policy_var = tk.StringVar(value="PREDICTIVE_DA")
        self.speed_var = tk.StringVar(value="Normal (140ms)")

        self.running = False
        self.after_id: str | None = None
        self.tick_index = 0
        self.ticks: list[int] = []
        self.custom_sim: dict[str, Any] | None = None
        self.showing_custom = False

        self.cum_energy = 0.0
        self.cum_migrations = 0
        self.cum_misses = 0
        self.cum_jobs = 0

        self._build_ui()
        self._sync_selectors()
        self.reset_simulation()

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Treeview", rowheight=26, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

        # Top header + controls
        top = tk.Frame(self.root, bg="#0f172a", padx=16, pady=12)
        top.pack(fill=tk.X)

        title_row = tk.Frame(top, bg="#0f172a")
        title_row.pack(fill=tk.X)
        tk.Label(
            title_row,
            text="ForeCastVM — Interactive Proactive VM Allocation Simulator",
            font=("Segoe UI", 14, "bold"),
            fg="#f8fafc",
            bg="#0f172a",
        ).pack(side=tk.LEFT)
        self.subtitle_lbl = tk.Label(
            title_row,
            text="Offline Desktop App • NumPy LSTM + CloudSim Plus 6.4.3 Traces",
            font=("Segoe UI", 9),
            fg="#94a3b8",
            bg="#0f172a",
        )
        self.subtitle_lbl.pack(side=tk.RIGHT)

        ctrl = tk.Frame(top, bg="#0f172a", pady=8)
        ctrl.pack(fill=tk.X)

        def add_combo(label: str, var: tk.StringVar, values: list[str], width: int = 18) -> ttk.Combobox:
            tk.Label(ctrl, text=label, fg="#cbd5e1", bg="#0f172a", font=("Segoe UI", 9, "bold")).pack(
                side=tk.LEFT, padx=(0, 4)
            )
            cb = ttk.Combobox(ctrl, textvariable=var, values=values, state="readonly", width=width)
            cb.pack(side=tk.LEFT, padx=(0, 12))
            return cb

        self.run_cb = add_combo("Run:", self.run_var, list(self.bundle.keys()), 10)
        self.scen_cb = add_combo("Scenario:", self.scen_var, ["natural", "stress"], 9)
        self.pol_cb = add_combo("Policy:", self.policy_var, [], 22)
        self.speed_cb = add_combo(
            "Speed:", self.speed_var, ["Fast (60ms)", "Normal (140ms)", "Slow (320ms)"], 14
        )

        self.run_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_config_change())
        self.scen_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_config_change())
        self.pol_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_policy_change())

        self.btn_run = tk.Button(
            ctrl,
            text="▶ Run Simulation",
            command=self.toggle_run,
            bg="#059669",
            fg="#ffffff",
            activebackground="#047857",
            activeforeground="#ffffff",
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            padx=14,
            pady=5,
            cursor="hand2",
        )
        self.btn_run.pack(side=tk.LEFT, padx=(4, 6))

        tk.Button(
            ctrl,
            text="⏭ Step +1",
            command=self.step_once,
            bg="#0284c7",
            fg="#ffffff",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=5,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            ctrl,
            text="↺ Reset",
            command=self.reset_simulation,
            bg="#334155",
            fg="#ffffff",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=5,
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 10))

        tk.Button(
            ctrl,
            text="⚡ Custom Stress Sim",
            command=self.open_custom_dialog,
            bg="#d97706",
            fg="#ffffff",
            font=("Segoe UI", 9, "bold"),
            relief=tk.FLAT,
            padx=10,
            pady=5,
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        # KPI Cards Row
        kpi_frame = tk.Frame(self.root, bg="#f1f5f9", padx=14, pady=10)
        kpi_frame.pack(fill=tk.X)
        self.kpi_vars: dict[str, tk.StringVar] = {}
        kpi_specs = [
            ("forecast", "LSTM vs Persistence MAE", "--"),
            ("tick", "Simulation Tick", "0 / 0"),
            ("energy", "Modeled Energy (kWh)", "0.000 kWh"),
            ("sla", "SLA Misses", "0 (0.00%)"),
            ("migrations", "Logical Migrations", "0"),
            ("hosts", "Active / Overloaded Hosts", "0 / 0"),
        ]
        for key, title, default in kpi_specs:
            card = tk.Frame(kpi_frame, bg="#ffffff", highlightbackground="#cbd5e1", highlightthickness=1, padx=12, pady=8)
            card.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
            tk.Label(card, text=title, font=("Segoe UI", 8, "bold"), fg="#64748b", bg="#ffffff").pack(anchor="w")
            v = tk.StringVar(value=default)
            self.kpi_vars[key] = v
            tk.Label(card, textvariable=v, font=("Consolas", 13, "bold"), fg="#0f172a", bg="#ffffff").pack(anchor="w")

        # Main split area
        main = tk.Frame(self.root, bg="#f1f5f9")
        main.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 12))

        # Left: Datacenter visualizer
        left = tk.Frame(main, bg="#ffffff", highlightbackground="#cbd5e1", highlightthickness=1)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        left_hdr = tk.Frame(left, bg="#f8fafc", padx=12, pady=8)
        left_hdr.pack(fill=tk.X)
        self.dc_title_lbl = tk.Label(
            left_hdr,
            text="Datacenter Cluster (8 Hosts × 12 VM Slots = 96 Capacity)",
            font=("Segoe UI", 10, "bold"),
            fg="#0f172a",
            bg="#f8fafc",
        )
        self.dc_title_lbl.pack(side=tk.LEFT)
        tk.Label(
            left_hdr,
            text="Legend: ■ Green <80%  ■ Amber 80-100%  ■ Red >100%  ▢ Gold border = Migrated  ● Red dot = SLA Miss",
            font=("Segoe UI", 8),
            fg="#475569",
            bg="#f8fafc",
        ).pack(side=tk.RIGHT)

        self.dc_canvas = tk.Canvas(left, bg="#ffffff", highlightthickness=0)
        self.dc_canvas.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        self.dc_canvas.bind("<Configure>", lambda _e: self._draw_current_state())

        # Right: Charts + Comparison Table + Log
        right = tk.Frame(main, bg="#f1f5f9", width=480)
        right.pack(side=tk.RIGHT, fill=tk.BOTH)
        right.pack_propagate(False)

        chart_box = tk.Frame(right, bg="#ffffff", highlightbackground="#cbd5e1", highlightthickness=1, padx=8, pady=8)
        chart_box.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            chart_box,
            text="Live Tick Progress: Mean CPU (%) & Modeled Energy (kWh)",
            font=("Segoe UI", 9, "bold"),
            fg="#0f172a",
            bg="#ffffff",
        ).pack(anchor="w")
        self.chart_canvas = tk.Canvas(chart_box, bg="#ffffff", height=220, highlightthickness=0)
        self.chart_canvas.pack(fill=tk.X, pady=(4, 0))
        self.chart_canvas.bind("<Configure>", lambda _e: self._draw_charts())

        tbl_box = tk.Frame(right, bg="#ffffff", highlightbackground="#cbd5e1", highlightthickness=1, padx=8, pady=8)
        tbl_box.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        tk.Label(
            tbl_box,
            text="Policy Comparison (click a row to visualize)",
            font=("Segoe UI", 9, "bold"),
            fg="#0f172a",
            bg="#ffffff",
        ).pack(anchor="w", pady=(0, 4))

        cols = ("policy", "energy", "sla", "mig", "resp")
        self.tree = ttk.Treeview(tbl_box, columns=cols, show="headings", height=6)
        headings = [
            ("policy", "Policy", 145),
            ("energy", "kWh", 68),
            ("sla", "SLA %", 68),
            ("mig", "Mig", 56),
            ("resp", "Resp(s)", 68),
        ]
        for c, txt, w in headings:
            self.tree.heading(c, text=txt)
            self.tree.column(c, width=w, anchor=tk.W if c == "policy" else tk.E)
        self.tree.pack(fill=tk.BOTH, expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        log_box = tk.Frame(right, bg="#0f172a", padx=10, pady=8)
        log_box.pack(fill=tk.X)
        self.log_var = tk.StringVar(value="Click '▶ Run Simulation' to start the interactive replay.")
        tk.Label(
            log_box,
            textvariable=self.log_var,
            font=("Consolas", 8),
            fg="#e2e8f0",
            bg="#0f172a",
            justify=tk.LEFT,
            anchor="w",
        ).pack(fill=tk.X)

    def _active_run(self) -> dict[str, Any]:
        return self.bundle[self.run_var.get()]

    def _active_scenario_data(self) -> dict[str, Any]:
        return self._active_run()["scenarios"][self.scen_var.get()]

    def _sync_selectors(self) -> None:
        scen_data = self._active_scenario_data()
        policies = [m["policy"] for m in scen_data["metrics"]]
        self.pol_cb["values"] = policies
        if self.policy_var.get() not in policies:
            self.policy_var.set("PREDICTIVE_DA" if "PREDICTIVE_DA" in policies else policies[-1])
        self._refresh_table()

        ev = self._active_run()["evaluation"]
        self.kpi_vars["forecast"].set(
            f"{ev['lstm']['mae_pct_points']:.2f} vs {ev['persistence']['mae_pct_points']:.2f} pp"
        )

    def _refresh_table(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        scen_data = self._active_scenario_data()
        for m in scen_data["metrics"]:
            self.tree.insert(
                "",
                tk.END,
                iid=m["policy"],
                values=(
                    m["policy"],
                    f"{float(m['modeled_energy_kwh']):.3f}",
                    f"{float(m['sla_miss_rate_pct']):.2f}%",
                    m["logical_migrations"],
                    f"{float(m['mean_response_sec']):.1f}",
                ),
            )
        if self.custom_sim is not None:
            s = self.custom_sim["summary"]
            self.tree.insert(
                "",
                tk.END,
                iid="CUSTOM_SIM",
                values=(
                    s["policy"],
                    f"{float(s['modeled_energy_kwh']):.3f}",
                    f"{float(s['sla_miss_rate_pct']):.2f}%",
                    s["logical_migrations"],
                    f"{float(s['mean_response_sec']):.1f}",
                ),
            )

    def _on_config_change(self) -> None:
        self.showing_custom = False
        self._sync_selectors()
        self.reset_simulation()

    def _on_policy_change(self) -> None:
        self.showing_custom = False
        self.reset_simulation()

    def _on_tree_select(self, _evt: Any) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        iid = sel[0]
        if iid == "CUSTOM_SIM":
            if self.custom_sim is not None and not self.showing_custom:
                self.showing_custom = True
                self.reset_simulation()
            return
        if self.showing_custom or iid != self.policy_var.get():
            self.showing_custom = False
            self.policy_var.set(iid)
            self.reset_simulation()

    def _get_tick_data(self, tick: int) -> tuple[list[list[Any]], list[Any], float]:
        if self.showing_custom and self.custom_sim is not None:
            return (
                self.custom_sim["decisions_by_tick"][str(tick)],
                self.custom_sim["timeline_by_tick"][str(tick)],
                self.custom_sim["stress"],
            )
        scen_data = self._active_scenario_data()
        pol = self.policy_var.get()
        stress = float(scen_data["simulation"]["stress_multiplier"])
        return (
            scen_data["decisions_by_policy"][pol][str(tick)],
            scen_data["timeline_by_policy"][pol][str(tick)],
            stress,
        )

    def reset_simulation(self) -> None:
        self.pause()
        self.ticks = [d["tick"] for d in self._active_run()["aggregate_series"]]
        self.tick_index = 0
        self.cum_energy = 0.0
        self.cum_migrations = 0
        self.cum_misses = 0
        self.cum_jobs = 0
        self._update_active_header()
        self._update_kpis_empty()
        self._draw_current_state()
        self._draw_charts()
        pol_label = (
            self.custom_sim["summary"]["policy"]
            if (self.showing_custom and self.custom_sim)
            else f"{self.policy_var.get()} ({self.scen_var.get()})"
        )
        self.log_var.set(f"Ready [{pol_label}]. Click '▶ Run Simulation' or '⏭ Step +1'.")

    def _update_active_header(self) -> None:
        if self.showing_custom and self.custom_sim is not None:
            mode_txt = f"Active: {self.custom_sim['summary']['policy']} • 8 Hosts × 12 Slots"
        else:
            scen_data = self._active_scenario_data()
            stress = float(scen_data["simulation"]["stress_multiplier"])
            mode_txt = f"Active: {self.policy_var.get()} ({self.scen_var.get()} {stress:.1f}×) • 8 Hosts × 12 Slots"
        if self.tick_index > 0:
            mode_txt += f" • Tick {self.ticks[self.tick_index - 1]}"
        self.dc_title_lbl.configure(text=mode_txt)

    def _update_kpis_empty(self) -> None:
        self.kpi_vars["tick"].set(f"0 / {len(self.ticks)}")
        self.kpi_vars["energy"].set("0.000 kWh")
        self.kpi_vars["sla"].set("0 (0.00%)")
        self.kpi_vars["migrations"].set("0")
        self.kpi_vars["hosts"].set("0 / 0")

    def toggle_run(self) -> None:
        if self.running:
            self.pause()
        else:
            if self.tick_index >= len(self.ticks):
                self.reset_simulation()
            self.running = True
            self.btn_run.configure(text="⏸ Pause", bg="#dc2626")
            self._schedule_next_step()

    def pause(self) -> None:
        self.running = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        self.btn_run.configure(text="▶ Run Simulation", bg="#059669")

    def _speed_ms(self) -> int:
        s = self.speed_var.get()
        if "Fast" in s:
            return 60
        if "Slow" in s:
            return 320
        return 140

    def _schedule_next_step(self) -> None:
        if not self.running:
            return
        if self.tick_index >= len(self.ticks):
            self.pause()
            self.log_var.set(
                f"Simulation complete ({len(self.ticks)} ticks): "
                f"{self.cum_energy:.3f} kWh, {self.cum_misses} SLA misses, {self.cum_migrations} logical migrations."
            )
            return
        self.step_once()
        if self.running:
            self.after_id = self.root.after(self._speed_ms(), self._schedule_next_step)

    def step_once(self) -> None:
        if self.tick_index >= len(self.ticks):
            return
        tick = self.ticks[self.tick_index]
        rows, tl, _ = self._get_tick_data(tick)
        # tl = [energy_kwh, active_hosts, overloaded_hosts, sla_misses, logical_migrations]
        pos_jobs = sum(1 for r in rows if r[4] > 0)
        self.cum_energy += tl[0]
        self.cum_migrations += tl[4]
        self.cum_misses += tl[3]
        self.cum_jobs += pos_jobs

        self.tick_index += 1
        miss_pct = 100.0 * self.cum_misses / self.cum_jobs if self.cum_jobs else 0.0
        self.kpi_vars["tick"].set(f"{tick} ({self.tick_index}/{len(self.ticks)})")
        self.kpi_vars["energy"].set(f"{self.cum_energy:.3f} kWh")
        self.kpi_vars["sla"].set(f"{self.cum_misses} ({miss_pct:.2f}%)")
        self.kpi_vars["migrations"].set(str(self.cum_migrations))
        self.kpi_vars["hosts"].set(f"{tl[1]} / {tl[2]}")

        self.log_var.set(
            f"Tick {tick}: +{tl[0]:.4f} kWh | Active={tl[1]} | Overloaded={tl[2]} | "
            f"SLA misses={tl[3]}/{pos_jobs} | Migrations={tl[4]}"
        )
        self._update_active_header()
        self._draw_current_state()
        self._draw_charts()

    def _draw_current_state(self) -> None:
        c = self.dc_canvas
        c.delete("all")
        w = max(c.winfo_width(), 640)
        h = max(c.winfo_height(), 460)

        by_host: list[list[list[Any]]] = [[] for _ in range(HOST_COUNT)]
        stress = 1.0
        if self.tick_index > 0:
            cur_tick = self.ticks[self.tick_index - 1]
            rows, _, stress = self._get_tick_data(cur_tick)
            for r in rows:
                by_host[r[1]].append(r)

        cols, rows_n = 4, 2
        pad = 12
        card_w = (w - pad * (cols + 1)) / cols
        card_h = (h - pad * (rows_n + 1)) / rows_n

        for host_id in range(HOST_COUNT):
            col = host_id % cols
            row = host_id // cols
            x0 = pad + col * (card_w + pad)
            y0 = pad + row * (card_h + pad)
            x1 = x0 + card_w
            y1 = y0 + card_h

            vms = by_host[host_id]
            realized_mips = sum(1000.0 * min(1.0, v[3] * stress) for v in vms)
            util = realized_mips / LOGICAL_BUDGETS[host_id]
            watts = (
                SLEEP_WATTS
                if not vms
                else IDLE_WATTS[host_id] + (MAX_WATTS[host_id] - IDLE_WATTS[host_id]) * min(1.0, util)
            )

            border_col = "#cbd5e1"
            bg_col = "#f8fafc" if not vms else "#ffffff"
            bar_col = "#10b981"
            status_text = "SLEEP 12W" if not vms else f"{watts:.0f}W OK"
            status_bg = "#e2e8f0" if not vms else "#d1fae5"
            status_fg = "#475569" if not vms else "#065f46"
            if util > 1.0 + 1e-6:
                border_col = "#ef4444"
                bg_col = "#fff5f5"
                bar_col = "#ef4444"
                status_text = f"{watts:.0f}W OVERLOAD"
                status_bg = "#fee2e2"
                status_fg = "#991b1b"
            elif util > 0.80:
                border_col = "#f59e0b"
                bg_col = "#fffbeb"
                bar_col = "#f59e0b"
                status_text = f"{watts:.0f}W HIGH"
                status_bg = "#fef3c7"
                status_fg = "#92400e"

            c.create_rectangle(x0, y0, x1, y1, fill=bg_col, outline=border_col, width=2)
            c.create_text(
                x0 + 8,
                y0 + 13,
                text=f"Host {host_id}  ({int(realized_mips)}/{int(LOGICAL_BUDGETS[host_id])} MIPS)",
                anchor="w",
                font=("Segoe UI", 8, "bold"),
                fill="#0f172a",
            )
            c.create_rectangle(x1 - 92, y0 + 5, x1 - 6, y0 + 21, fill=status_bg, outline="")
            c.create_text(
                x1 - 49,
                y0 + 13,
                text=status_text,
                font=("Consolas", 7, "bold"),
                fill=status_fg,
            )

            # Utilization bar
            bx0, by0, bx1, by1 = x0 + 8, y0 + 26, x1 - 8, y0 + 39
            c.create_rectangle(bx0, by0, bx1, by1, fill="#e2e8f0", outline="")
            fill_w = max(0.0, min(1.0, util)) * (bx1 - bx0)
            if fill_w > 0:
                c.create_rectangle(bx0, by0, bx0 + fill_w, by1, fill=bar_col, outline="")
            c.create_text(
                (bx0 + bx1) / 2,
                (by0 + by1) / 2,
                text=f"{util * 100:.0f}% ({len(vms)}/12 VMs)",
                font=("Consolas", 7, "bold"),
                fill="#ffffff" if fill_w > (bx1 - bx0) * 0.55 else "#0f172a",
            )

            # 12 VM slots in 3 columns x 4 rows
            s_pad = 4
            slot_area_y0 = y0 + 45
            slot_area_h = max(y1 - slot_area_y0 - 6, 40)
            scols, srows = 3, 4
            sw = (card_w - 16 - s_pad * (scols - 1)) / scols
            sh = (slot_area_h - s_pad * (srows - 1)) / srows

            for s_idx in range(HOST_SLOTS):
                sc = s_idx % scols
                sr = s_idx // scols
                sx0 = x0 + 8 + sc * (sw + s_pad)
                sy0 = slot_area_y0 + sr * (sh + s_pad)
                sx1 = sx0 + sw
                sy1 = sy0 + sh
                if s_idx < len(vms):
                    vm_id, _, mig, act_cpu, work_mi, sla_met = vms[s_idx]
                    intensity = min(1.0, act_cpu * stress)
                    if sla_met == 0:
                        vm_fill = "#fee2e2"
                    elif intensity > 0.65:
                        vm_fill = "#dbeafe"
                    elif work_mi == 0:
                        vm_fill = "#f1f5f9"
                    else:
                        vm_fill = "#dcfce7"
                    vm_outline = "#f59e0b" if mig else "#94a3b8"
                    vm_bw = 2 if mig else 1
                    c.create_rectangle(sx0, sy0, sx1, sy1, fill=vm_fill, outline=vm_outline, width=vm_bw)
                    c.create_text(
                        (sx0 + sx1) / 2,
                        (sy0 + sy1) / 2,
                        text=f"V{vm_id} {act_cpu * 100:.0f}%",
                        font=("Consolas", 7, "bold"),
                        fill="#0f172a",
                    )
                    if sla_met == 0:
                        c.create_oval(sx1 - 6, sy0 + 2, sx1 - 2, sy0 + 6, fill="#ef4444", outline="")
                else:
                    c.create_rectangle(sx0, sy0, sx1, sy1, fill="#f8fafc", outline="#e2e8f0", width=1)

    def _draw_charts(self) -> None:
        c = self.chart_canvas
        c.delete("all")
        w = max(c.winfo_width(), 420)
        h = max(c.winfo_height(), 210)
        series = self._active_run()["aggregate_series"]
        n = len(series)
        if n == 0:
            return

        upto = max(1, self.tick_index)
        pad_l, pad_r = 40, 12
        half_h = (h - 16) / 2

        # Top chart: Actual vs LSTM CPU %
        self._draw_mini_plot(
            c,
            0,
            half_h,
            w,
            pad_l,
            pad_r,
            n,
            upto,
            [
                ("Actual", "#0f172a", [d["actual_pct"] for d in series[:upto]]),
                ("LSTM", "#0284c7", [d["lstm_pct"] for d in series[:upto]]),
            ],
            "CPU %",
        )

        # Bottom chart: Energy per tick kWh
        e_vals = [self._get_tick_data(t)[1][0] for t in self.ticks[:upto]]
        self._draw_mini_plot(
            c,
            half_h + 10,
            half_h,
            w,
            pad_l,
            pad_r,
            n,
            upto,
            [("kWh/tick", "#059669", e_vals)],
            "kWh",
        )

    def _draw_mini_plot(
        self,
        c: tk.Canvas,
        top_y: float,
        plot_total_h: float,
        w: float,
        pad_l: int,
        pad_r: int,
        total_n: int,
        upto: int,
        lines: list[tuple[str, str, list[float]]],
        unit_label: str,
    ) -> None:
        pad_t, pad_b = 14, 14
        pw = max(w - pad_l - pad_r, 50)
        ph = max(plot_total_h - pad_t - pad_b, 30)
        y0 = top_y + pad_t
        y1 = y0 + ph

        all_v = [v for _, _, vals in lines for v in vals]
        ymin = 0.0
        ymax = max(all_v) if all_v else 1.0
        if ymax <= ymin:
            ymax = 1.0
        ymax *= 1.1

        c.create_line(pad_l, y0, pad_l, y1, fill="#94a3b8")
        c.create_line(pad_l, y1, pad_l + pw, y1, fill="#94a3b8")
        c.create_text(pad_l - 4, y0, text=f"{ymax:.2f}" if ymax < 2 else f"{ymax:.0f}", anchor="ne", font=("Consolas", 7), fill="#64748b")
        c.create_text(pad_l - 4, y1, text="0", anchor="se", font=("Consolas", 7), fill="#64748b")
        c.create_text(pad_l + 4, y0 - 2, text=unit_label, anchor="sw", font=("Segoe UI", 7, "bold"), fill="#475569")

        if upto < 2:
            return
        for _, color, vals in lines:
            pts: list[float] = []
            for idx, v in enumerate(vals):
                px = pad_l + (idx / max(total_n - 1, 1)) * pw
                py = y1 - ((v - ymin) / (ymax - ymin)) * ph
                pts.extend([px, py])
            if len(pts) >= 4:
                c.create_line(*pts, fill=color, width=2)

    def open_custom_dialog(self) -> None:
        dlg = tk.Toplevel(self.root)
        dlg.title("Run Live Custom Stress Simulation")
        dlg.geometry("380x270")
        dlg.resizable(False, False)
        dlg.transient(self.root)
        dlg.grab_set()

        stress_v = tk.StringVar(value="3.0")
        hyst_v = tk.StringVar(value="0.75")
        mode_v = tk.StringVar(value="balanced")

        frm = tk.Frame(dlg, padx=16, pady=14)
        frm.pack(fill=tk.BOTH, expand=True)
        tk.Label(frm, text="Stress Multiplier (e.g. 1.0 – 6.0):", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        tk.Entry(frm, textvariable=stress_v).pack(fill=tk.X, pady=(2, 8))
        tk.Label(frm, text="Migration Hysteresis Threshold (0.0 – 0.95):", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        tk.Entry(frm, textvariable=hyst_v).pack(fill=tk.X, pady=(2, 8))
        tk.Label(frm, text="Placement Objective Mode:", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        tk.Radiobutton(
            frm, text="Balanced (wakes Host 7 to prevent overload)", variable=mode_v, value="balanced"
        ).pack(anchor="w")
        tk.Radiobutton(
            frm, text="Energy Saver (aggressive consolidation)", variable=mode_v, value="energy"
        ).pack(anchor="w", pady=(0, 10))

        def launch() -> None:
            try:
                s = float(stress_v.get())
                h = float(hyst_v.get())
                if s <= 0 or h < 0 or h > 1.0:
                    raise ValueError("Invalid range")
            except ValueError:
                messagebox.showerror("Invalid Input", "Enter stress > 0 and hysteresis in [0.0, 1.0].", parent=dlg)
                return
            self.custom_sim = run_fast_custom_sim(
                self._active_run()["forecast_inputs"], stress=s, hysteresis=h, mode=mode_v.get()
            )
            self.showing_custom = True
            self._refresh_table()
            self.reset_simulation()
            dlg.destroy()
            self.toggle_run()

        tk.Button(
            frm,
            text="⚡ Simulate Now",
            command=launch,
            bg="#d97706",
            fg="#ffffff",
            font=("Segoe UI", 10, "bold"),
            relief=tk.FLAT,
            pady=6,
        ).pack(fill=tk.X)


def main() -> None:
    parser = argparse.ArgumentParser(description="ForeCastVM Desktop Interactive Simulator")
    parser.add_argument("--smoke-test", action="store_true", help="Run automated headless GUI check and exit")
    args = parser.parse_args()

    bundle = load_bundled_data()
    root = tk.Tk()
    app = ForeCastVMDesktopApp(root, bundle)

    if args.smoke_test:
        root.update()
        app.step_once()
        app.step_once()
        custom = run_fast_custom_sim(app._active_run()["forecast_inputs"], stress=3.0, hysteresis=0.75, mode="balanced")
        app.custom_sim = custom
        app.showing_custom = True
        app._refresh_table()
        app.reset_simulation()
        for _ in range(len(app.ticks)):
            app.step_once()
        root.update()
        last_rows, last_tl, _ = app._get_tick_data(app.ticks[-1])
        active_hosts_used = len({r[1] for r in last_rows})
        print(
            f"DESKTOP APP SMOKE TEST PASSED: tick={app.ticks[-1]}, hosts_used={active_hosts_used}, "
            f"custom_sim={custom['summary']['policy']}, energy={custom['summary']['modeled_energy_kwh']}, "
            f"sla_miss={float(custom['summary']['sla_miss_rate_pct']):.2f}%"
        )
        root.destroy()
        return

    root.mainloop()


if __name__ == "__main__":
    main()
