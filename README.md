# ForeCastVM — AI-Based Workload Forecasting & Proactive VM Allocation (Stage 1)

**ForeCastVM** ingests historical 5-minute VM CPU traces (pinned PlanetLab 2011-03-03 or a schema-compatible CSV), trains a pure-NumPy LSTM with explicit Backpropagation Through Time (BPTT), evaluates next-interval CPU predictions against a persistence baseline without data leakage, simulates four VM scheduling policies in **CloudSim Plus 6.4.3** across natural (`1×`) and stress (`4×`) replay scenarios, and generates verified CSV, JSON, SQLite, and offline static HTML dashboard artifacts.

## Architecture

```text
Pinned PlanetLab 20110303 (commit 703cf19e...) or custom CSV
  -> fetch_trace.py     : download, deterministic 48-VM selection, normalize -> data/planetlab.csv
  -> forecast.py        : strict validation, causal forward-fill, chronological splits (65/17/18)
       -> results/lstm.npz       (NumPy checkpoint, no pickle)
       -> results/forecast.json  (split metadata, MAE/MSE/RMSE vs persistence)
       -> results/forecast.csv   (Bridge CSV v1: tick,vm_id,observed_cpu,forecast_cpu,actual_cpu)
  -> Simulator.java     : CloudSim Plus 6.4.3 (FIRST_FIT, MBFD, PREDICTIVE, PREDICTIVE_PERSISTENCE)
       -> results/natural/ & results/stress/ ({simulation.json,metrics,timeline,decisions}.csv)
  -> report.py          : SQLite (experiments.sqlite) + self-contained offline dashboard (dashboard.html)
  -> verify_run.py + test_forecast.py + test_dashboard.cjs
```

## Setup & Running (Windows / Cross-Platform)

### Prerequisites
- **Python 3.10+** (`numpy>=1.26,<3.0`)
- **Java 17+** (`java` on `PATH`)
- **Node.js** (optional; required only for `test_dashboard.cjs`)
- Maven is **not** required: `deps.py` / `run.py` automatically downloads and caches version-pinned `org.cloudsimplus:cloudsim-plus:6.4.3`, its transitive Maven Central JARs, and `org.eclipse.jdt:ecj:3.38.0` into `.cache/jars/`. An optional `simulator/pom.xml` is also provided.

### Windows Virtual Environment Setup
```powershell
# Use your installed Python 3.10+ interpreter (avoiding the Windows Store python.exe alias)
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Run End-to-End Pipeline & Verification
```powershell
.venv\Scripts\python.exe -m unittest -v
.venv\Scripts\python.exe run.py
.venv\Scripts\python.exe verify_run.py
node test_dashboard.cjs
```

Open `results/dashboard.html` directly in any browser (`file://`); it requires no Python/Java runtime, local server, or internet connection.

### CLI Options
- **Custom runner weights / stress / output directory**:
  ```powershell
  .venv\Scripts\python.exe run.py --weights 0.45 0.15 1.4 0.1 --stress 4 --out my-run
  .venv\Scripts\python.exe verify_run.py my-run
  ```
- **Single-VM checkpoint inference**:
  ```powershell
  .venv\Scripts\python.exe predict.py --model results/lstm.npz --values 0.10 0.12 0.14 0.11 0.15 0.18 0.20 0.19 0.21 0.22 0.20 0.24
  ```

## Contracts & Modeling Boundaries (Stage 1)

1. **Zero Future Leakage**: Chronological target-tick splits (earliest 65% train, through 82% validation, final 18% test) are applied across all VMs before fitting the train-only min/max scaler. Missing custom inputs are causally forward-filled within each VM only; missing target labels are never invented.
2. **Planner vs. Realized Separation**: At tick `t`, `Simulator.java` exposes only `PlannerVmInput(vmId, observedCpu, forecastCpu)` and prior host assignments to the scheduler. `actualCpu` is read only after placement is finalized to compute realized host contention, CloudSim Cloudlets, and metrics.
3. **Independent Snapshot Replay**: Each 300-second interval creates a fresh CloudSim simulation (`DatacenterSimple`, 8 hosts × 12 slots / 6,144 MB RAM / 1,200 BW / 12,000 MB storage). No task queues carry over between slots.
4. **Logical Migrations (Not Live)**: Adjacent-slot host changes are counted as logical placement changes with a modeled **15 s** delay and **0.002 kWh** energy overhead rather than live CloudSim VM migration events.
5. **Modeled Power & Contention**: Host CPU budgets (`[1800, 2100, 2400, 2700] × 2` MIPS) and power curves (`idle=[108,118,124,135]`, `max=[188,208,220,240]`, `sleep=12 W`) are modeled simulation parameters, not physical hardware measurements.
6. **Generalization Scope**: Same VM identities (`0..47`) appear across train, validation, and test splits on the single-day 2011-03-03 trace; Stage 1 does not claim unseen-VM or multi-day generalization.
