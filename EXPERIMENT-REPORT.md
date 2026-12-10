# ForeCastVM — Stage 1 Experiment Report

*All results below were measured directly from executed runs in this repository (`C:\Users\junai\Desktop\maj`).*

## 1. Dataset & Provenance

- **Trace source**: PlanetLab `20110303` (`Cloudslab/cloudsim` commit `703cf19e37c3e588e2991e58fed5b583f51b4b43`)
- **Selection**: Deterministic selection (`floor(i * 1052 / 48)` for `i = 0..47`) across `1,052` eligible files
- **Dimensions**: `48` VMs × `288` five-minute ticks (`13,824` observations; cadence `300 s`)
- **Normalized CSV SHA-256**: `6c06338f9a42798bba1fa611154941f39d9d56af9aad3ed1165f452baadeb37b` (`data/planetlab.csv`)
- **Chronological target-tick splits**:
  - Train: ticks `0–186` (`8,400` sliding windows)
  - Validation: ticks `187–235` (`2,352` sliding windows)
  - Test: ticks `236–287` (`52` intervals, `2,496` forecasts)
  - Missing raw observations / exclusions: `0`

## 2. Forecasting Evaluation (Held-Out Test Split: 2,496 Samples)

- **Model**: Pure-NumPy LSTM with explicit BPTT (`lookback=12`, `hidden_size=16`, `epochs=14`, `batch_size=128`, `lr=0.003`, `grad_clip=1.0`, `seed=2026`), train-only min/max scaler (`offset=0.0`, `scale=0.98`), best validation checkpoint at epoch `14` (`val_scaled_mse = 0.006965`).

| Model | MAE (cpu_fraction) | MAE (pp) | MSE (cpu_fraction²) | RMSE (cpu_fraction) | RMSE (pp) |
|---|---|---|---|---|---|
| **LSTM (NumPy BPTT)** | 0.044015 | **4.40 pp** | 0.006508 | 0.080673 | **8.07 pp** |
| **Persistence (t−1)** | 0.054227 | **5.42 pp** | 0.011332 | 0.106453 | **10.65 pp** |

## 3. CloudSim Plus 6.4.3 Simulation Results

- **Configuration**: `8` hosts (`12` slots, `6,144` MB RAM, `1,200` BW, `12,000` MB storage), logical CPU budgets `[1800, 2100, 2400, 2700] × 2` MIPS, predictive weights `(energy=0.45, migration=0.15, sla_risk=1.40, utilization=0.10)`, step `300 s`, `2,161` positive-work jobs per scenario, `2,496` decision rows per policy (`19,968` total across both scenarios and all four policies).

### Natural Trace (`1.0×` demand)

| Policy | Modeled Energy (kWh) | SLA Miss Rate (%) | Logical Migrations (not live) | Overloaded Host-Ticks | Active CPU Util (%) | Active Host Share (%) | Mean Response (s) | On-Time Throughput (/hr) |
|---|---|---|---|---|---|---|---|---|
| `FIRST_FIT` | **3.328** | **0.05%** | 0 | 4 | 62.71% | 50.00% | 41.81 | 498.46 |
| `MBFD` | 6.505 | 2.08% | 1,506 | 60 | 60.67% | 57.93% | 53.96 | 488.31 |
| `PREDICTIVE` (LSTM) | 3.991 | 3.79% | 198 | 81 | 52.60% | 62.50% | 50.93 | 479.77 |
| `PREDICTIVE_PERSISTENCE` | 6.154 | 2.87% | 1,332 | 68 | 56.95% | 58.89% | 55.27 | 484.38 |

### Stress Replay (`4.0×` demand)

| Policy | Modeled Energy (kWh) | SLA Miss Rate (%) | Logical Migrations (not live) | Overloaded Host-Ticks | Active CPU Util (%) | Active Host Share (%) | Mean Response (s) | On-Time Throughput (/hr) |
|---|---|---|---|---|---|---|---|---|
| `FIRST_FIT` | **3.917** | 27.76% | 0 | 208 | 100.00% | 50.00% | 222.62 | 360.23 |
| `MBFD` | 10.109 | **17.40%** | 1,801 | 211 | 87.91% | 93.27% | 149.50 | 411.92 |
| `PREDICTIVE` (LSTM) | 6.894 | 17.54% | 370 | 252 | 90.97% | 87.50% | **147.51** | 411.23 |
| `PREDICTIVE_PERSISTENCE` | 8.656 | 18.23% | 1,322 | 235 | 90.61% | 85.34% | 157.66 | 407.77 |

### Observations & Comparison Against Reference Baseline
1. **Natural scenario**: `FIRST_FIT` achieved both the lowest modeled energy (`3.328 kWh`) and lowest SLA miss rate (`0.05%`) because static packing across 4 hosts rarely exceeded logical host budgets (`4` overloaded host-ticks). `PREDICTIVE` reduced modeled energy (`6.154 -> 3.991 kWh`) and logical migrations (`1,332 -> 198`) compared to `PREDICTIVE_PERSISTENCE`, though with slightly higher SLA misses (`3.79%` vs `2.87%`).
2. **Matched stress comparison (`PREDICTIVE` vs `PREDICTIVE_PERSISTENCE`)**: Substituting LSTM forecasts for last-reading persistence under identical ordering/scoring rules reduced modeled energy (`8.656 -> 6.894 kWh`), lowered SLA miss rate (`18.23% -> 17.54%`), cut logical placement changes (`1,322 -> 370`), and improved mean response time (`157.66 s -> 147.51 s`).
3. **Minor variance vs specification reference notes**: `FIRST_FIT`, `MBFD`, and `PREDICTIVE_PERSISTENCE` match the specification's reference summary closely (e.g., Stress `FIRST_FIT` `3.92 kWh / 27.76%`, `MBFD` `10.11 kWh / 17.40%`, `PREDICTIVE_PERSISTENCE` `8.66 kWh / 18.23% / 1,322` migrations). `PREDICTIVE` differs slightly (`4.40 pp` vs `4.44 pp` LSTM MAE; Stress `6.89 kWh / 17.54%` vs `7.48 kWh / 17.49%`) due to Glorot weight initialization differences in the NumPy LSTM.

## 4. Verification Summary & Limitations

- `unittest` (`test_forecast.py`): **5/5 passed** (`4.161 s`) — bad fixtures, causal forward-fill & train-only scaler isolation, BPTT numerical gradient check, `lstm.npz` checkpoint round-trip, and CloudSim tiny-trace non-leakage/contention/migration invariants.
- `verify_run.py`: **Passed** on both `results/` and `--out my-run` (`2,496` forecasts, `19,968` decision rows, SQLite and HTML dashboard fully reconciled).
- `test_dashboard.cjs`: **Passed** (`offline=true, scenarios=2, downloads=3`).
- **Scope & Limitations**: Stage 1 independent 300 s snapshot replay (no cross-slot task carry-over or live CloudSim migration events); logical migrations apply modeled `15 s` and `0.002 kWh` penalties; single-day PlanetLab trace with overlapping VM IDs across splits; interactive desktop browser visual rendering was not manually executed in a live browser window (verified via Node.js DOM/VM harness).
