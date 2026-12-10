# Stage 2 Unseen-Date Generalization Report (PlanetLab 20110306)

- **Frozen Checkpoint**: `results_improved\lstm.npz` (no retraining, scaler frozen at `offset=0.0`, `scale=0.98`)
- **Unseen Dataset**: `PlanetLab 20110306` (`48` VMs, ticks `12–287`, `13248` forecasts)
- **LSTM**: MAE **3.68 pp**, RMSE **7.78 pp**
- **Persistence (`t−1`)**: MAE **4.67 pp**, RMSE **10.40 pp**

## Natural (1.0×)
| Policy | Energy (kWh) | SLA Miss (%) | Logical Migrations | Mean Response (s) |
|---|---|---|---|---|
| `FIRST_FIT` | 17.640 | 0.11% | 0 | 41.68 |
| `MBFD` | 35.171 | 1.78% | 8199 | 54.56 |
| `PREDICTIVE` | 19.381 | 0.95% | 0 | 45.24 |
| `PREDICTIVE_PERSISTENCE` | 19.784 | 0.30% | 58 | 42.13 |
| `PREDICTIVE_DA` | 22.140 | 0.00% | 0 | 41.47 |

## Stress (4.0×)
| Policy | Energy (kWh) | SLA Miss (%) | Logical Migrations | Mean Response (s) |
|---|---|---|---|---|
| `FIRST_FIT` | 20.790 | 26.00% | 0 | 198.83 |
| `MBFD` | 51.798 | 17.72% | 9193 | 137.56 |
| `PREDICTIVE` | 36.062 | 16.50% | 16 | 120.07 |
| `PREDICTIVE_PERSISTENCE` | 36.569 | 16.00% | 133 | 116.63 |
| `PREDICTIVE_DA` | 33.552 | 17.06% | 36 | 121.36 |
