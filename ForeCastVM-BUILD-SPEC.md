# ForeCastVM | AI agent build specification

**Full project title:** AI-Based Workload Forecasting & Proactive VM Allocation  
**Target:** Reproduce the verified Stage 1 capstone prototype on a clean machine, or audit and improve the existing implementation without changing the benchmark silently.  
**One-sentence brief:** Take historical VM CPU traces, forecast the next five-minute CPU demand with an LSTM, place VMs proactively in a simulated datacenter, compare four scheduling policies, and show their measured trade-offs in an offline dashboard.

## 1. Instructions to the implementing agent

1. **Build runnable software**, not just a project skeleton, landing page, pseudocode, or mock dashboard. The required demo goes from trace ingestion through LSTM inference and real CloudSim Plus VM/Cloudlet execution to the results page.
2. If the existing project is available, inspect its code and run its tests before changing it. Preserve source reports and experiment outputs. If starting over, use this specification as the implementation contract. Keep the project isolated; no unrelated repo changes.
3. Implement in the milestones below. At each milestone run the applicable checks. End with a command transcript, output paths, test results, and a list of limitations or blockers. Do not claim Windows or browser testing if you did not do it there.
4. Preserve the scientific comparison. Policies must see the same realized workload, hardware and costs. Report whichever policy wins. Do not optimize parameters using the final test set or hardcode the reference results into the UI.
5. Use free, local software. No paid APIs, live-cloud deployment, system-wide setup, publishing, or sync required. Request approval before overwriting existing files or changing system settings.

## 2. Scope and success criteria

| ID | Required Stage 1 behavior |
|---|---|
| FR1–2 | Import a pinned public workload trace and an optional user CSV. Validate, record provenance, and preprocess without looking ahead. |
| FR3–5 | Train a real LSTM, save/reload the selected checkpoint, predict future VM CPU, and report MAE/MSE/RMSE against persistence (last reading). |
| FR6–8 | Make forecast-aware placement decisions with configurable weights, then execute and verify those decisions in CloudSim Plus. |
| FR9–10 | Measure energy, SLA misses, placement changes, utilization, response time and throughput. Compare First Fit, MBFD-style, predictive LSTM, and the identical predictive scheduler fed with last readings. |
| FR11 | Generate a self-contained HTML dashboard plus CSV, JSON and SQLite outputs. Include an experiment report, run instructions, and tests. |

**In scope:** CPU forecasting; fixed RAM/bandwidth/storage placement constraints; single simulated datacenter; natural and stressed trace comparisons.  
**Out of scope:** Production migration or Kubernetes, forecasting other resources, cloud credentials, enterprise platform features, and claims of savings on physical hardware. Continuous simulation, live migration, and multi-day generalization are Stage 2 work. Do not silently upgrade the MVP to include them.

## 3. Architecture and stack

```text
Pinned PlanetLab files (or a schema-compatible workload CSV)
  -> fetch_trace.py: download, normalize, record provenance
  -> forecast.py: validate, causal preprocessing, chronological splits
       -> LSTM training and validation checkpoint -> results/lstm.npz
       -> held-out LSTM + persistence evaluation -> results/forecast.json
       -> Python/Java handoff -> results/forecast.csv
  -> Simulator.java + CloudSim Plus: four policies x two scenarios
       -> per-VM decisions; interval timeline; policy metrics
  -> report.py: structured artifacts -> SQLite; offline HTML dashboard
  -> verify_run.py + unit/UI tests -> reproducibility and acceptance checks
```

| Layer | Reference stack | Notes |
|---|---|---|
| Pipeline and tooling | Python 3.10+, NumPy 1.26–2.x, standard library | CPU-only. No GPU, TensorFlow service, or model API. |
| Forecasting | NumPy LSTM with explicit backpropagation through time | Implement genuine recurrence and train from the trace. ML framework replacement is a separate implementation choice; report any differences rather than claiming exact reproduction. |
| Simulator | Java 17+, CloudSim Plus **6.4.3** | Use the 6.x package APIs. Real `DatacenterSimple`, hosts, VMs, allocation policy, broker and Cloudlets. |
| Build | Python runner with version-pinned Java dependencies and ECJ 3.38.0; optional Maven POM | Keep dependency downloads separate from run results. A clean documented build path must work. |
| UI | Static HTML, CSS, JavaScript and SVG charts | Dashboard opens offline without Python, Java, a server, or CDN assets. Node is optional for UI testing. |
| Persistence | CSV + JSON + NPZ + Python `sqlite3` | Explicit artifact versions, keys and units. No database server or credentials. |

### Expected project layout

```text
ForeCastVM/
├── README.md                       # setup, architecture, contracts, limitations
├── EXPERIMENT-REPORT.md            # only results from executed experiments
├── requirements.txt
├── fetch_trace.py                  # pinned input normalization
├── forecast.py                     # ingestion, LSTM, fitting, scoring, exports
├── predict.py                      # predict one VM from a saved model
├── run.py                          # orchestrate data -> ML -> Java -> dashboard
├── report.py                       # SQLite and static dashboard generation
├── test_forecast.py
├── test_dashboard.cjs
├── verify_run.py
├── data/
│   ├── planetlab.csv
│   └── planetlab.manifest.json
├── simulator/
│   ├── pom.xml
│   └── src/main/java/forecastvm/Simulator.java
├── web/dashboard.html              # source template; inject data at build time
└── results/                        # generated
    ├── forecast.csv
    ├── forecast.json
    ├── lstm.npz
    ├── experiments.sqlite
    ├── dashboard.html
    ├── natural/{simulation.json,metrics.csv,timeline.csv,decisions.csv}
    └── stress/{simulation.json,metrics.csv,timeline.csv,decisions.csv}
```

## 4. Dataset and preprocessing

- Use [PlanetLab, March 3, 2011](https://github.com/Cloudslab/cloudsim/tree/703cf19e37c3e588e2991e58fed5b583f51b4b43/modules/cloudsim-examples/src/main/resources/workload/planetlab/20110303), pinned to commit `703cf19e37c3e588e2991e58fed5b583f51b4b43`. The reference selects 48 files in deterministic order: sort eligible paths, then pick index `floor(i × total_files / 48)` for `i=0…47`. Each file has 288 five-minute CPU observations. Assign VM IDs 0–47 by this selection order. Divide trace percentages by 100, yielding 13,824 observations.
- Normalized input header: `tick,vm_id,cpu_fraction`. Example row: `15,4,0.17`. Ticks are contiguous nonnegative integer offsets in five-minute units; VM IDs are stable nonnegative integers; CPU is a fraction in [0,1]. A tick/VM pair is unique. Validate headers, duplicate pairs, numeric values and bounds. Record the raw file names and hashes, source revision, cadence and normalized CSV SHA-256. Download into a project-scoped cache only.
- Causally forward-fill missing inputs within each VM only. Never backward-fill from the future or replace missing ground truth with an invented label. Skip windows lacking enough valid history or next-step truth. For benchmark replay require equal, known realized workloads for all policies; missing telemetry cannot silently become zero demand. Fail clearly if cadence, coverage, or resource inventory is unsupported. Record exclusions if a custom dataset is used.
- Split **by target time across all VMs**, before any training or scaling: earliest 65% train, through 82% for validation, final 18% test. On the reference trace, ticks 0–186 are training time, 187–235 validation, and 236–287 test. Fit the min/max scaler only on training data. A validation/test observation may use genuinely earlier readings as input, but may not train the model or select its checkpoint. Shuffle only the training mini-batches.

## 5. LSTM, forecast evaluation and Python–Java handoff

- Each sample contains 12 consecutive CPU fractions from one VM: `[t−12, …, t−1]` predicts CPU at `t` (one five-minute interval ahead). Use a shared model, not one new model per VM. Use the previous observed CPU at `t−1` as the persistence baseline. Use a single forecast per VM per tick.
- Reference settings: seed **2026**, hidden width **16**, **14** epochs in the packaged runner, batch size **128**, Adam learning rate **0.003**, clip gradients to [−1,1], and persist the lowest-validation-MSE checkpoint. LSTM gates: sigmoid input/forget/output gates, tanh candidate, cell update `c=f*c_prev+i*g`, hidden state `h=o*tanh(c)`, and a linear scalar output. Unscale and clip CPU predictions to [0,1]. Keep train/validation/test transformations identical.
- Save parameters, scaling offset and scale, lookback, and seed in `lstm.npz`; record settings, input hash, split boundaries, chosen model and metric definitions in the run manifest. Load NPZ without pickle. `predict.py` should support checkpoint inference on 12 or more chronological readings, taking the most recent 12.
- Compare both forecasts against the same test labels. MAE is mean absolute error, MSE is mean squared error, RMSE is sqrt(MSE). Store results in CPU fraction units and display MAE/RMSE as percentage points (multiply by 100), not relative percent. Forecast evaluation and scheduler evaluation are separate. A lower prediction error does not automatically mean better placements.

**Bridge CSV v1, exact header** (sorted by ascending tick and VM ID):
```csv
tick,vm_id,observed_cpu,forecast_cpu,actual_cpu
236,4,0.170000,0.182000,0.200000
```
This row is illustrative, not measured. At tick `t`, the placement policy can see only `observed_cpu` (last observation), `forecast_cpu`, static host attributes, and its own prior placements. Only the simulator's realized workload and metrics may read `actual_cpu`. Ideally use a narrower planner object that has no actual value; at minimum, test that changing actuals does not change planned placement when estimates and prior placement are held fixed.

## 6. Scheduling and simulation contract

### Shared resources and policy comparison

- Simulate eight hosts. Each has 12 slots, 6,144 MB RAM, bandwidth 1,200, and 12,000 MB storage. Each reference VM reserves one vCPU slot, 512 MB RAM, bandwidth 100 and 1,000 MB storage. Keep units consistent with the CloudSim declarations. For this homogeneous VM inventory, the 12-slot fit implies fit for all three fixed capacities; if types become heterogeneous, check every resource explicitly.
- Logical CPU budgets by host ID: `[1800,2100,2400,2700]` MIPS, repeated twice. Idle watts: `[108,118,124,135]`; maximum watts: `[188,208,220,240]`, both repeated twice. Sleeping power: **12 W**. Distinguish these modeled CPU budgets from the CloudSim PE inventory; shape virtual MIPS to reflect contention rather than claiming direct hardware calibration.
- For scenario multiplier `m`, per-VM demand is `1000 × min(1, cpu_fraction × m)` MIPS. Use **1×** for the natural trace and **4×** for the stress replay. Apply the same multiplier and physical caps to all policies. Keep order stable, tie-break by VM/host ID, and reset state between policies/scenarios. Report failed/infeasible placement explicitly.

| Policy ID | Behavior |
|---|---|
| `FIRST_FIT` | Process ascending VM ID and use the first host with a valid slot. No forecast. |
| `MBFD` | Sort by descending observed CPU, pick minimum modeled incremental power with overload penalty `4 × max(0, projected_utilization−1)` using the energy normalization below. Label this **MBFD-style**, not an exact published algorithm. |
| `PREDICTIVE` | Sort by descending forecast; score feasible hosts with the objective below; lowest score wins. |
| `PREDICTIVE_PERSISTENCE` | Use the exact same ordering/scoring logic as predictive, but substitute last readings for the LSTM inputs. This is the experiment that isolates the contribution of forecasting. |

### Predictive score (lower is better)

```text
projected_utilization = (already_planned_mips + candidate_mips) / logical_host_budget
energy_term      = (watts_after − watts_before) / 200
migration_term   = 1 if the VM had a prior host and this host differs, else 0
sla_risk_term    = max(0, projected_utilization − 0.80)^2
utilization_term = min(0.80, projected_utilization)
score = 0.45 * energy_term + 0.15 * migration_term
      + 1.40 * sla_risk_term − 0.10 * utilization_term
```

Plan sequentially, updating projected host load and remaining slots after each placement. CPU is a soft constraint for this prototype so realized overload can be studied; RAM/bandwidth/storage/slots are hard constraints. `watts = idle + (peak−idle) × min(1, utilization)` for a host receiving VMs, otherwise 12 W. Expose the four nonnegative weights as runner options, persist them in all output, and retune only on separate development workloads if requested.

### CloudSim execution

1. For each 300-second trace interval, make decisions using allowed inputs, then compute realized host loads from actual CPU. Create a new CloudSim simulation for that interval. A logical host's contention factor is `min(1, logical_budget/realized_load)` (1 at no load); map it to effective VM MIPS with a 10 MIPS floor, using a 1,000 MIPS nominal cap.
2. Use a custom CloudSim Plus host selector to route each `VmSimple` to the decided host. Emit one `CloudletSimple` for each positive-work VM, with work in MI = rounded `actual_demand_mips × 300`, bound to that VM. Use full CPU utilization. Ignore zero-work jobs for SLA/throughput denominators.
3. Record actual broker placement and Cloudlet finish times. Fail the run if actual placement differs from the plan. Count a logical migration only if a VM changes host from the immediately previous slot; no first-slot penalty. Apply 15 seconds of modeled task delay and 0.002 kWh to each such change.
4. Run each policy on the same tick list. This is **independent snapshot replay**: no queued tasks carry across slots and no running VM actually migrates inside CloudSim. Jobs can finish after the slot for response measurement, but then miss the SLA. Keep this modeling boundary visible in demo and report.

## 7. Metrics and exported artifacts

| Metric | Definition / unit |
|---|---|
| Energy, modeled kWh | Sum across intervals of `(sum host watts × 300)/3,600,000`, plus 0.002 kWh per logical migration. |
| SLA miss rate | `100 × (submitted positive-work tasks − on-time completions) / submitted`. On time means a successful finish within 300 seconds from the slot origin. |
| Logical migrations | Number of adjacent-slot host assignment changes; label these as not live migrations. |
| Overloaded host-ticks | Count host/slot pairs where realized load exceeds logical MIPS capacity. Not the SLA rate. |
| Active CPU utilization / active-host share | Mean capped load/capacity over active host slots; active host slots divided by all host slots. |
| Mean response / on-time throughput | Average elapsed seconds to successful completion relative to slot start (including modelled delays); on-time jobs per replay hour. |

- `forecast.json`: dataset/model/split metadata and model vs persistence forecast metrics.
- `simulation.json`: simulator version, step in seconds, scenario multiplier and all weights. Save configuration per scenario, not one silently overwritten global config.
- `metrics.csv`: one aggregate row per policy per scenario. `timeline.csv`: one row per policy/tick. `decisions.csv`: one row per policy/tick/VM with planned/recorded host, previous host, score, migration flag, forecast and actual CPU, finish time and SLA flag. If storing both planned and actual host fields, verify equality. Mark missing finish as blank/null, not zero.
- SQLite tables: `experiments` keyed by scenario; `predictions` keyed by tick+VM; `metrics` keyed by scenario+policy; `decisions` keyed by scenario+policy+tick+VM. Include output units and record IDs. A new run uses a new output folder or explicitly replaces generated results only.
- Offline dashboard: forecast MAE cards; actual vs LSTM vs persistence aggregate CPU line chart; natural/stress switch; comparison table for all four policies; energy timeline; working forecast, metrics and decision CSV downloads. Bundle all assets, and render from verified exports instead of placeholder data. Label modeled energy, SLA and migrations precisely. Basic keyboard access, readable labels and mobile overflow handling are required.

## 8. Implementation milestones and verification

| Milestone | What the agent must demonstrate before moving on |
|---|---|
| 1. Data and contracts | Public data resolves at the pinned revision, selected files and hash are recorded, normalized shape is valid, bad fixtures fail clearly. |
| 2. Forecast | Forward pass and gradient checks pass; checkpoint round-trip reproduces inference; train-only scaler verified; predictions and persistence both scored on identical held-out labels. |
| 3. Simulator | Start with a tiny trace that tests fit, tie-breaking, overload and a host change. Verify broker placement IDs and completion times. Run all four policies on both full scenarios. |
| 4. Reporting | Reconcile timeline, decision and aggregate outputs; UI data agrees with CSV/SQLite; switch scenarios and test download targets. |
| 5. Handoff | Package source, dependencies manifest, runnable commands, test report, and generated outputs. Identify anything not verified. |

**Required checks:** chronological splits and no leakage; causal missing handling; finite outputs; checkpoint save/load; actual CPU cannot leak into decisions; all policies receive identical realized demand; no capacity over-allocation of fixed resources; two policies sharing forecasting logic differ only in source; no migration at t=0; no mismatch between planned and broker placement; energy, deadline and migration aggregation reconcile with raw logs; downloads resolve locally; reproducible results under the same hash/seed/config (allow documented numeric tolerances, not changed denominators).

**Run from the repo root:**
```bash
python -m pip install -r requirements.txt
python -m unittest -v
python run.py
python verify_run.py
node test_dashboard.cjs
```
On Windows, use a project-local virtual environment and run its Python interpreter; Java 17+ must be on PATH. Open `results/dashboard.html` in a browser after the run. The packaged dashboard can be demoed without running the pipeline first. Optional experiment override: `python run.py --weights 0.45 0.15 1.4 0.1 --stress 4 --out my-run`, then `python verify_run.py my-run`. The complete local rerun can require one-time dependency downloads; the prebuilt dashboard does not.

## 9. Reference results and honest interpretation

These are **observations from the existing verified run**, not targets to hardcode. Configuration and platform changes can change them. Confirm against regenerated artifacts and explain material deviations.

- Reference forecast test: **2,496** forecasts on the last **52** intervals. LSTM MAE **4.44 percentage points** vs persistence **5.42**; RMSE **8.05** vs **10.65** percentage points. Same VM identities can appear across the train, validation and test splits; no proof of generalization to unseen VMs.
- Per scenario, **2,161** positive-work jobs; total cross-scenario/policy decision rows **19,968**. A row represents one VM at a tick, so zero-work decision rows are included.
- Natural: First Fit had the lowest modeled energy (**3.33 kWh**) and miss rate (**0.05%**). Predictive LSTM had **3.98 kWh** and **3.61%** missed deadlines. The same scheduler using the last reading had **6.15 kWh** and **2.87%** misses.
- Stress: First Fit **3.92 kWh / 27.76%** misses; MBFD-style **10.11 kWh / 17.40%**; predictive LSTM **7.48 kWh / 17.49%**; identical predictive scheduler using last readings **8.66 kWh / 18.23%**.
- The matched stress comparison best answers what the model added: LSTM vs last reading, **8.66 → 7.48 modeled kWh**, **18.23% → 17.49% misses**, **1,322 → 394 logical placement changes**. This is evidence under one replay configuration, not proof the new scheduler wins everywhere.

**Suggested Stage 2 only after a reproducible Stage 1:** evaluate on prespecified unseen trace dates with frozen model/thresholds; check overlap of workload identities before a new-VM generalization claim; add a continuous simulation with real CloudSim migration events or document why not; validate the power curve before generalizing any energy claim. Keep this separate from the Stage 1 scorecard.

## 10. Paste this prompt into a coding agent

> Read this entire file and treat it as the ForeCastVM Stage 1 build specification. Inspect any existing project before editing and preserve the original reports and baseline outputs. Build the complete trace → LSTM → CloudSim Plus → dashboard pipeline in the documented folder structure. Match the data contracts and implement the four policies on identical workload inputs. Run the unit tests, simulator checks, end-to-end verification and dashboard smoke test. Generate the dashboard, data exports, and experiment report from your actual run. If any toolchain step is blocked, complete the independent pieces and tell me the exact blocker and command to resume. Do not present reference numbers as newly measured results, and do not claim live-cloud savings or actual migrations.

**Reference material:** this specification consolidates the ForeCastVM Stage 1 academic design reports, the verified implementation, and its Experiment Report. The project can be reconstructed from this file and the pinned PlanetLab input without needing access to the original academic reports.
