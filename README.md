# Inventory Optimization with Reinforcement Learning (PPO)

This project implements a **Single-Echelon Inventory Optimization** system using Proximal Policy Optimization (PPO). It trains a Reinforcement Learning agent to make optimal ordering decisions based on generated demand scenarios and lead times, with the goal of minimizing total costs (Holding, Ordering, and Lost Sales).

## Features

- **Custom Gymnasium Environment**: Inventory management with lead times and pipeline inventory. Multi-scenario training: on each episode reset the agent sees a randomly drawn demand scenario, enabling generalization across demand patterns.
- **PPO Agent**: Uses `stable-baselines3` with configurable hyperparameters (learning rate, entropy, GAE, order-smoothing penalty, seed for reproducibility).
- **Scenario-based Training**: Trains on generated demand scenarios from a CSV (100,000 scenarios across 36 product/location combinations) instead of historical data alone.
- **Benchmark Policies**: Compares PPO against service-level Base-Stock tiers (90%, 95%, cost-optimal Newsvendor, 99.9%) and EWMA Order-up-to, plus two theoretical upper bounds that plan against realized demand and are therefore not deployable: Forecast Order-up-to and a perfect-foresight oracle.
- **CLI Interface**: Configure experiments via command-line arguments.
- **Streamlit UI**: Parameter configuration, training with progress/ETA, KPI deltas vs. a chosen baseline, cost-breakdown table, interactive Plotly dashboard, and run comparison.
- **Detailed Analytics**: Weekly cost/action breakdown, per-scenario evaluation, and forward projection averaged across scenarios.
- **Excel Export**: Saves results under `runs/<timestamp>_<product-slug>/` with Summary, Policy Comparison, Inventory Plan, Future Projection, and per-baseline sheets.
- **Hyperparameter Tuning**: Batch sweeps via `tune.py` (explicit combos or full grid).

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd PwC-x-TUM-RL-Agent
   ```

2. **Create a virtual environment** (recommended) and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Usage

### Streamlit UI (recommended)

Launch the web interface from the project root:

```bash
streamlit run ui/app.py
```

The UI loads the default scenario CSV (`demand_scenarios/generated_demand_scenarios.csv`). You can upload a different CSV via the sidebar.

Configure product, location, optional scenario subset, inventory parameters (lead time, initial inventory), training settings, cost model, max order quantity, and forecast horizon in the sidebar, then click **Start Training**. Advanced PPO settings (gamma, entropy, smoothing penalty, …) live in a sidebar expander.

After training, explore:

- **KPIs** with optional delta vs. a selected baseline policy
- **Policy comparison** table (best cell highlighted per column)
- **Cost breakdown** (holding / ordering / lost sales, plus controllable holding+lost-sales share)
- **Interactive dashboard** with togglable series and baseline overlays

Each run is saved under `runs/<timestamp>_<product-slug>/`.

Use the **Compare Runs** tab to overlay up to 5 saved runs: filter by product, location, and timesteps, review a KPI comparison table, and inspect overlaid charts.

### Command line (CSV mode)

```bash
python inventory_ppo.py \
  --csv-path "demand_scenarios/generated_demand_scenarios.csv" \
  --product "Ice Cream Strawberry Flavor" \
  --location "Logistics Hub Lissabon" \
  --lead-time 2 \
  --initial-inventory 0 \
  --timesteps 50000 \
  --seed 42
```

### Command line (legacy Excel mode)

Omit `--csv-path` (or pass an empty value) to use the Excel file:

```bash
python inventory_ppo.py \
  --file-path "Sample Data RL4IM UPDATED_with_scenarios_v3.xlsx" \
  --product "Ice Cream Strawberry Flavor" \
  --location "Logistics Hub Lissabon" \
  --timesteps 10000
```

### Hyperparameter tuning

```bash
python tune.py                   # PARAM_COMBOS (or PARAM_GRID if combos empty)
python tune.py --out my_run.xlsx
python tune.py --grid            # force full Cartesian grid
```

See [`markdown_notes/tune.md`](markdown_notes/tune.md) for details.

### CLI Arguments

| Argument              | Description                                                            | Default                                            |
| --------------------- | ---------------------------------------------------------------------- | -------------------------------------------------- |
| `--csv-path`          | Path to scenario CSV (CSV mode; empty → legacy Excel mode)             | *(empty — Excel mode unless set)*                  |
| `--file-path`         | Path to Excel data file (legacy mode)                                  | `Sample Data RL4IM UPDATED_with_scenarios_v3.xlsx` |
| `--product`           | Name of the product to optimize                                        | `Ice Cream Strawberry Flavor`                      |
| `--location`          | Warehouse location                                                     | `Logistics Hub Lissabon`                           |
| `--lead-time`         | Lead time in weeks (CSV mode)                                          | `2`                                                |
| `--initial-inventory` | Starting inventory level in units (CSV mode)                           | `0`                                                |
| `--timesteps`         | Number of training timesteps                                           | `10000`                                            |
| `--seed`              | Random seed (PPO + scenario draws; same seed + config ⇒ same run)      | `42`                                               |

Further training options (costs, `max_order_qty`, PPO hyperparameters, …) are available via `TrainingConfig` / the Streamlit UI.

## Data Structure

### Scenario CSV (primary)

`demand_scenarios/generated_demand_scenarios.csv` — **100,000** scenarios over **36** product/location combinations (5 products × logistics hubs/plants), weeks `18.2026`–`29.2027` (64 weeks).

| Col 1   | Col 2    | Col 3           | `18.2026` | `19.2026` | …   |
| ------- | -------- | --------------- | --------- | --------- | --- |
| Product | Location | Scenario_Number | 120       | 180       | …   |

- Header names of the first three columns are flexible (e.g. `Product` or `Product_Name`).
- Week columns use `KW.YYYY` (e.g. `18.2026`).
- Each row is one independent demand scenario. All scenarios for the same product/location are used together during training (UI can restrict to a subset).
- Lead time and initial inventory are **not** in the CSV — supply them via the UI or `--lead-time` / `--initial-inventory`.

### Legacy Excel (optional)

For backwards compatibility the original Excel format is still supported. It requires the sheets: **Demand**, **Current Inventory**, **Lead Time**, and **Forecast**. Used when `--csv-path` is empty.

## Outputs

After each run, artifacts are written to:

`runs/<YYYY-MM-DD_HHMMSS>_<product-slug>/`

| File           | Contents                                                                 |
| -------------- | ------------------------------------------------------------------------ |
| `config.json`  | Run parameters, timing, and summary KPIs                                 |
| `model.zip`    | Trained PPO model (Stable-Baselines3 format)                             |
| `results.png`  | Static multi-panel dashboard (matplotlib)                                |
| `results.xlsx` | Summary, Policy Comparison, Inventory Plan, Future Projection, baselines |
| `records.json` | Serialized weekly records for UI reload and run comparison               |

### Excel Sheet Details

**Summary**

| Metric                | Description                                 |
| --------------------- | ------------------------------------------- |
| Total Cost (€)        | Sum of all costs over the projection period |
| Service Level (%)     | `(1 − unmet demand / total demand) × 100`   |
| Total Ordered (units) | Cumulative units ordered                    |
| Avg Inventory (units) | Mean end-of-week inventory                  |
| Forecast Weeks        | Number of weeks in the projection           |

**Policy Comparison** — one row per policy (PPO + baselines) with the same KPI columns.

**Inventory Plan (PPO) & Future Projection columns**

`Week`, `Due Week`, `Forecast Demand`, `Arrived Qty`, `Order Qty`, `Unmet Demand` (plan only), `Inventory (End)`, `Holding Cost (€)`, `Ordering Cost (€)`, `Lost Sales Cost (€)`, `Total Cost (€)`

Additional sheets export the weekly trajectory of each baseline variant.

## Cost Model

The agent's economic reward is the negative of total costs:

- **Holding Cost**: 13 € per unit in stock
- **Ordering Cost**: 60 € per unit ordered
- **Lost Sales Cost**: 2,500 € per unmet unit (lost-sales model, no backlogging)

All cost parameters are configurable via the UI sidebar or `TrainingConfig`.

Training can additionally apply an **order-smoothing penalty** (default `50.0`, scaled by `max_order_qty`) to discourage sawtooth ordering. That term affects learning only — KPIs and Excel exports use real economic costs.

> **Unit convention:** all quantities are integers where **1 unit = 1,000 KG**
> (e.g. a demand of 70 means 70,000 KG).

## Validation Results

### Correction: results published before 2026-08-04 were too optimistic

Three defects inflated every number reported before that date. They are fixed; the affected
runs were moved to `archive/leaked-runs/` and must not be compared with anything below.

1. **Forecast leak.** The environment passed the realized demand to the agent as its
   forecast (`forecast_data = demand_data`), so it knew the current and next three weeks
   exactly before ordering. The forecast is now produced by `forecast_mode` (default
   `ewma`): a causal EWMA of demand observed so far, seeded with a prior computed from the
   training scenarios only. `perfect` and `noisy` still exist but are lookahead ablations —
   `FittingTest.py` warns on them and records `forecast_uses_lookahead: true` in
   `summary.json`.
2. **Leaked reference baseline.** *Forecast Order-up-to* also planned against realized
   demand, yet was listed as realizable, which presented 184,452 € as an achievable target
   (`fitting_tests/2026-08-04_103942/summary.json`). It is now flagged `theoretical`. The
   honest reference is *Base Stock (99.9 % SL)* at 206,309 €.
3. **In-sample KPIs.** `run_training_pipeline` trained and evaluated on the same 2,778
   scenarios. It now splits them — 20 % held out for the reported KPIs, 15 % of the
   remainder for checkpoint selection, the rest for gradient updates — and records
   `kpis_are_held_out` in `config.json`.

Measured cost of the forecast leak alone: **about 9 %** (see below).

### Value of the leaked forecast

Same configuration, 5 seeds × 5,000,000 timesteps, only `forecast_mode` differs
(`fitting_tests/2026-08-04_153558` vs. `fitting_tests/2026-08-04_171116`):

| | `ewma` (causal, deployable) | `perfect` (lookahead ablation) |
|---|---:|---:|
| Median held-out cost (n=555) | 210,367 € | 192,828 € |
| Median seen/unseen gap | +1.19 % | +0.39 % |
| vs. Base Stock 99.9 % SL (206,309 €) | +2.0 % | −6.5 % |

Comparing the two medians, perfect information is worth **+9.1 %**; the paired per-seed
differences span +1.7 % to +33.0 % (median +18.8 %). That is the magnitude by which the old
results were flattered.

Under a causal forecast the agent does **not** beat the base-stock reference — it is 2.0 %
more expensive. Both runs predate checkpoint selection and therefore score the model after
the last training step (see *Overtraining*).

### Generalization / overfitting check

The seen/unseen gap under `ewma` is **+1.19 %** (median over 5 seeds, 555 scenarios per
side). On its own that number decides nothing, which is why the previous verdict was wrong:
the criterion was a bare significance test, and with consistent seeds the standard error
shrinks until any systematic offset clears it — a 0.37 % gap was reported as `OVERFITTING`.

The criterion now requires three conditions simultaneously:

| Condition | Threshold |
|---|---|
| Consistent across seeds | mean gap > 2 × between-seed SE |
| Above the null model | gap > null-model gap + 1.0 pp |
| Economically material | gap > 2.0 % |

The null model is a fixed base-stock policy scored on the same two subsets. It has no
parameters to fit and so cannot overfit; whatever gap it shows is what the split produces by
itself — on this data roughly one percent, the same order as the agent's +1.19 %. The slope
of the gap across the learning curve is reported alongside it
(`gap_trend_pp_per_million`): overfitting grows with training, so a flat gap is the single
most informative indicator that the gap belongs to the two samples rather than to learning.

**What the scenario split cannot measure.** All 2,778 scenarios are i.i.d. draws from one
generator over the same 64 weeks (`18.2026`…`29.2027`), and a fresh scenario is drawn on
every episode reset. Held-out scenarios are statistically identical to training ones, so the
split can only detect memorization of individual noise realizations — it contains no
distribution shift and cannot find one. The **stress holdout** supplies that: the held-out
scenarios transformed to demand +30 %, demand −30 %, and volatility +50 % around the
scenario mean. The base-stock reference keeps its training-calibrated `S`, so agent and
reference meet each shift equally uncalibrated and the comparison isolates degradation.

**Structural argument, unchanged.** The observation is 7 numbers — inventory, `lead_time`
pipeline slots, `n_forecast_weeks` forecast values — and carries no scenario identifier. The
policy cannot condition on *which* scenario it is in; it can only learn a state →
order-quantity mapping, and the network is small (~9,500 parameters) for a low-dimensional,
smooth control problem.

### Overtraining and seed variance

Held-out cost stops improving well before the timestep budget ends. In the `ewma` run all
five seeds were more expensive at the last checkpoint than at their best one — median
+3.8 %, worst +23.2 %, with the best checkpoint between 0.5M and 3.25M of 5M timesteps
(`fitting_tests/2026-08-04_153558/learning_curve.csv`). Exporting the model from the final
step, as every archived run did, therefore ships a measurably worse policy. `BestCostCallback`
now selects the checkpoint by realized cost on the validation scenarios and stops early.

Total cost still spans 29 % across the five seeds of that run. Compare configurations as a
**median over ≥5 seeds** (`--seed`), never from a single run.

### Information available to each policy

Several benchmark policies read the *realized* demand series as their "forecast", so they are
not deployable — they are bounds, not competitors:

| Policy | Lookahead | Forecast source |
|---|---|---|
| Perfect-Foresight Oracle | full horizon | realized demand (`theoretical`) |
| Forecast Order-up-to | `lead_time + 1` (default 3) | realized demand (`theoretical`) |
| PPO Agent — `forecast_mode='ewma'` (default) | none | causal EWMA of demand observed so far |
| PPO Agent — `forecast_mode='perfect'` / `'noisy'` | `n_forecast_weeks` (default 4) | realized demand — ablation only |
| EWMA Order-up-to | none | causal EWMA of past demand |
| Base Stock (all SL variants) | none | fixed order-up-to level `S` |

Only the lookahead-free rows are comparable with one another. The agent's default forecast is
a flat EWMA level — the same value in every horizon slot — so it currently competes on a
deliberately weak forecaster. Evaluating against a forecast fitted to the demand process,
with a realistic error model, remains open work.

### Pending

The final measurement with all fixes active — checkpoint selection, the three-part
criterion, and the stress report — is running at the time of writing; its artifacts will
appear in `fitting_tests/`. The measured null-model gap, gap trend, and stress results will
be filled in from that run. The figures above come from runs made before checkpoint
selection existed and are not the final result.

## Project Layout

| Path | Role |
|------|------|
| `inventory_ppo.py` | Environment, PPO pipeline, baselines, export, CLI |
| `ui/` | Streamlit app, Plotly dashboard, TUM chart theme |
| `tune.py` | Hyperparameter search |
| `demand_scenarios/` | Generated demand scenario CSV |
| `runs/` | Per-run artifacts |
| `diagnostics/` | Validation / ablation scripts |
| `markdown_notes/` | Technical documentation |

## Further Documentation

- [`markdown_notes/ALGORITHM.md`](markdown_notes/ALGORITHM.md) — MDP formulation, environment dynamics, PPO, training pipeline, evaluation, benchmark policies, KPIs, design decisions, limitations
- [`markdown_notes/tune.md`](markdown_notes/tune.md) — hyperparameter search via `tune.py`

## License

[MIT](LICENSE)
