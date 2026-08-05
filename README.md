<p align="center">
  <img src="ui/assets/readme_banner.png" alt="PwC × TUM — Inventory Optimization with Reinforcement Learning (PPO)" width="100%">
</p>

<p align="center">
  <img src="ui/assets/tum_logo_blue.png" alt="TUM" height="40">
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <b>PwC × Technical University of Munich</b>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  Project Study
</p>

<p align="center">
  <a href="#installation"><img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"></a>
  <a href="#usage"><img src="https://img.shields.io/badge/RL-PPO-0065BD?style=flat-square" alt="PPO"></a>
  <a href="#usage"><img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit"></a>
  <a href="#validation-results"><img src="https://img.shields.io/badge/Fit-HEALTHY-1E7B34?style=flat-square" alt="Healthy fit"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-005293?style=flat-square" alt="MIT"></a>
</p>

---

This project implements a **Single-Echelon Inventory Optimization** system using Proximal Policy Optimization (PPO). It trains a Reinforcement Learning agent to make optimal ordering decisions based on generated demand scenarios and lead times, with the goal of minimizing total costs (Holding, Ordering, and Lost Sales).

| | |
|:--|:--|
| **Goal** | Minimize holding + ordering + lost-sales cost |
| **Algo** | PPO (`stable-baselines3`) in a custom Gymnasium env |
| **Data** | 100k demand scenarios · 36 product/location combos |
| **Eval** | Held-out KPIs · checkpoint selection · baseline bake-off |
| **UI** | `streamlit run ui/app.py` |

## Features

- **Custom Gymnasium Environment**: Inventory management with lead times and pipeline inventory. Multi-scenario training: on each episode reset the agent sees a randomly drawn demand scenario, enabling generalization across demand patterns.
- **Causal forecast observation**: `forecast_mode` controls how the observable forecast is derived — `ewma` (default, a causal EWMA of demand observed so far), `given` (use the caller's forecast series, for the legacy Excel path and forward projection), plus `perfect` and `noisy`, which build the forecast from realized demand and therefore exist only as lookahead ablations.
- **PPO Agent**: Uses `stable-baselines3` with configurable hyperparameters (learning rate, entropy, GAE, order-smoothing penalty, seed for reproducibility).
- **Scenario-based Training**: Trains on generated demand scenarios from a CSV (100,000 scenarios across 36 product/location combinations) instead of historical data alone.
- **Held-out evaluation**: Scenarios are split three ways — train (gradient updates), validation (checkpoint selection), test (all reported KPIs). `split_seed` is independent of `seed`, so the held-out set stays identical across training seeds.
- **Checkpoint selection & early stopping**: `BestCostCallback` scores real economic cost on validation scenarios at a rollout-aligned interval, keeps the cheapest weights, and stops once the run stalls. The exported model is that checkpoint, not the last-step policy.
- **Benchmark Policies**: Compares PPO against service-level Base-Stock tiers (90%, 95%, cost-optimal Newsvendor, 99.9%) and EWMA Order-up-to, plus two theoretical upper bounds that plan against realized demand and are therefore not deployable: Forecast Order-up-to and a perfect-foresight oracle.
- **CLI Interface**: Configure experiments via command-line arguments.
- **Streamlit UI**: Parameter configuration, training with progress/ETA, KPI deltas vs. a chosen baseline, cost-breakdown table, interactive Plotly dashboard, and run comparison.
- **Detailed Analytics**: Weekly cost/action breakdown, per-scenario evaluation, and forward projection averaged across scenarios.
- **Excel Export**: Saves results under `runs/<timestamp>_<product-slug>/` (UI / single CLI run) or `runs/<timestamp>_<product-slug>__<location-slug>__seedN/` (combo sweep) with Summary, Policy Comparison, Inventory Plan, Future Projection, and per-baseline sheets.
- **Hyperparameter Tuning**: Batch sweeps via `tune.py` (explicit combos or full grid).
- **Combo sweep**: `diagnostics/sweep_all_combos.py` trains every product/location pair (optionally restricted) across seeds in parallel.
- **Regression tests**: 34 tests in `tests/` covering forecast causality (with a leak-positive control), checkpoint selection, split/criterion invariants, and stress transforms.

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

   `stable-baselines3` pulls in **PyTorch** as a dependency (first install can take several minutes). `pytest` is listed in `requirements.txt` for the regression suite.

3. **One-shot setup + full fit diagnosis** (optional): from the repo root, `./setup_and_run.sh` creates `.venv` if missing, installs requirements, checks that the demand CSV is present, and runs `FittingTest.py` with its default 5 seeds × 5M-step budget.

## Usage

### Streamlit UI (recommended)

Launch the web interface from the project root:

```bash
streamlit run ui/app.py
```

The UI loads the default scenario CSV (`demand_scenarios/generated_demand_scenarios.csv`). You can upload a different CSV via the sidebar.

Configure product, location, optional scenario subset, inventory parameters (lead time, initial inventory), training settings, cost model, max order quantity, and forecast horizon in the sidebar, then click **Start Training**. Advanced PPO settings (gamma, entropy, smoothing penalty, …) live in a sidebar expander.

After training, explore:

- **KPIs** with optional delta vs. a selected baseline policy (the KPI scope — held-out or in-sample — is shown alongside)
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

> **Default mismatch:** the CLI leaves `--csv-path` empty (legacy Excel mode) unless you pass it. `TrainingConfig` and the Streamlit UI default to the scenario CSV instead.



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

See `[markdown_notes/tune.md](markdown_notes/tune.md)` for details.

### Combo sweep (all product/location pairs)

Trains one run per `(product, location, seed)` through the normal pipeline (checkpoint selection + early stopping). Long-running (hours); use `nohup` if needed:

```bash
python diagnostics/sweep_all_combos.py                      # 36 combos × default seeds, 6 workers
python diagnostics/sweep_all_combos.py --workers 8
python diagnostics/sweep_all_combos.py --seeds 42 1 7
python diagnostics/sweep_all_combos.py --combos-file fitting_tests/notable_combos.tsv --seeds 7
```

Artifacts land under `runs/<timestamp>_<product-slug>__<location-slug>__seedN/`; an overview CSV is appended at `fitting_tests/by_combo_runs_overview.csv`.

### Diagnostics

```bash
pytest tests/                    # 34 regression tests (seconds; no training)
python FittingTest.py            # full fit diagnosis: 5 seeds × 5M steps
python FittingTest.py --seeds 42 1 --timesteps 200000   # quick smoke variant
./setup_and_run.sh               # venv + deps + FittingTest defaults
```

`FittingTest.py` trains one run per seed on the training split, measures seen vs. unseen cost along the learning curve, evaluates the null model, the overfitting criterion and the stress holdout, and writes `summary.json`, `per_seed.csv` and `learning_curve.csv` to `fitting_tests/<timestamp>/`. Its defaults are derived from `TrainingConfig`, so it cannot drift away from the pipeline. Passing `--forecast-mode perfect` or `noisy` prints a warning and records `forecast_uses_lookahead: true` in the summary.

`pytest tests/` is the guard that keeps the observation causal; run it before trusting any measurement.

### CLI Arguments


| Argument              | Description                                                                                                                         | Default                                            |
| --------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| `--csv-path`          | Path to scenario CSV (CSV mode; empty → legacy Excel mode). CLI default is empty; `TrainingConfig` / UI default to the scenario CSV | *(empty — Excel mode unless set)*                  |
| `--file-path`         | Path to Excel data file (legacy mode)                                                                                               | `Sample Data RL4IM UPDATED_with_scenarios_v3.xlsx` |
| `--product`           | Name of the product to optimize                                                                                                     | `Ice Cream Strawberry Flavor`                      |
| `--location`          | Warehouse location                                                                                                                  | `Logistics Hub Lissabon`                           |
| `--lead-time`         | Lead time in weeks (CSV mode)                                                                                                       | `2`                                                |
| `--initial-inventory` | Starting inventory level in units (CSV mode)                                                                                        | `0`                                                |
| `--timesteps`         | Number of training timesteps                                                                                                        | `10000`                                            |
| `--seed`              | Random seed (PPO + scenario draws; same seed + config ⇒ same run)                                                                   | `42`                                               |


Costs, `max_order_qty` and the PPO hyperparameters (`learning_rate`, `gamma`, `gae_lambda`, `clip_range`, `ent_coef`, `n_steps`, `batch_size`, `order_smoothing_penalty`) are set via `TrainingConfig` or the Streamlit UI. The fields governing forecast derivation and evaluation honesty are:


| `TrainingConfig` field      | Description                                                                                               | Default |
| --------------------------- | --------------------------------------------------------------------------------------------------------- | ------- |
| `forecast_mode`             | `ewma` | `given` | `perfect` | `noisy` — how the observed forecast is derived (see Features)              | `ewma`  |
| `forecast_ewma_alpha`       | Smoothing weight of the causal EWMA forecaster                                                            | `0.3`   |
| `forecast_noise_sigma`      | Multiplicative noise σ; `noisy` mode only                                                                 | `0.25`  |
| `test_fraction`             | Share of scenarios held out for the reported KPIs; `0` trains on everything (KPIs are then in-sample)     | `0.2`   |
| `split_seed`                | Seed for the held-out split — independent of `seed`, so seed effects can't be confused with split effects | `7`     |
| `validation_fraction`       | Share of the remaining scenarios reserved for checkpoint selection                                        | `0.15`  |
| `checkpoint_every`          | Timesteps between checkpoints; `0` = auto (`timesteps // 20`, min 500). Rounded to a whole PPO rollout    | `0`     |
| `checkpoint_eval_scenarios` | Validation scenarios scored per checkpoint                                                                | `60`    |
| `early_stopping_patience`   | Checkpoints without improvement before training stops; `0` disables early stopping                        | `4`     |
| `checkpoint_min_delta_pct`  | Improvement required (in %) for a checkpoint to count as a new best                                       | `0.0`   |




## Data Structure



### Scenario CSV (primary)

`demand_scenarios/generated_demand_scenarios.csv` — **100,000** scenarios over **36** product/location combinations (5 products × logistics hubs/plants), weeks `18.2026`–`29.2027` (64 weeks).


| Col 1   | Col 2    | Col 3           | `18.2026` | `19.2026` | …   |
| ------- | -------- | --------------- | --------- | --------- | --- |
| Product | Location | Scenario_Number | 120       | 180       | …   |


- Header names of the first three columns are flexible (e.g. `Product` or `Product_Name`).
- Week columns use `KW.YYYY` (e.g. `18.2026`).
- Each row is one independent demand scenario. Scenarios for the same product/location are split into train / validation / test before training (UI can restrict to a subset first).
- Lead time and initial inventory are **not** in the CSV — supply them via the UI or `--lead-time` / `--initial-inventory`.



### Legacy Excel (optional)

For backwards compatibility the original Excel format is still supported. It requires the sheets: **Demand**, **Current Inventory**, **Lead Time**, and **Forecast**. Used when `--csv-path` is empty. This path runs `forecast_mode='given'` — the Forecast sheet is a genuine forecast — and has no scenario split, so its KPIs are in-sample.

## Outputs

After each run, artifacts are written to a directory under `runs/`:


| Naming                                                             | Used by                                                            |
| ------------------------------------------------------------------ | ------------------------------------------------------------------ |
| `runs/<YYYY-MM-DD_HHMMSS>_<product-slug>/`                         | Streamlit UI, `inventory_ppo.py`, `FittingTest.py`                 |
| `runs/<YYYY-MM-DD_HHMMSS>_<product-slug>__<location-slug>__seedN/` | `diagnostics/sweep_all_combos.py` (unique name per concurrent job) |



| File              | Contents                                                                                                                                            |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `config.json`     | Run parameters, timing, summary KPIs, and a `split` block (`n_train`, `n_validation`, `n_test`, `test_fraction`, `split_seed`, `kpis_are_held_out`) |
| `model.zip`       | Trained PPO model (Stable-Baselines3 format) — the best checkpoint restored, not the last-step policy                                               |
| `checkpoints.csv` | Validation cost curve: `timesteps`, `val_cost`, `is_best`                                                                                           |
| `results.png`     | Static multi-panel dashboard (matplotlib)                                                                                                           |
| `results.xlsx`    | Summary, Policy Comparison, Inventory Plan, Future Projection, baselines                                                                            |
| `records.json`    | Serialized weekly records for UI reload and run comparison                                                                                          |




### Excel Sheet Details

**Summary**


| Metric                | Description                                                                                       |
| --------------------- | ------------------------------------------------------------------------------------------------- |
| Total Cost (€)        | Sum of all costs over the projection period                                                       |
| Service Level (%)     | `(1 − unmet demand / total demand) × 100`                                                         |
| Total Ordered (units) | Cumulative units ordered                                                                          |
| Avg Inventory (units) | Mean end-of-week inventory                                                                        |
| Forecast Weeks        | Number of weeks in the projection                                                                 |
| KPI Scope             | `Held-out (<n> test scenarios, never trained on)` or `In-sample (measured on training scenarios)` |


**Policy Comparison** — one row per policy (PPO + baselines) with the same KPI columns. Non-deployable references are suffixed `[theoretical]`.

**Inventory Plan (PPO) & Future Projection columns**

`Week`, `Due Week`, `Forecast Demand`, `Arrived Qty`, `Order Qty`, `Unmet Demand` (plan only), `Inventory (End)`, `Holding Cost (€)`, `Ordering Cost (€)`, `Lost Sales Cost (€)`, `Total Cost (€)`

Additional sheets export the weekly trajectory of each baseline variant.

## Cost Model

The agent's economic reward is the negative of total costs:

- **Holding Cost**: 13 € per unit in stock
- **Ordering Cost**: 60 € per unit ordered
- **Lost Sales Cost**: 2,500 € per unmet unit (lost-sales model, no backlogging)

All cost parameters are configurable via the UI sidebar or `TrainingConfig`.

Training can additionally apply an **order-smoothing penalty** (default `50.0`, scaled by `max_order_qty`) to discourage sawtooth ordering. That term affects learning only — KPIs, checkpoint selection and Excel exports use real economic costs.

> **Unit convention:** all quantities are integers where **1 unit = 1,000 KG**
> (e.g. a demand of 70 means 70,000 KG).



## Validation Results



### Information available to each policy

Several benchmark policies read the *realized* demand series as their "forecast", so they are
not deployable — they are bounds, not competitors. The best realizable reference is
**Base Stock (99.9 % SL)**.


| Policy                                                   | Lookahead                      | Forecast source                                                                      |
| -------------------------------------------------------- | ------------------------------ | ------------------------------------------------------------------------------------ |
| PPO Agent — `forecast_mode='ewma'` (default)             | none                           | causal EWMA (α = 0.3) over demand observed so far, seeded from a training-side prior |
| EWMA Order-up-to                                         | none                           | causal EWMA of past demand                                                           |
| Base Stock (all SL variants)                             | none                           | fixed order-up-to level `S`                                                          |
| PPO Agent — `forecast_mode='perfect'` / `'noisy'`        | `n_forecast_weeks` (default 4) | realized demand — lookahead ablation, never a reported KPI                           |
| Forecast Order-up-to (perfect foresight) `[theoretical]` | `lead_time + 1` (default 3)    | realized demand (`BS_THEORETICAL`)                                                   |
| Perfect-Foresight Oracle `[theoretical]`                 | full horizon                   | realized demand (`BS_THEORETICAL`)                                                   |


Under the default `ewma` mode the agent has no lookahead whatsoever: this week's demand is
folded into the forecaster only *after* this week's order was placed, and the forecast is a
flat level — all `n_forecast_weeks` horizon slots carry the same value. `set_demand_series()`
is the single place a forecast is derived, so no caller can reintroduce lookahead by
assignment. Only the lookahead-free rows are comparable with one another; the agent therefore
competes on a deliberately weak forecaster. Evaluating against a forecast fitted to the demand
process, with a realistic error model, remains open work.

### Headline result

5 seeds × 5,000,000 timestep budget, all defaults (`fitting_tests/2026-08-05_074613`),
80/20 train/test split with checkpoint selection; 555 scenarios per side:


|                                                 | Value            |
| ----------------------------------------------- | ---------------- |
| Median held-out cost                            | **197,557.81 €** |
| Base Stock 99.9 % SL (best realizable baseline) | 206,309.12 €     |
| Difference                                      | **−4.24 %**      |
| Seeds beating the baseline                      | 5 of 5           |
| Between-seed spread                             | 5.81 %           |
| Verdict                                         | `HEALTHY FIT`    |
| Total runtime                                   | 2,047.4 s        |


All five seeds stopped early, keeping checkpoints at 499,712 / 749,568 / 1,249,280 /
1,249,280 / 1,748,992 of the 5M steps. Held-out cost stops improving well before the budget
ends and then rises, so the timestep budget is a ceiling rather than a mandate:
`BestCostCallback` scores realized economic cost on the validation scenarios, keeps the
cheapest weights, and cuts the run once four consecutive checkpoints fail to improve.

Because a single run's cost varies by several percent across seeds, compare configurations as
a **median over ≥5 seeds** (`--seeds`), never from a single run.

### Generalization / overfitting check

The train/test gap is **−0.42 %** (median over 5 seeds) — the agent is, if anything,
marginally *cheaper* on scenarios it never trained on. A gap on its own decides nothing, so
the criterion requires three conditions simultaneously:


| Condition               | Threshold                      | Measured                   |
| ----------------------- | ------------------------------ | -------------------------- |
| Consistent across seeds | mean gap > 2 × between-seed SE | fails                      |
| Above the null model    | gap > null-model gap + 1.0 pp  | fails (null model −0.21 %) |
| Economically material   | gap > 2.0 %                    | fails                      |


The null model is a fixed base-stock policy (`S=129`) scored on the same two subsets. It has
no parameters to fit and so cannot overfit; whatever gap it shows is what the split produces
by itself. All three conditions fail — verdict `HEALTHY FIT`.

The slope of the gap across the learning curve is reported alongside
(`gap_trend_pp_per_million`): overfitting grows with training, so a flat gap is the strongest
single indicator that an effect is not caused by learning. Here it is +0.24 pp per 1M steps on
a gap that is negative throughout — closing toward zero from below, not opening up. Note that
the null-model gap depends on the order-up-to level and on which subsets are drawn; compare it
only with the agent gap from the same run.

**What the scenario split cannot measure.** All 2,778 scenarios are i.i.d. draws from one
generator over the same 64 weeks (`18.2026`…`29.2027`), and a fresh scenario is drawn on every
episode reset. Held-out scenarios are statistically identical to training ones, so the split
can only detect memorization of individual noise realizations — it contains no distribution
shift and cannot find one.

More importantly, the defect this project actually had was not memorization but *information
leakage within each scenario*: the observed forecast was the realized demand series, so the
agent knew the next weeks exactly before ordering. A train/test split is blind to that by
construction — the leak is present on both sides, and both sides look equally good. Only an
audit of what the observation contains at the moment of the decision can find it. That audit
is `[tests/test_forecast_causality.py](tests/test_forecast_causality.py)`: it rolls two demand
series that agree up to week *k* and diverge afterwards, asserts the week-*k* observation is
identical under `ewma`, and runs the same comparison under `forecast_mode='perfect'` as a
leak-positive control that must fail.

**Structural argument.** The observation is 7 numbers — inventory, `lead_time` pipeline slots,
`n_forecast_weeks` forecast values — and carries no scenario identifier. The policy cannot
condition on *which* scenario it is in; it can only learn a state → order-quantity mapping, and
the network is small (~9,500 parameters) for a low-dimensional, smooth control problem.

### Robustness under distribution shift

The **stress holdout** supplies the distribution shift the split lacks: deterministic
transforms of the held-out sample. The base-stock reference keeps its training-calibrated `S`,
so agent and reference meet each shift equally uncalibrated.


| Variant          | Agent (median) | vs. unstressed | Base-stock ref | Agent / ref |
| ---------------- | -------------- | -------------- | -------------- | ----------- |
| Demand +30 %     | 377,322 €      | +91.0 %        | 401,132 €      | **0.94**    |
| Demand −30 %     | 151,479 €      | −23.3 %        | 150,455 €      | 1.01        |
| Volatility +50 % | 274,260 €      | +38.8 %        | 254,239 €      | **1.08**    |


The agent handles level shifts at least as well as the fixed policy — 6 % better under a demand
surge, level under a slump. Higher volatility is where it loses: 8 % worse than a base-stock
policy whose safety stock absorbs variance by construction, while the agent's flat EWMA
forecast carries no notion of demand spread at all. Widening the observation to include a
volatility estimate is the obvious next experiment.

All three variants are shifts in *magnitude*, applied uniformly across the horizon. They do not
test seasonality changes, trends, or regime switches, and the generator behind the scenarios is
unchanged — this is a robustness probe, not an out-of-distribution proof.

## Project Layout


| Path                              | Role                                                                          |
| --------------------------------- | ----------------------------------------------------------------------------- |
| `inventory_ppo.py`                | Environment, PPO pipeline, baselines, export, CLI                             |
| `FittingTest.py`                  | Multi-seed fit diagnosis: overfitting criterion, null model, stress holdout   |
| `setup_and_run.sh`                | One-shot: create `.venv`, install deps, run `FittingTest.py` defaults         |
| `ui/`                             | Streamlit app, Plotly dashboard, TUM chart theme                              |
| `ui/assets/`                      | TUM logo assets and README banner                                             |
| `tune.py`                         | Hyperparameter search                                                         |
| `tests/`                          | Regression tests (`pytest tests/`)                                            |
| `demand_scenarios/`               | Generated demand scenario CSV                                                 |
| `runs/`                           | Per-run artifacts                                                             |
| `fitting_tests/`                  | `FittingTest.py` output: `summary.json`, `per_seed.csv`, `learning_curve.csv` |
| `archive/leaked-runs/`            | Pre-fix runs kept for provenance only — not comparable with current results   |
| `diagnostics/`                    | Validation / ablation scripts                                                 |
| `diagnostics/sweep_all_combos.py` | Parallel train over all (or selected) product/location × seed combos          |
| `fix_plan_leakage_overfitting.md` | Design record for the leakage / overtraining / criterion fixes                |
| `markdown_notes/`                 | Technical documentation                                                       |
| `LICENSE`                         | MIT license text                                                              |




## Further Documentation

- `[markdown_notes/ALGORITHM.md](markdown_notes/ALGORITHM.md)` — MDP formulation, environment dynamics, PPO, training pipeline, evaluation, benchmark policies, KPIs, design decisions, limitations
- `[markdown_notes/tune.md](markdown_notes/tune.md)` — hyperparameter search via `tune.py`



## License

[MIT](LICENSE)