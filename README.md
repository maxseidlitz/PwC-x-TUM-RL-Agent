# Inventory Optimization with Reinforcement Learning (PPO)

This project implements a **Single-Echelon Inventory Optimization** system using Proximal Policy Optimization (PPO). It trains a Reinforcement Learning agent to make optimal ordering decisions based on generated demand scenarios and lead times, with the goal of minimizing total costs (Holding, Ordering, and Lost Sales).

## Features

- **Custom Gymnasium Environment**: Inventory management with lead times and pipeline inventory. Multi-scenario training: on each episode reset the agent sees a randomly drawn demand scenario, enabling generalization across demand patterns.
- **PPO Agent**: Uses `stable-baselines3` with configurable hyperparameters (learning rate, entropy, GAE, order-smoothing penalty, seed for reproducibility).
- **Scenario-based Training**: Trains on generated demand scenarios from a CSV (100,000 scenarios across 36 product/location combinations) instead of historical data alone.
- **Benchmark Policies**: Compares PPO against service-level Base-Stock tiers (90%, 95%, cost-optimal Newsvendor, 99.9%), Forecast Order-up-to, EWMA Order-up-to, and a perfect-foresight oracle (theoretical upper bound).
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

### Generalization / overfitting check

Two independent checks, both measuring cost on scenarios the agent trained on versus
scenarios it never saw. **Neither shows significant overfitting.**

| Check | Timesteps | Split | Seen | Unseen | Gap |
|---|---:|---|---:|---:|---:|
| Incidental holdout | 10,000 | none — agent randomly draws only ~6 % of the 2,778 scenarios | 237,225 € (n=167) | 236,495 € (n=400) | **−0.31 %** |
| **True holdout** | **1,000,000** | **80/20, 555 scenarios withheld from training** | **210,517 € (n=400)** | **210,855 € (n=400)** | **+0.16 %** |

Both gaps sit inside one standard error (±1,523 € and ±1,110 € respectively), so neither
is statistically distinguishable from zero.

The 1,000,000-timestep run with an explicit 80/20 split is the decisive one: at that
budget the agent draws ~99.8 % of the scenario pool, so the incidental separation that
protects the 10,000-timestep run no longer applies and a real holdout is required.

**Why overfitting is structurally unlikely here:** the observation is 7 numbers —
inventory, `lead_time` pipeline slots, `n_forecast_weeks` forecast values — and carries
no scenario identifier. The policy cannot condition on *which* scenario it is in; it can
only learn a state → order-quantity mapping. The network is also small (~9,500
parameters) for a low-dimensional, smooth control problem.

The observed weakness is the opposite failure mode — **underfitting and seed variance**:
total cost spans 40 % across seeds (198k–278k € at 10,000 timesteps), and the default seed
lands 25 % above the best achievable cost. Compare configurations as a **median over ≥5
seeds** (`--seed`) rather than from a single run; a single-run delta below ~40 % is not
distinguishable from seed noise.

### Information available to each policy

Several benchmark policies read the *realized* demand series as their "forecast", so they
are not deployable as-is — they are upper bounds, not competitors. This matters when
reading any benchmark table:

| Policy | Lookahead | Source |
|---|---|---|
| Perfect-Foresight Oracle | full horizon | realized demand (flagged `theoretical`) |
| PPO Agent | `n_forecast_weeks` (default 4) | realized demand |
| Forecast Order-up-to | `lead_time + 1` (default 3) | realized demand |
| EWMA Order-up-to | none | causal EWMA of past demand — the only lookahead-free forecast |
| Base Stock (all SL variants) | none | fixed order-up-to level `S` |

PPO therefore sees **one week further than the Forecast Order-up-to baseline it is compared
against**; beating that baseline is not by itself evidence of leakage or overfitting. No
policy in this table is evaluated under forecast error — that remains open work.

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
