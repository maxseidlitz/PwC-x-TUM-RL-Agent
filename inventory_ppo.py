"""PPO-based single-echelon inventory replenishment optimizer.

Sections:
  1. Imports & Theme Setup
  2. Dataclasses & Configuration
  3. Gymnasium Environment (SingleEchelonEnv)
  4. Data Loaders & Preprocessors
  5. Baseline Policy Algorithms
  6. Pipeline Executor & Evaluation
  7. Plotting & Export Utilities
  8. CLI / Entrypoint
"""

# =============================================================================
# 1. Imports & Theme Setup
# =============================================================================
import argparse
import copy
import json
import math
import multiprocessing as mp
import re
import sys
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

warnings.simplefilter("ignore")

DEFAULT_FILE_PATH = "Sample Data RL4IM UPDATED_with_scenarios_v3.xlsx"
DEFAULT_CSV_PATH = "demand_scenarios/generated_demand_scenarios.csv"
RUNS_DIR = Path("runs")

BS_COLORS = ['#2CA02C', '#9467BD', '#8C564B', '#E377C2', '#17BECF', '#BCBD22', '#7F7F7F', '#E67E22']
# Baseline set: 4 service-level-calibrated Base-Stock tiers (incl. Newsvendor cost-optimal),
# a forecast-aware and an EWMA-based dynamic order-up-to policy, and a theoretical
# perfect-foresight oracle (upper bound, not a realizable policy).
BS_VARIANTS = ('sl_90', 'sl_95', 'sl_newsvendor', 'sl_999',
               'forecast_order_up_to', 'ewma_order_up_to', 'oracle')
BS_VARIANT_LABELS = {
    'sl_90': 'Base Stock (90% SL)',
    'sl_95': 'Base Stock (95% SL)',
    'sl_newsvendor': 'Base Stock (Cost-Optimal SL)',
    'sl_999': 'Base Stock (99.9% SL)',
    'forecast_order_up_to': 'Forecast Order-up-to (perfect foresight)',
    'ewma_order_up_to': 'EWMA Order-up-to',
    'oracle': 'Perfect-Foresight Oracle',
    # Legacy display labels — kept only so pre-existing runs/*/records.json (saved
    # before this baseline set was introduced) still render nicely, read-only.
    'conservative': 'Conservative (legacy)',
    'middle': 'Middle (legacy)',
    'aggressive': 'Aggressive (legacy)',
}
# Keys that are not realizable policies (upper-bound references only).
# `forecast_order_up_to` is in here because it orders against the *realized* future demand
# (see compute_base_stock_baselines: forecast_arr = demand_arr), i.e. a perfect forecast.
# It was previously flagged realizable, which made it the reference the fitting test judged
# under/overfitting against — an unbeatable bar that no deployable policy could meet.
BS_THEORETICAL = {'oracle', 'forecast_order_up_to'}

# How SingleEchelonEnv derives the forecast the agent observes from a demand series.
#   'ewma'    — causal EWMA over demand already observed in this episode. Uses no future
#               information; the default for scenario-driven (CSV) training.
#   'given'   — use the forecast series the caller passed in verbatim. For the legacy Excel
#               path, which has a genuine Forecast sheet, and for forward projection, where
#               the forecast is all that exists because demand hasn't been realized yet.
#   'perfect' — forecast = realized demand. Zero forecast error, i.e. perfect foresight.
#   'noisy'   — realized demand corrupted by multiplicative noise. Still built from the
#               future, so it is a *degraded oracle*, not a realistic forecaster.
# 'perfect' and 'noisy' both hand the agent information no deployed system has; they are
# ablations for quantifying the value of forecast quality, never a basis for reported KPIs.
FORECAST_MODES = ('ewma', 'given', 'perfect', 'noisy')
FORECAST_MODES_WITH_LOOKAHEAD = {'perfect', 'noisy'}


def _load_chart_theme():
    """Import shared TUM chart palette (falls back to defaults if ui package unavailable)."""
    root = Path(__file__).resolve().parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        from ui.tum_theme import (  # noqa: WPS433
            BG, C_DEM, C_HLD, C_HOR, C_INV, C_LST, C_ORD, C_ORC, C_UNM,
            FONT_FAMILY, FUT_SHADE, GRID, MUTED, PANEL, TEXT, TUM_BLUE_DARK,
        )
        return {
            'BG': BG, 'PANEL': PANEL, 'GRID': GRID, 'TEXT': TEXT, 'MUTED': MUTED,
            'C_INV': C_INV, 'C_DEM': C_DEM, 'C_UNM': C_UNM, 'C_ORD': C_ORD,
            'C_HLD': C_HLD, 'C_ORC': C_ORC, 'C_LST': C_LST, 'C_HOR': C_HOR,
            'FUT_SHADE': FUT_SHADE, 'FONT_FAMILY': FONT_FAMILY, 'TUM_BLUE_DARK': TUM_BLUE_DARK,
        }
    except ImportError:
        return {
            'BG': '#F5F8FA', 'PANEL': '#FFFFFF', 'GRID': '#CCCCCC', 'TEXT': '#333333',
            'MUTED': '#666666', 'C_INV': '#0065BD', 'C_DEM': '#E57373', 'C_UNM': '#C62828',
            'C_ORD': '#F57C00', 'C_HLD': '#4A90D9', 'C_ORC': '#FBC02D', 'C_LST': '#D32F2F',
            'C_HOR': '#005293', 'FUT_SHADE': '#FFF9E6', 'FONT_FAMILY': 'Arial', 'TUM_BLUE_DARK': '#005293',
        }


# =============================================================================
# 2. Dataclasses & Configuration
# =============================================================================
@dataclass
class TrainingConfig:
    # CSV mode (new): path to generated-scenario CSV file
    csv_path: str = DEFAULT_CSV_PATH
    # Legacy Excel mode: path to Excel file (used when csv_path is empty)
    file_path: str = DEFAULT_FILE_PATH
    product: str = "Ice Cream Strawberry Flavor"
    location: str = "Logistics Hub Lissabon"
    scenarios: list = field(default_factory=list)  # legacy Excel scenarios; unused in CSV mode
    # Inventory parameters (CSV mode: not in file, supplied via UI/config)
    lead_time: int = 2
    initial_inventory: int = 0
    timesteps: int = 10000
    learning_rate: float = 5e-4
    holding_cost: float = 13
    ordering_cost: float = 60
    lost_sales_cost: float = 2500
    max_order_qty: int = 0  # 0 = auto-detect from data (4× peak demand)
    n_forecast_weeks: int = 4
    # Penalizes (order_t - order_t-1)^2 / max_order_qty in the training reward to
    # curb sawtooth / cyclical ordering. Does not affect the real economic cost
    # used for KPIs. Dividing by max_order_qty keeps the penalty's strength
    # proportional to product scale (see SingleEchelonEnv.step) — a raw
    # (order_t - order_t-1)^2 term with a fixed coefficient collapsed the policy
    # to always-order-0 on a high-volume product (large max_order_qty) even
    # though the same coefficient worked well on a smaller-volume one, since the
    # penalty grows quadratically with scale while real costs grow ~linearly.
    # 50 is anchored to reproduce the effective strength validated (as 0.2, pre-
    # normalization) on Ice Cream Strawberry/Lissabon — see runs/2026-07-25_123126_*
    # and the fix at runs/2026-07-25_225656_* (the collapse this replaced).
    order_smoothing_penalty: float = 50.0
    # How the observable forecast is derived from demand (see FORECAST_MODES).
    # 'ewma' is the honest default: causal, no future information. 'perfect' reproduces the
    # pre-fix behaviour (forecast = realized demand) and exists only so the value of forecast
    # quality can be measured as an ablation — results from it are not deployment-realistic.
    forecast_mode: str = 'ewma'
    forecast_ewma_alpha: float = 0.3
    forecast_noise_sigma: float = 0.25   # only used by forecast_mode='noisy'
    # --- checkpoint selection / early stopping (see BestCostCallback) -------------------
    # Cost on this problem rises steadily once training runs long, so the policy at the last
    # timestep is not the policy worth keeping. These control how often a candidate is
    # measured and when a stalled run is cut short.
    # Held-out scenarios for reporting. Set to 0.0 for a deployment run that should train on
    # everything — reported KPIs are then in-sample and the run says so.
    test_fraction: float = 0.2
    # Independent of `seed` on purpose: the held-out set must stay identical across training
    # seeds, otherwise seed effects and split effects get confounded.
    split_seed: int = 7
    checkpoint_every: int = 0            # 0 = auto (timesteps // 20, floored at 500)
    checkpoint_eval_scenarios: int = 60  # validation scenarios measured per checkpoint
    validation_fraction: float = 0.15    # share of training scenarios reserved for selection
    early_stopping_patience: int = 4     # checkpoints without improvement before stopping; 0 = off
    checkpoint_min_delta_pct: float = 0.0  # improvement must beat the best by this much (%)
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01  # keeps exploration away from premature 0 / max-order extremes
    n_steps: int = 2048
    batch_size: int = 64
    # Makes a run reproducible: seeds PPO (weight init + action sampling) and the
    # env's per-episode scenario draw. Same seed + same config ⇒ identical results.
    # Because a single run's cost varies by double-digit percent across seeds,
    # compare configurations over several seeds rather than trusting one run.
    seed: int = 42
    verbose: int = 1


@dataclass
class RunResult:
    config: TrainingConfig
    records: list
    future_records: list
    product: str
    location: str
    lead_time: int
    total_cost: float
    service_level: float
    total_ordered: int
    avg_inventory: float
    run_dir: Path
    started_at: str
    finished_at: str
    duration_seconds: float
    hist_demand: list = field(default_factory=list)
    hist_week_labels: list = field(default_factory=list)
    base_stock_results: list = field(default_factory=list)
    model: object = field(repr=False, default=None)
    per_scenario_records: dict = field(default_factory=dict)
    # Checkpoint selection (BestCostCallback): the validation cost curve, which checkpoint
    # was kept, and whether training was cut short. Makes it visible in the run record that
    # the exported policy is not the one training ended on.
    checkpoints: list = field(default_factory=list)   # [(timesteps, val_cost), ...]
    best_timesteps: int = 0
    best_val_cost: float = float('nan')
    stopped_early: bool = False
    # Train/test split (Fix 4). `records`, `total_cost` and the KPI fields above are the
    # *held-out* numbers whenever `split['n_test']` is nonzero; the training-side projection
    # is kept alongside so the in-sample/held-out difference stays inspectable.
    train_records: list = field(default_factory=list)
    train_kpis: dict = field(default_factory=dict)
    train_total_cost: float = float('nan')
    split: dict = field(default_factory=dict)


def config_from_dict(config_dict, file_path=None):
    """Build TrainingConfig from a saved config.json dict."""
    fp = file_path or config_dict.get('file_path', DEFAULT_FILE_PATH)
    return TrainingConfig(
        csv_path=str(config_dict.get('csv_path', '')),
        file_path=fp,
        product=str(config_dict.get('product', '')),
        location=str(config_dict.get('location', '')),
        scenarios=list(config_dict.get('scenarios') or []),
        lead_time=int(config_dict.get('lead_time', 2)),
        initial_inventory=int(config_dict.get('initial_inventory', 0)),
        timesteps=int(config_dict.get('timesteps', 10000)),
        learning_rate=float(config_dict.get('learning_rate', 5e-4)),
        holding_cost=float(config_dict.get('holding_cost', 13)),
        ordering_cost=float(config_dict.get('ordering_cost', 60)),
        lost_sales_cost=float(config_dict.get('lost_sales_cost', 2500)),
        max_order_qty=int(config_dict.get('max_order_qty', 0)),
        n_forecast_weeks=int(config_dict.get('n_forecast_weeks', 4)),
        order_smoothing_penalty=float(config_dict.get('order_smoothing_penalty', 50.0)),
        # Runs saved before forecast_mode existed were trained with forecast = realized
        # demand. They are deliberately *not* defaulted to 'perfect' here: re-running an old
        # config should produce a leak-free agent, not silently resurrect the leak. Their
        # stored KPIs stay as they are; only retraining picks up the fixed behaviour.
        forecast_mode=str(config_dict.get('forecast_mode', 'ewma')),
        forecast_ewma_alpha=float(config_dict.get('forecast_ewma_alpha', 0.3)),
        forecast_noise_sigma=float(config_dict.get('forecast_noise_sigma', 0.25)),
        test_fraction=float(config_dict.get('test_fraction', 0.2)),
        split_seed=int(config_dict.get('split_seed', 7)),
        checkpoint_every=int(config_dict.get('checkpoint_every', 0)),
        checkpoint_eval_scenarios=int(config_dict.get('checkpoint_eval_scenarios', 60)),
        validation_fraction=float(config_dict.get('validation_fraction', 0.15)),
        early_stopping_patience=int(config_dict.get('early_stopping_patience', 4)),
        checkpoint_min_delta_pct=float(config_dict.get('checkpoint_min_delta_pct', 0.0)),
        gamma=float(config_dict.get('gamma', 0.99)),
        gae_lambda=float(config_dict.get('gae_lambda', 0.95)),
        clip_range=float(config_dict.get('clip_range', 0.2)),
        ent_coef=float(config_dict.get('ent_coef', 0.01)),
        n_steps=int(config_dict.get('n_steps', 2048)),
        batch_size=int(config_dict.get('batch_size', 64)),
        verbose=int(config_dict.get('verbose', 0)),
    )


def product_slug(product):
    slug = re.sub(r'[^a-z0-9]+', '-', product.lower()).strip('-')
    return slug or 'product'


def make_run_dir(product, base_dir=None):
    base = Path(base_dir) if base_dir else RUNS_DIR
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y-%m-%d_%H%M%S')
    run_dir = base / f"{stamp}_{product_slug(product)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


# =============================================================================
# 3. Gymnasium Environment (SingleEchelonEnv)
# =============================================================================
# Ceiling on normalized observation values. Inventory can in principle drift
# above _obs_scale under a bad policy (no upper cap on holding); clipping keeps
# those rare excursions from producing outlier inputs the policy/value network
# never trained on.
_OBS_CLIP = 5.0


class SingleEchelonEnv(gym.Env):
    """
    Custom Environment for a single-echelon inventory system.

    Supports multi-scenario training: pass ``demand_scenarios`` (a list of demand arrays,
    one per generated scenario) to have the env randomly pick a different scenario on each
    ``reset()``.  When ``demand_scenarios`` is provided, ``demand_data`` / ``forecast_data``
    are ignored for training but the episode length is derived from the shortest scenario.

    The forecast the agent observes is produced by ``forecast_mode`` (see FORECAST_MODES),
    not by whatever array a caller happens to pass as ``forecast_data``. Under the default
    ``'ewma'`` it is a causal estimate from demand observed so far, so nothing about the
    future reaches the observation. Earlier revisions assigned the realized demand series to
    both ``demand_data`` and ``forecast_data`` in multi-scenario mode, which let the agent
    read the exact demand of the current and next weeks before ordering.
    """
    def __init__(self, demand_data, forecast_data, lead_time, initial_inventory,
                 holding_cost=13, ordering_cost=60, lost_sales_cost=2500,
                 max_order_qty=500, n_forecast_weeks=4, order_smoothing_penalty=50.0,
                 demand_scenarios=None, forecast_mode='ewma', forecast_ewma_alpha=0.3,
                 forecast_noise_sigma=0.25, forecast_noise_seed=0, forecast_prior=None):
        super(SingleEchelonEnv, self).__init__()

        if forecast_mode not in FORECAST_MODES:
            raise ValueError(f'forecast_mode must be one of {FORECAST_MODES}, got {forecast_mode!r}')
        self.forecast_mode = forecast_mode
        self.forecast_ewma_alpha = float(forecast_ewma_alpha)
        self.forecast_noise_sigma = float(forecast_noise_sigma)
        self._forecast_rng = np.random.default_rng(forecast_noise_seed)

        # Multi-scenario training: list of demand arrays to randomly sample from on reset.
        self._demand_scenarios = demand_scenarios  # list[np.ndarray] or None

        self.demand_data = demand_data
        self.forecast_data = forecast_data
        self.lead_time = lead_time
        self.initial_inventory = initial_inventory

        self.holding_cost = holding_cost
        self.ordering_cost = ordering_cost
        self.lost_sales_cost = lost_sales_cost
        self.max_order_qty = max_order_qty
        self.n_forecast_weeks = n_forecast_weeks
        self.order_smoothing_penalty = order_smoothing_penalty
        # Observation normalization must cover whatever inventory level the episode
        # can actually reach (including a warmed-up initial_inventory), not just the
        # per-order cap — otherwise a large starting inventory lands outside the
        # [0, ~1] range the policy network was ever trained on.
        self._obs_scale = max(float(max_order_qty), float(initial_inventory), 1.0)

        # Action space: Continuous [0, 1], will be scaled to [0, max_order_qty] and rounded
        self.action_space = spaces.Box(low=0, high=1, shape=(1,), dtype=np.float32)

        # Observation space:
        # 1. Current Inventory
        # 2. Pipeline Inventory (length = lead_time)
        # 3. Forecast for next N weeks
        obs_dim = 1 + self.lead_time + self.n_forecast_weeks
        self.observation_space = spaces.Box(low=0, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.current_step = 0
        if demand_scenarios is not None:
            # Episode length = shortest scenario minus forecast lookahead
            self.max_steps = min(len(s) for s in demand_scenarios) - n_forecast_weeks
        else:
            self.max_steps = len(demand_data) - n_forecast_weeks

        # Seed level for the causal EWMA forecaster. It stands in for "what a planner knew
        # about this SKU before the episode started", so it must come from data available
        # ahead of time — the pooled training scenarios — never from the episode's own
        # future. Callers evaluating on held-out scenarios should pass the *training*
        # prior explicitly so no held-out statistic reaches the observation.
        if forecast_prior is not None:
            self.forecast_prior = float(forecast_prior)
        elif demand_scenarios is not None:
            self.forecast_prior = float(np.mean(np.concatenate(
                [np.asarray(s, dtype=float) for s in demand_scenarios])))
        else:
            arr = np.asarray(demand_data, dtype=float)
            self.forecast_prior = float(arr.mean()) if arr.size else 0.0

        self._ewma_level = self.forecast_prior

    def set_demand_series(self, demand):
        """Point the env at a demand series and derive the observable forecast from it.

        The single place where forecast_data is produced, so no caller can reintroduce the
        perfect-foresight leak by assigning demand to both fields (which is what the
        multi-scenario reset used to do).
        """
        demand = np.asarray(demand, dtype=float)
        self.demand_data = demand
        if self.forecast_mode == 'perfect':
            self.forecast_data = demand
        elif self.forecast_mode == 'noisy':
            noise = self._forecast_rng.normal(1.0, self.forecast_noise_sigma, size=len(demand))
            self.forecast_data = np.maximum(demand * noise, 0.0)
        # 'ewma' builds its forecast from the running level in _get_obs, and 'given' keeps
        # whatever the caller supplied — neither touches forecast_data here.

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.inventory = self.initial_inventory
        self.pipeline = [0] * self.lead_time
        self.prev_order_qty = 0
        # Forecaster state starts from the pre-episode prior, so week 0 is forecast from
        # what was known beforehand rather than from anything the episode reveals.
        self._ewma_level = self.forecast_prior
        # In multi-scenario mode: draw a random scenario for this episode.
        # Uses the env's own seeded generator (set by super().reset(seed=...)) rather
        # than the global np.random, so the scenario sequence is reproducible from the
        # run's seed alone and independent of unrelated global RNG use.
        if self._demand_scenarios is not None:
            idx = int(self.np_random.integers(0, len(self._demand_scenarios)))
            self.set_demand_series(self._demand_scenarios[idx])
        return self._get_obs(), {}

    def _get_obs(self):
        if self.forecast_mode == 'ewma':
            # A flat EWMA forecast: the level estimated from demand observed *so far* is the
            # best available estimate for every future week, so all horizon slots carry the
            # same value. They are kept as separate observation slots only so the vector
            # shape stays constant across modes.
            forecasts = np.full(self.n_forecast_weeks, self._ewma_level, dtype=float)
        else:
            forecasts = self.forecast_data[self.current_step : self.current_step + self.n_forecast_weeks]
            if len(forecasts) < self.n_forecast_weeks:
                forecasts = np.pad(forecasts, (0, self.n_forecast_weeks - len(forecasts)), 'edge')
        obs = np.concatenate([
            [float(self.inventory)],
            [float(x) for x in self.pipeline],
            [float(x) for x in forecasts]
        ]).astype(np.float32)

        # Normalize so all components stay in a [0, ~1] range regardless of product
        # scale (avoids near-zero gradients for low-demand SKUs), then clip so rare
        # high-inventory excursions can't push the network outside its trained range.
        normalized = obs / self._obs_scale
        return np.clip(normalized, 0.0, _OBS_CLIP)

    def step(self, action):
        # 1. Receive incoming order from pipeline (Lead Time delay)
        arriving_qty = self.pipeline.pop(0)
        self.inventory += arriving_qty
        inventory_after_arrival = self.inventory

        # 2. Observe actual demand for the current week
        actual_demand = self.demand_data[self.current_step]

        # Fold this week's realization into the forecaster. Done here, after the action for
        # this week was already chosen from the previous observation, so demand[t] can only
        # influence the forecast the agent sees from week t+1 onward.
        self._ewma_level = (self.forecast_ewma_alpha * float(actual_demand)
                            + (1.0 - self.forecast_ewma_alpha) * self._ewma_level)

        # 3. Satisfy demand (Lost Sales Model: no backlogging)
        if self.inventory >= actual_demand:
            unmet_demand = 0
            self.inventory -= actual_demand
        else:
            unmet_demand = actual_demand - self.inventory
            self.inventory = 0

        # 4. Agent's action: scale [0, 1] to [0, max_order_qty]
        order_qty = int(round(float(action[0]) * self.max_order_qty))

        # 5. Real economic costs — always linear. Reported via `info` and used for
        #    every KPI/export/baseline comparison, so PPO and baselines are judged
        #    in the same currency regardless of how the training signal is shaped.
        holding_cost_total = self.holding_cost * self.inventory
        ordering_cost_total = self.ordering_cost * order_qty
        lost_sales_cost_total = self.lost_sales_cost * unmet_demand
        reward = -(holding_cost_total + ordering_cost_total + lost_sales_cost_total)

        # 6. Training signal adds one shaping term on top of the real cost: a
        #    quadratic penalty on the week-over-week change in order_qty,
        #    normalized by max_order_qty (order_cap) so it scales linearly (like
        #    the real costs) rather than quadratically with product size. This
        #    discourages the sawtooth (spike-then-skip) pattern PPO tends to
        #    converge to when nothing in the objective distinguishes a smooth
        #    ramp from a spike of the same total quantity.
        #    An earlier version also log-scaled the lost-sales term to tame its
        #    ~190x-holding-cost magnitude, but that made large stockouts look
        #    artificially cheap on high-volume products (e.g. compressing a
        #    421-unit stockout to ~6 log-units made it train-cheaper than the
        #    ordering cost needed to prevent it), so the policy collapsed to
        #    never ordering at all — see runs/2026-07-25_232101_*. Using the
        #    real linear stockout cost here keeps the training signal and the
        #    reported/compared cost consistent at every product scale.
        order_delta = order_qty - self.prev_order_qty
        order_cap = max(float(self.max_order_qty), 1.0)
        smoothing_penalty = self.order_smoothing_penalty * (order_delta ** 2) / order_cap
        train_reward = -(holding_cost_total + ordering_cost_total
                          + lost_sales_cost_total + smoothing_penalty)
        self.prev_order_qty = order_qty

        # 7. Add new order to the end of the pipeline
        self.pipeline.append(order_qty)

        # 8. Update step and check termination
        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        truncated = False

        info = {
            "actual_demand":           actual_demand,
            "arriving_qty":            arriving_qty,
            "inventory_after_arrival": inventory_after_arrival,
            "order_qty":               order_qty,
            "unmet_demand":            unmet_demand,
            "inventory":               self.inventory,
            "reward":                  reward,
            "holding_cost_total":      holding_cost_total,
            "ordering_cost_total":     ordering_cost_total,
            "lost_sales_cost_total":   lost_sales_cost_total,
        }

        # Scaled for PPO convergence (shaped training reward, not the real cost).
        return self._get_obs(), train_reward / 1000.0, terminated, truncated, info


# =============================================================================
# 4. Data Loaders & Preprocessors
# =============================================================================
def _strip_df_columns(df):
    """Strip whitespace from string column names in-place; returns df for chaining."""
    df.columns = [c.strip() if isinstance(c, str) else c for c in df.columns]
    return df


def _resolve_sheet_name(sheet_names, base_name):
    """Match a sheet name tolerant of surrounding whitespace; falls back to base_name."""
    for name in sheet_names:
        if name.strip() == base_name:
            return name
    return base_name


def _read_excel_sheet(file_path, sheet_names, base_name):
    """Read one Excel sheet by (whitespace-tolerant) name with stripped column headers."""
    sheet_name = _resolve_sheet_name(sheet_names, base_name)
    return _strip_df_columns(pd.read_excel(file_path, sheet_name=sheet_name))


def load_lead_time_table(file_path=DEFAULT_FILE_PATH):
    """Load per-(product, location) lead times from the Excel ``Lead Time`` sheet.

    Keys are stripped ``(product, location)`` strings; values are lead time in weeks.
    Used by CSV-mode training when lead times are not in the scenario CSV itself.
    """
    sheet_names = pd.ExcelFile(file_path).sheet_names
    df = _read_excel_sheet(file_path, sheet_names, 'Lead Time')
    if 'Product' not in df.columns or 'Location' not in df.columns:
        raise ValueError(f"Lead Time sheet in {file_path} needs Product and Location columns")
    lt_col = 'Lead Time in weeks'
    if lt_col not in df.columns:
        raise ValueError(f"Lead Time sheet in {file_path} needs column {lt_col!r}")
    table = {}
    for _, row in df.iterrows():
        key = (str(row['Product']).strip(), str(row['Location']).strip())
        table[key] = int(row[lt_col])
    return table


def lookup_lead_time(table, product, location, default=None):
    """Look up lead time for a product/location; ``default`` or KeyError if missing."""
    key = (str(product).strip(), str(location).strip())
    if key in table:
        return int(table[key])
    if default is not None:
        return int(default)
    raise KeyError(f"No lead time for {product!r} @ {location!r}")


def load_data(file_path, product, location, scenario=None):
    """
    Load data from the Excel file and handle potential whitespace in sheet/column names.
    Supports an optional Scenario column in the Forecast sheet (v3+).
    Returns: demand, forecast, lead_time, initial_inventory, week_labels,
             future_forecast, future_week_labels
    """
    sheet_names = pd.ExcelFile(file_path).sheet_names

    df_demand    = _read_excel_sheet(file_path, sheet_names, 'Demand')
    df_inventory = _read_excel_sheet(file_path, sheet_names, 'Current Inventory')
    df_lead_time = _read_excel_sheet(file_path, sheet_names, 'Lead Time')
    df_forecast  = _read_excel_sheet(file_path, sheet_names, 'Forecast')

    week_labels = df_demand.columns[2:].tolist()

    demand_row = df_demand[(df_demand['Product'] == product) & (df_demand['Location'] == location)]
    if demand_row.empty:
        raise ValueError(f"No demand data found for {product} at {location}")
    demand = demand_row.iloc[0, 2:].values.astype(int)

    inventory_row = df_inventory[
        (df_inventory['Product'] == product) & (df_inventory['Location'] == location)]
    if inventory_row.empty:
        raise ValueError(f"No inventory data found for {product} at {location}")
    inventory = inventory_row.iloc[0, 2]

    lt_row = df_lead_time[
        (df_lead_time['Product'] == product) & (df_lead_time['Location'] == location)]
    if lt_row.empty:
        raise ValueError(f"No lead time data found for {product} at {location}")
    lead_time = int(lt_row['Lead Time in weeks'].values[0])

    # Detect scenario column — shifts week data from index 2 to 3
    has_scenario_col = 'Scenario' in df_forecast.columns
    forecast_col_start = 3 if has_scenario_col else 2

    filt = (df_forecast['Product'] == product) & (df_forecast['Location'] == location)
    if has_scenario_col and scenario is not None:
        filt = filt & (df_forecast['Scenario'] == scenario)
    forecast_rows = df_forecast[filt]
    if forecast_rows.empty:
        raise ValueError(f"No forecast data found for {product} at {location}"
                         + (f" (scenario={scenario})" if scenario else ""))
    forecast = forecast_rows.iloc[0, forecast_col_start:].values.astype(int)

    demand_week_set = set(str(w) for w in week_labels)
    forecast_all_week_labels = df_forecast.columns[forecast_col_start:].tolist()
    future_week_labels = [w for w in forecast_all_week_labels if str(w) not in demand_week_set]
    if future_week_labels:
        future_forecast = forecast_rows.iloc[0][future_week_labels].values.astype(int)
    else:
        future_forecast = np.array([], dtype=int)
        future_week_labels = []

    return demand, forecast, lead_time, inventory, week_labels, future_forecast, future_week_labels


def _read_csv_normalized(csv_path):
    """Read scenario CSV and normalize it to fixed internal column names.

    The first three columns are always: product, location, scenario_id.
    Their actual header names don't matter (Product/Product_Name/etc. all work).
    Week columns (index 3+) are kept as-is.
    """
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    # Rename first three columns to canonical names regardless of what they're called
    cols = list(df.columns)
    cols[0], cols[1], cols[2] = '_product', '_location', '_scenario_id'
    df.columns = cols
    df['_product'] = df['_product'].astype(str).str.strip()
    df['_location'] = df['_location'].astype(str).str.strip()
    df['_scenario_id'] = df['_scenario_id'].astype(str).str.strip()
    return df


def load_csv_scenarios(csv_path, product, location):
    """Parse a scenario CSV file and return demand scenarios for a product/location pair.

    The CSV must have product, location, and scenario columns as the first three columns
    (any header names work), followed by week columns in "KW.YYYY" format.

    Returns:
        scenarios   – list of {'id': str, 'demand': np.ndarray}
        week_labels – list of str (column header names for all week columns)
    """
    df = _read_csv_normalized(csv_path)
    filt = (df['_product'] == str(product).strip()) & (df['_location'] == str(location).strip())
    rows = df[filt]
    if rows.empty:
        raise ValueError(f"No scenarios found for product '{product}' at location '{location}'")

    week_cols = [c for c in df.columns if c not in ('_product', '_location', '_scenario_id')]
    scenarios = []
    for _, row in rows.iterrows():
        demand = row[week_cols].values.astype(float).astype(int)
        scenarios.append({'id': row['_scenario_id'], 'demand': demand})

    return scenarios, week_cols


def list_products_from_csv(csv_path):
    """Return sorted unique product names from a scenario CSV."""
    df = _read_csv_normalized(csv_path)
    return sorted(df['_product'].unique().tolist())


def list_locations_for_product_csv(csv_path, product):
    """Return sorted unique locations for a product in a scenario CSV."""
    df = _read_csv_normalized(csv_path)
    filt = df['_product'] == str(product).strip()
    return sorted(df[filt]['_location'].unique().tolist())


def list_scenarios(file_path):
    """Return sorted unique scenario names from the Forecast sheet, or [] if no Scenario column."""
    sheet_names = pd.ExcelFile(file_path).sheet_names
    df = _read_excel_sheet(file_path, sheet_names, 'Forecast')
    if 'Scenario' not in df.columns:
        return []
    return sorted(df['Scenario'].dropna().unique().tolist())


def suggest_max_order_qty(demand_data: np.ndarray) -> int:
    """Return a sensible order cap: 4× peak weekly demand, minimum 10."""
    return max(1, int(np.max(demand_data)) * 4)


def list_product_location_pairs(file_path):
    """Return valid (product, location) pairs from the Demand sheet."""
    sheet_names = pd.ExcelFile(file_path).sheet_names
    df_demand = _read_excel_sheet(file_path, sheet_names, 'Demand')
    pairs = df_demand[['Product', 'Location']].drop_duplicates()
    return [(row['Product'], row['Location']) for _, row in pairs.iterrows()]


def list_products(file_path):
    pairs = list_product_location_pairs(file_path)
    return sorted({p for p, _ in pairs})


def list_locations_for_product(file_path, product):
    pairs = list_product_location_pairs(file_path)
    return sorted({loc for p, loc in pairs if p == product})


# =============================================================================
# 5. Baseline Policy Algorithms
# =============================================================================
def _arrival_label(week_labels, order_step_idx, lead_time):
    idx = order_step_idx + lead_time
    if idx < len(week_labels):
        return str(week_labels[idx])
    return f"+{idx - len(week_labels) + 1}wk"


def _simulate_policy(
    key, demand, forecast, week_labels, lead_time, initial_inventory,
    holding_cost, ordering_cost, lost_sales_cost, order_rule,
):
    """Generic single-echelon simulator driven by a pluggable order_rule(step,
    inventory_position, forecast) -> order_qty callback. Shared by every baseline
    policy (Base-Stock S-tiers, forecast/EWMA order-up-to, perfect-foresight oracle)."""
    demand = np.asarray(demand, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    week_labels = [str(w) for w in week_labels]
    lead_time = int(lead_time)
    pipeline = [0.0] * lead_time
    inventory = float(initial_inventory)
    records = []

    for step, demand_value in enumerate(demand):
        arriving_qty = pipeline.pop(0) if pipeline else 0.0
        inventory += arriving_qty
        inventory_after_arrival = inventory

        unmet_demand = max(float(demand_value) - inventory, 0.0)
        inventory = max(inventory - float(demand_value), 0.0)

        inventory_position = inventory + sum(pipeline)
        order_qty = max(float(order_rule(step, inventory_position, forecast)), 0.0)

        holding_cost_total = float(holding_cost) * inventory
        ordering_cost_total = float(ordering_cost) * order_qty
        lost_sales_cost_total = float(lost_sales_cost) * unmet_demand
        reward = -(holding_cost_total + ordering_cost_total + lost_sales_cost_total)

        if lead_time > 0:
            pipeline.append(order_qty)

        records.append({
            'week': week_labels[step] if step < len(week_labels) else f'W{step}',
            'due': _arrival_label(week_labels, step, lead_time),
            'method': key,
            'actual_demand': float(demand_value),
            'forecast': float(forecast[step]) if step < len(forecast) else float('nan'),
            'arriving_qty': arriving_qty,
            'inventory_after_arrival': inventory_after_arrival,
            'order_qty': order_qty,
            'unmet_demand': unmet_demand,
            'inventory': inventory,
            'reward': reward,
            'holding_cost_total': holding_cost_total,
            'ordering_cost_total': ordering_cost_total,
            'lost_sales_cost_total': lost_sales_cost_total,
        })

    return records


def _inv_norm_cdf(p):
    """Standalone inverse-normal-CDF (Acklam's rational approximation, no scipy dependency)."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    p = min(max(float(p), 1e-10), 1 - 1e-10)
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def _service_level_S(avg_demand, std_demand, lead_time, target_sl):
    """Order-up-to level S calibrated to a target cycle service level (safety-stock formula)."""
    z = _inv_norm_cdf(target_sl)
    sigma_lt = std_demand * math.sqrt(max(lead_time, 0))
    return int(round(avg_demand * lead_time + z * sigma_lt))


def _ewma_forecast_series(demand_arr, alpha=0.3):
    """Causal EWMA of *realized* historical demand — no lookahead. Entry t is the
    forecast available before observing demand[t] (seeded with the series mean)."""
    demand_arr = np.asarray(demand_arr, dtype=float)
    n = len(demand_arr)
    out = np.empty(n, dtype=float)
    level = float(np.mean(demand_arr)) if n else 0.0
    for t in range(n):
        out[t] = level
        level = alpha * demand_arr[t] + (1 - alpha) * level
    return out


def _order_up_to_rule(step, inventory_position, forecast_values, horizon):
    """Order up to the summed forecast over the next `horizon` weeks (lead_time+1)."""
    window = forecast_values[step: step + horizon]
    if len(window) < horizon:
        pad_value = window[-1] if len(window) else 0.0
        window = np.pad(window, (0, horizon - len(window)), constant_values=pad_value)
    return max(float(np.sum(window)) - inventory_position, 0.0)


def _oracle_order_plan(demand_arr, lead_time, max_order_qty, initial_inventory=0.0):
    """Greedy hindsight order plan: assign each week's demand to the latest feasible
    order slot (minimizing holding time) subject to the per-week max_order_qty cap.
    Not a provably cost-optimal solve, but a fast, defensible upper-bound heuristic.

    `initial_inventory` is drawn down against the earliest weeks' demand first (it's
    on hand before any new order can arrive) so pre-existing starting stock isn't
    stranded as permanent, un-costed-for holding — without this, any nonzero starting
    inventory sits untouched for the whole horizon and inflates the plan's cost above
    what a truly cost-minimizing hindsight planner (which would spend down free stock
    before ordering more) would achieve.
    """
    demand_arr = np.asarray(demand_arr, dtype=float)
    n = len(demand_arr)
    remaining_stock = float(initial_inventory)
    effective_demand = np.empty(n, dtype=float)
    for t in range(n):
        covered = min(remaining_stock, demand_arr[t])
        remaining_stock -= covered
        effective_demand[t] = demand_arr[t] - covered

    cap = float(max_order_qty) if max_order_qty else float('inf')
    remaining_capacity = [cap] * n
    order_qty = [0.0] * n
    for t in range(n):
        need = float(effective_demand[t])
        slot = t - int(lead_time)
        while need > 1e-9 and slot >= 0:
            take = min(need, remaining_capacity[slot])
            if take > 0:
                order_qty[slot] += take
                remaining_capacity[slot] -= take
                need -= take
            slot -= 1
        # any remaining `need` here is unavoidable (no earlier slot/capacity left)
    return order_qty


def run_base_stock_policy(
    S, demand_data, week_labels, lead_time, initial_inventory,
    holding_cost=13, ordering_cost=60, lost_sales_cost=250,
):
    """Simulate a fixed base-stock policy: order_qty = max(0, S - inventory_position).
    Thin wrapper around the shared `_simulate_policy` simulator."""
    def order_rule(_step, inventory_position, _forecast):
        return max(float(S) - inventory_position, 0.0)

    return _simulate_policy(
        f'BaseStock S={S}', demand_data, demand_data, week_labels, lead_time,
        initial_inventory, holding_cost, ordering_cost, lost_sales_cost, order_rule,
    )


def _serialize_base_stock_results(bs_results):
    return [
        {
            'S': b.get('S'),
            'variant': b['variant'],
            'label': b.get('label', BS_VARIANT_LABELS.get(b['variant'], b['variant'])),
            'theoretical': bool(b.get('theoretical', False)),
            'kpis': b['kpis'],
            'records': _serialize_records(b['records']),
        }
        for b in bs_results
    ]


def deserialize_base_stock_results(payload):
    """Restore structured baseline list from records.json payload. Tolerates the
    old 3-variant (conservative/middle/aggressive) shape from pre-existing runs."""
    if not payload:
        return []
    out = []
    for item in payload:
        records = item.get('records', [])
        kpis = item.get('kpis')
        if not kpis and records:
            kpis = _policy_kpis(records)
        variant = item.get('variant', 'middle')
        s_val = item.get('S')
        out.append({
            'S': int(s_val) if s_val is not None else None,
            'variant': variant,
            'label': item.get('label', BS_VARIANT_LABELS.get(variant, variant)),
            'theoretical': bool(item.get('theoretical', variant in BS_THEORETICAL)),
            'records': records,
            'kpis': kpis or _policy_kpis([]),
        })
    return out


def compute_base_stock_baselines(config, demand_data, lead_time, initial_inventory,
                                 active_scenarios=None, all_scenarios=None,
                                 scenario_demands=None, week_labels=None,
                                 max_order_qty=None):
    """Compute the full baseline policy set on the planning period: four
    service-level-calibrated Base-Stock tiers (incl. a Newsvendor cost-optimal
    tier derived from the actual holding/lost-sales cost ratio), a forecast-aware
    and an EWMA-based dynamic order-up-to policy, and a perfect-foresight oracle
    (theoretical upper bound, not a realizable policy).

    CSV mode: pass ``scenario_demands`` (list of np.ndarray) and ``week_labels`` (list of str).
    Excel mode: leave those as None and provide ``active_scenarios`` / ``all_scenarios``.
    """
    # Collect (demand_arr, week_labels_for_scenario) pairs to simulate every policy on.
    scenario_pairs = []
    if scenario_demands is not None:
        for demand_arr in scenario_demands:
            scenario_pairs.append((np.asarray(demand_arr, dtype=float), week_labels or []))
    else:
        if all_scenarios is None:
            all_scenarios = list_scenarios(config.file_path)
        if active_scenarios is None:
            active_scenarios = config.scenarios if config.scenarios else (all_scenarios[:1] or [None])
        for sc in active_scenarios:
            sc_key = sc if sc in all_scenarios else None
            _, _, _, _, _, sc_future_forecast, sc_future_week_labels = load_data(
                config.file_path, config.product, config.location, scenario=sc_key,
            )
            scenario_pairs.append((np.asarray(sc_future_forecast, dtype=float), sc_future_week_labels))

    # avg/std of demand across all realized scenarios (not the pre-averaged demand_data,
    # which would understate true variability and undersize the safety stock).
    if scenario_demands is not None and scenario_pairs:
        pooled = np.concatenate([arr for arr, _ in scenario_pairs if len(arr)])
        avg_demand = float(np.mean(pooled))
        std_demand = float(np.std(pooled))
    else:
        avg_demand = float(np.mean(demand_data))
        std_demand = float(np.std(demand_data))

    if max_order_qty is None or max_order_qty <= 0:
        max_order_qty = suggest_max_order_qty(demand_data)

    lost_sales_cost = float(config.lost_sales_cost)
    holding_cost = float(config.holding_cost)
    cost_ratio = lost_sales_cost / max(lost_sales_cost + holding_cost, 1e-9)

    sl_targets = [
        ('sl_90', 'Base Stock (90% SL)', 0.90),
        ('sl_95', 'Base Stock (95% SL)', 0.95),
        ('sl_newsvendor', f'Base Stock (Cost-Optimal, {cost_ratio * 100:.1f}% SL)', cost_ratio),
        ('sl_999', 'Base Stock (99.9% SL)', 0.999),
    ]

    specs = []
    for key, label, target_sl in sl_targets:
        S = _service_level_S(avg_demand, std_demand, lead_time, target_sl)
        specs.append({'key': key, 'label': label, 'S': S, 'theoretical': False, 'kind': 's'})
    # theoretical=True: this policy is driven by `demand_arr` itself (see the 'forecast'
    # branch below), so it plans against a perfect forecast and is an upper bound, not a
    # deployable policy. The realizable forecast-driven counterpart is `ewma_order_up_to`.
    specs.append({'key': 'forecast_order_up_to', 'label': BS_VARIANT_LABELS['forecast_order_up_to'],
                  'S': None, 'theoretical': True, 'kind': 'forecast'})
    specs.append({'key': 'ewma_order_up_to', 'label': BS_VARIANT_LABELS['ewma_order_up_to'],
                  'S': None, 'theoretical': False, 'kind': 'ewma'})
    specs.append({'key': 'oracle', 'label': BS_VARIANT_LABELS['oracle'],
                  'S': None, 'theoretical': True, 'kind': 'oracle'})

    results = []
    for spec in specs:
        scenario_bs_list = []
        for demand_arr, wl in scenario_pairs:
            if len(demand_arr) == 0:
                continue

            if spec['kind'] == 's':
                S = spec['S']
                order_rule = lambda step, pos, fc, _S=S: max(float(_S) - pos, 0.0)
                # Static S-policy ignores `fc` entirely; passed only so _simulate_policy can
                # record a forecast column. No lookahead reaches the order decision.
                forecast_arr = demand_arr
            elif spec['kind'] == 'forecast':
                order_rule = lambda step, pos, fc: _order_up_to_rule(step, pos, fc, lead_time + 1)
                # Realized demand as the forecast => perfect foresight. Deliberate: this spec
                # is the theoretical forecast-driven bound (theoretical=True above).
                forecast_arr = demand_arr
            elif spec['kind'] == 'ewma':
                order_rule = lambda step, pos, fc: _order_up_to_rule(step, pos, fc, lead_time + 1)
                forecast_arr = _ewma_forecast_series(demand_arr)
            else:  # oracle
                plan = _oracle_order_plan(demand_arr, lead_time, max_order_qty, initial_inventory)
                order_rule = lambda step, pos, fc, _plan=plan: (
                    _plan[step] if step < len(_plan) else 0.0)
                forecast_arr = demand_arr

            bs_records = _simulate_policy(
                spec['key'], demand_arr, forecast_arr, wl, lead_time, initial_inventory,
                holding_cost, config.ordering_cost, lost_sales_cost, order_rule,
            )
            if bs_records:
                scenario_bs_list.append(bs_records)

        if len(scenario_bs_list) > 1:
            bs_records = _average_records(scenario_bs_list)
        elif scenario_bs_list:
            bs_records = scenario_bs_list[0]
        else:
            bs_records = []

        results.append({
            'S': spec['S'],
            'variant': spec['key'],
            'label': spec['label'],
            'theoretical': spec['theoretical'],
            'records': bs_records,
            'kpis': _policy_kpis(bs_records),
        })
    return results


def ensure_base_stock_baselines(config, file_path=None):
    """Compute baselines from config (for runs missing persisted baseline data)."""
    if isinstance(config, dict):
        cfg = config_from_dict(config, file_path=file_path)
    else:
        cfg = config

    if getattr(cfg, 'csv_path', ''):
        # CSV mode: load scenarios from CSV to recompute baselines
        csv_scenarios, week_labels = load_csv_scenarios(
            cfg.csv_path, cfg.product, cfg.location,
        )
        demand_arrays = [s['demand'] for s in csv_scenarios]
        demand_data = np.array([np.mean(demand_arrays, axis=0)], dtype=float).flatten().astype(int)
        return compute_base_stock_baselines(
            cfg, demand_data, cfg.lead_time, cfg.initial_inventory,
            scenario_demands=demand_arrays, week_labels=list(week_labels),
            max_order_qty=cfg.max_order_qty,
        )

    # Legacy Excel mode
    all_scenarios = list_scenarios(cfg.file_path)
    active_scenarios = cfg.scenarios if cfg.scenarios else (all_scenarios[:1] or [None])
    first_scenario = active_scenarios[0] if active_scenarios[0] in all_scenarios else None
    demand_data, _, lead_time, initial_inventory, _, _, _ = load_data(
        cfg.file_path, cfg.product, cfg.location, scenario=first_scenario,
    )
    return compute_base_stock_baselines(
        cfg, demand_data, lead_time, initial_inventory,
        active_scenarios=active_scenarios, all_scenarios=all_scenarios,
        max_order_qty=cfg.max_order_qty,
    )


def _policy_kpis(records):
    """Display-ready KPI dict (rounded, €-labeled keys) for a list of simulation records."""
    k = compute_kpis(records)
    return {
        'Total Cost (€)':    round(k['total_cost'], 2),
        'Service Level (%)': round(k['service_level'], 2),
        'Total Ordered':     k['total_ordered'],
        'Avg Inventory':     round(k['avg_inventory'], 2),
    }


# =============================================================================
# 6. Pipeline Executor & Evaluation
# =============================================================================
def compute_kpis(records):
    if not records:
        return {'total_cost': 0.0, 'service_level': 0.0, 'total_ordered': 0, 'avg_inventory': 0.0}
    demand = np.array([r['actual_demand'] for r in records], dtype=float)
    unmet = np.array([r['unmet_demand'] for r in records], dtype=float)
    orders = np.array([r['order_qty'] for r in records], dtype=float)
    inventory = np.array([r['inventory'] for r in records], dtype=float)
    rewards = np.array([r['reward'] for r in records], dtype=float)
    return {
        'total_cost': float(-rewards.sum()),
        'service_level': 100.0 * (1 - unmet.sum() / max(demand.sum(), 1)),
        'total_ordered': int(orders.sum()),
        'avg_inventory': float(inventory.mean()),
    }


class ProgressCallback(BaseCallback):
    def __init__(self, total_timesteps, on_progress=None, verbose=0):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.on_progress = on_progress

    def _on_step(self):
        if self.on_progress:
            self.on_progress(self.num_timesteps, self.total_timesteps)
        return True


def evaluate_scenario_costs(model, scenarios, eval_env, deterministic=True):
    """Real total cost per scenario under a deterministic rollout.

    Costs are read from ``info['reward']`` — the linear economic cost — never the shaped
    training reward, so anything selecting on these numbers optimizes the same quantity the
    KPIs and baseline comparisons are expressed in.

    ``eval_env`` must be built with ``demand_scenarios=None``; otherwise its ``reset()``
    would draw a random scenario and discard the series set here.
    """
    costs = []
    for demand in scenarios:
        eval_env.set_demand_series(demand)
        obs, _ = eval_env.reset()
        total, done = 0.0, False
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, _, terminated, truncated, info = eval_env.step(action)
            total += -float(info['reward'])
            done = terminated or truncated
        costs.append(total)
    return np.array(costs, dtype=float)


def align_checkpoint_interval(every, n_steps):
    """Round a checkpoint interval to a whole number of PPO rollouts.

    PPO only changes the policy once per rollout of `n_steps`, so evaluating more often than
    that re-measures a byte-identical policy. Beyond the wasted rollouts, each duplicate
    reads as "no improvement" and consumes early-stopping patience, so an unaligned interval
    makes training stop before it has actually stalled.
    """
    n_steps = max(int(n_steps), 1)
    every = max(int(every), n_steps)
    if every % n_steps:
        every = round(every / n_steps) * n_steps
    return int(every)


class BestCostCallback(BaseCallback):
    """Retains the cheapest policy seen during training and stops once it stops improving.

    Without this, ``learn()`` returns whatever policy happens to exist at the last timestep,
    and on this problem that is reliably a bad one: measured cost rises monotonically after
    roughly 1M steps on both seen and held-out scenarios (see the learning curves under
    fitting_tests/), so a 5M-step run ends ~12 % worse than its own optimum around 500k-1M.
    Selecting the best checkpoint turns the timestep budget into a ceiling rather than a
    mandate, and `patience` cuts the run short once further training only costs time.

    Selection uses real economic cost on scenarios the agent does not train on, so it is
    model selection on a validation signal — not on the training objective.
    """

    def __init__(self, eval_scenarios, eval_env, every, patience=0, min_delta_pct=0.0,
                 label='val', verbose=0):
        super().__init__(verbose)
        self.eval_scenarios = eval_scenarios
        self.eval_env = eval_env
        self.every = max(int(every), 1)
        self.patience = int(patience)          # 0 disables early stopping
        self.min_delta_pct = float(min_delta_pct)
        self.label = label
        self.best_cost = float('inf')
        self.best_parameters = None
        self.best_timesteps = 0
        self.checkpoints = []                  # [(timesteps, cost), ...]
        self.stopped_early = False
        self._since_improvement = 0

    def _evaluate(self):
        return float(evaluate_scenario_costs(self.model, self.eval_scenarios, self.eval_env).mean())

    def _on_step(self) -> bool:
        if self.num_timesteps % self.every >= self.training_env.num_envs:
            return True

        cost = self._evaluate()
        self.checkpoints.append((self.num_timesteps, cost))

        threshold = self.best_cost * (1.0 - self.min_delta_pct / 100.0)
        if cost < threshold:
            self.best_cost = cost
            # deepcopy: get_parameters() hands back live tensors, so without it the stored
            # "best" would keep mutating as training continues.
            self.best_parameters = copy.deepcopy(self.model.get_parameters())
            self.best_timesteps = self.num_timesteps
            self._since_improvement = 0
            marker = '  <- best'
        else:
            self._since_improvement += 1
            marker = f'  ({self._since_improvement}/{self.patience} without improvement)' \
                if self.patience else ''

        if self.verbose:
            print(f'    [{self.num_timesteps:>9,}] {self.label} cost {cost:>12,.0f}{marker}',
                  flush=True)

        if self.patience and self._since_improvement >= self.patience:
            self.stopped_early = True
            if self.verbose:
                print(f'    early stop: no improvement for {self.patience} checkpoints; '
                      f'best {self.best_cost:,.0f} at {self.best_timesteps:,} steps', flush=True)
            return False       # returning False is what tells SB3 to end learn()
        return True

    def restore_best(self, model):
        """Load the best checkpoint back into `model`. No-op if nothing was recorded."""
        if self.best_parameters is None:
            return False
        model.set_parameters(self.best_parameters)
        return True


def _to_python_scalar(v):
    """Convert a single numpy scalar/array to a plain JSON/pandas-friendly Python value."""
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def _json_default(obj):
    converted = _to_python_scalar(obj)
    if converted is obj:
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
    return converted


def _serialize_records(records):
    return [{k: _to_python_scalar(v) for k, v in r.items()} for r in records]


def _average_records(all_records_list):
    """Average per-week records across multiple scenario simulations (week-by-week mean)."""
    n_weeks = min(len(r) for r in all_records_list)
    numeric_keys = [
        'actual_demand', 'arriving_qty', 'inventory_after_arrival', 'order_qty',
        'unmet_demand', 'inventory', 'reward',
        'holding_cost_total', 'ordering_cost_total', 'lost_sales_cost_total',
    ]
    averaged = []
    for i in range(n_weeks):
        row = {k: v for k, v in all_records_list[0][i].items() if k not in numeric_keys}
        for k in numeric_keys:
            vals = [r[i][k] for r in all_records_list if k in r[i]]
            row[k] = float(np.mean(vals))
        averaged.append(row)
    return averaged


def run_future_projection(model, final_inventory, final_pipeline, future_forecast,
                           future_week_labels, lead_time, n_forecast_weeks=4,
                           holding_cost=13, ordering_cost=60, lost_sales_cost=2500,
                           max_order_qty=200, order_smoothing_penalty=50.0):
    if len(future_forecast) == 0:
        print("No future forecast weeks found in the data — skipping forward projection.")
        return []

    padded = np.append(future_forecast, np.full(n_forecast_weeks, future_forecast[-1]))

    # forecast_mode='given': `padded` is the forward forecast, and demand for these weeks has
    # not been realized yet, so the forecast is genuinely all the information there is. This
    # is *not* the perfect-foresight leak that the historical path had — here the simulated
    # "actual" demand equals the forecast because the forecast is the only demand estimate
    # available, not because a known realization was copied into the observation.
    env = SingleEchelonEnv(
        demand_data=padded, forecast_data=padded, lead_time=lead_time,
        initial_inventory=int(final_inventory), holding_cost=holding_cost,
        ordering_cost=ordering_cost, lost_sales_cost=lost_sales_cost,
        max_order_qty=max_order_qty, n_forecast_weeks=n_forecast_weeks,
        order_smoothing_penalty=order_smoothing_penalty,
        forecast_mode='given',
    )
    obs, _ = env.reset()
    env.inventory = int(final_inventory)
    env.pipeline  = list(final_pipeline)
    env.max_steps = len(future_forecast)
    obs = env._get_obs()

    records = []
    terminated = False
    while not terminated:
        action, _ = model.predict(obs, deterministic=True)
        step_idx = env.current_step
        obs, _, terminated, _, info = env.step(action)
        week_val = future_week_labels[step_idx] if step_idx < len(future_week_labels) else f"F+{step_idx}"
        records.append({'week': week_val, **info})

    return records


def evaluate_model(model, env, week_labels, future_week_labels, lead_time, verbose=True):
    all_week_labels = week_labels + future_week_labels

    def arrival_label(order_step_idx):
        idx = order_step_idx + lead_time
        if idx < len(all_week_labels):
            return str(all_week_labels[idx])
        return f"+{idx - len(all_week_labels) + 1}wk"

    obs, _ = env.reset()
    total_cost = 0
    records = []

    if verbose:
        header = (f"{'Week':<7} | {'Demand':<6} | {'Arrived':<7} | {'Order':<5} | "
                  f"{'Due':<7} | {'Unmet':<5} | {'Inv':<5} | "
                  f"{'Hold':<7} | {'OrdC':<7} | {'LostC':<8} | {'Cost':<9}")
        print(f"\n--- Evaluation on Historical Data --- Lead Time: {lead_time} weeks ---")
        print(header)
        print("-" * len(header))

    terminated = False
    while not terminated:
        action, _states = model.predict(obs, deterministic=True)
        step_idx = env.current_step
        obs, _, terminated, _, info = env.step(action)
        total_cost -= info['reward']
        week_val = week_labels[step_idx] if step_idx < len(week_labels) else f"W{step_idx}"
        due_val = arrival_label(step_idx)
        records.append({'week': week_val, 'due': due_val, **info})
        if verbose:
            print(f"{week_val:<7} | {info['actual_demand']:<6} | {info['arriving_qty']:<7} | "
                  f"{info['order_qty']:<5} | {due_val:<7} | {info['unmet_demand']:<5} | "
                  f"{info['inventory']:<5} | {info['holding_cost_total']:<7.0f} | "
                  f"{info['ordering_cost_total']:<7.0f} | {info['lost_sales_cost_total']:<8.0f} | "
                  f"{-info['reward']:<9.0f}")

    if verbose:
        print("-" * len(header))
        print(f"Total Episode Cost: €{total_cost:,.2f}")
        print("--------------------------------------")

    return records, total_cost, env.inventory, list(env.pipeline), arrival_label


def _auto_calibrate_training_params(config, demand_data, lead_time, initial_inventory, verbose):
    """Derive effective max_order_qty / n_forecast_weeks / initial_inventory from the
    raw config + loaded data. Each guard exists because the raw value, if used as-is,
    would produce a training/eval artifact rather than a real policy trade-off."""
    suggested_qty = suggest_max_order_qty(demand_data)
    peak_demand = int(np.max(demand_data))

    effective_max_order_qty = config.max_order_qty
    if effective_max_order_qty <= 0:
        effective_max_order_qty = suggested_qty
        if verbose:
            print(f"[auto] max_order_qty set to {effective_max_order_qty} "
                  f"(4× peak demand {peak_demand})")
    elif effective_max_order_qty > suggested_qty * 5:
        effective_max_order_qty = suggested_qty
        if verbose:
            print(f"[auto] max_order_qty {config.max_order_qty} >> "
                  f"suggested {suggested_qty} (4× peak demand {peak_demand}); "
                  f"using {effective_max_order_qty}")
    elif effective_max_order_qty < peak_demand:
        effective_max_order_qty = suggested_qty
        if verbose:
            print(f"[auto] max_order_qty {config.max_order_qty} < peak demand {peak_demand}; "
                  f"using {effective_max_order_qty}")

    # The agent must see at least as far ahead as the pipeline delay, otherwise an
    # order placed today can never be informed by the demand it will actually have
    # to cover on arrival.
    effective_n_forecast_weeks = config.n_forecast_weeks
    min_forecast_weeks = lead_time + 1
    if effective_n_forecast_weeks < min_forecast_weeks:
        effective_n_forecast_weeks = min_forecast_weeks
        if verbose:
            print(f"[auto] n_forecast_weeks {config.n_forecast_weeks} < lead_time+1 "
                  f"({min_forecast_weeks}); using {effective_n_forecast_weeks} so the agent "
                  f"can see demand through the full pipeline window")

    # If starting inventory can't cover demand during the pipeline delay, every episode
    # opens with unavoidable stockouts. Those lost-sales spikes dwarf steady-state costs
    # and dominate the training signal before the agent ever reaches the steady-state
    # region it's meant to learn — a training/eval artifact, not a real policy trade-off,
    # so both RL and the base-stock baselines are given the same floor.
    avg_demand = float(np.mean(demand_data)) if len(demand_data) else 0.0
    min_initial_inventory = int(round(avg_demand * (lead_time + 0.4)))
    effective_initial_inventory = initial_inventory
    if effective_initial_inventory < min_initial_inventory:
        effective_initial_inventory = min_initial_inventory
        if verbose:
            print(f"[auto] initial_inventory {initial_inventory} < cold-start guard "
                  f"{min_initial_inventory} (avg_demand×(lead_time+0.4)); using "
                  f"{effective_initial_inventory} so unavoidable startup stockouts don't "
                  f"dominate training")

    return effective_max_order_qty, effective_n_forecast_weeks, effective_initial_inventory


def _cap_n_steps(config, episode_len, verbose):
    """Cap n_steps so the buffer never dwarfs the entire episode count available in
    total_timesteps — at least 10 PPO updates should happen for any useful learning."""
    min_updates = 10
    max_n_steps = max(config.batch_size, config.timesteps // min_updates)
    effective_n_steps = min(config.n_steps, max_n_steps)
    # Round down to nearest multiple of episode_len for clean rollout boundaries
    if episode_len > 0 and effective_n_steps > episode_len:
        effective_n_steps = max(config.batch_size, (effective_n_steps // episode_len) * episode_len)
    if verbose and effective_n_steps != config.n_steps:
        print(f"[auto] n_steps reduced {config.n_steps} -> {effective_n_steps} "
              f"(episode_len={episode_len}, timesteps={config.timesteps}) "
              f"to ensure >={min_updates} PPO updates")
    return effective_n_steps


def _due_label(week_labels, idx):
    return str(week_labels[idx]) if idx < len(week_labels) else f"+{idx - len(week_labels) + 1}wk"


def _project_scenarios(model, scenario_inputs, lead_time, n_forecast_weeks, config,
                        initial_inventory, max_order_qty, verbose):
    """Run future projection for each (label, demand, week_labels) scenario input and
    collect both per-scenario records and the flat list used to average across scenarios."""
    per_scenario_records = {}
    scenario_records_list = []
    for label, demand_arr, wl in scenario_inputs:
        if verbose and len(demand_arr) > 0:
            print(f"\n--- Projection — Scenario {label} ({len(demand_arr)} weeks) "
                  f"--- Lead Time: {lead_time} weeks ---")
        sc_records = run_future_projection(
            model, initial_inventory, [0] * lead_time, demand_arr, wl,
            lead_time=lead_time, n_forecast_weeks=n_forecast_weeks,
            holding_cost=config.holding_cost, ordering_cost=config.ordering_cost,
            lost_sales_cost=config.lost_sales_cost, max_order_qty=max_order_qty,
            order_smoothing_penalty=config.order_smoothing_penalty,
        )
        for i, r in enumerate(sc_records):
            r['due'] = _due_label(wl, i + lead_time)
        if sc_records:
            per_scenario_records[label] = sc_records
            scenario_records_list.append(sc_records)
    return per_scenario_records, scenario_records_list


def run_training_pipeline(config, progress_callback=None, run_dir=None, verbose=True):
    started_at = datetime.now()
    started_at_iso = started_at.isoformat()

    if verbose:
        print(f"--- Inventory Optimization for {config.product} at {config.location} ---")

    # -----------------------------------------------------------------------
    # Data loading: CSV mode vs. legacy Excel mode
    # -----------------------------------------------------------------------
    use_csv = bool(getattr(config, 'csv_path', ''))

    if use_csv:
        csv_scenarios, week_labels = load_csv_scenarios(
            config.csv_path, config.product, config.location,
        )
        lead_time = config.lead_time
        initial_inventory = config.initial_inventory
        demand_arrays = [s['demand'] for s in csv_scenarios]
        if verbose:
            print(f"[csv] Loaded {len(csv_scenarios)} scenarios, "
                  f"{len(week_labels)} weeks each, lead_time={lead_time}, "
                  f"initial_inventory={initial_inventory}")

        # ------------------------------------------------------------------
        # Three-way split. Until this landed, the pipeline trained on every scenario and
        # then reported KPIs on those same scenarios, so every number in runs/, the UI and
        # the Excel export was in-sample.
        #   test  — never seen during training or model selection; the reported KPIs
        #   val   — model selection only (which checkpoint to keep)
        #   train — gradient updates
        # split_seed is deliberately independent of `seed`, so the held-out set is identical
        # across training seeds and seed effects cannot be confused with split effects.
        # test_fraction=0 disables the split for deployment runs that should use all data.
        # ------------------------------------------------------------------
        split_rng = np.random.default_rng(config.split_seed)
        split_perm = [int(i) for i in split_rng.permutation(len(demand_arrays))]
        n_test = int(round(config.test_fraction * len(demand_arrays))) if config.test_fraction > 0 else 0
        n_test = min(n_test, max(len(demand_arrays) - 1, 0))
        test_idx, trainval_idx = split_perm[:n_test], split_perm[n_test:]

        val_rng = np.random.default_rng(config.seed)
        val_perm = [int(i) for i in val_rng.permutation(len(trainval_idx))]
        n_val = int(round(config.validation_fraction * len(trainval_idx)))
        n_val = min(max(n_val, 1), max(len(trainval_idx) - 1, 1)) if len(trainval_idx) > 1 else 0
        val_idx = [trainval_idx[i] for i in val_perm[:n_val]]
        train_idx = [trainval_idx[i] for i in val_perm[n_val:]]

        train_arrays = [np.asarray(demand_arrays[i], dtype=float) for i in train_idx]
        val_arrays = [np.asarray(demand_arrays[i], dtype=float) for i in val_idx]
        test_arrays = [np.asarray(demand_arrays[i], dtype=float) for i in test_idx]

        # Auto-calibration (max_order_qty, cold-start inventory) reads this series. Deriving
        # it from the training side only keeps held-out demand from shaping hyperparameters,
        # which would be a quieter form of the same leak the split exists to remove.
        calib_arrays = [demand_arrays[i] for i in trainval_idx] or demand_arrays
        demand_data = np.array([np.mean(calib_arrays, axis=0)], dtype=float).flatten().astype(int)
        if verbose:
            print(f"[split] {len(train_arrays)} train / {len(val_arrays)} validation / "
                  f"{len(test_arrays)} test scenarios "
                  f"(test_fraction={config.test_fraction}, split_seed={config.split_seed})")
            if not test_arrays:
                print("[split] test_fraction=0 — reported KPIs will be in-sample")
    else:
        # Legacy Excel mode
        all_scenarios = list_scenarios(config.file_path)
        active_scenarios = config.scenarios if config.scenarios else (all_scenarios[:1] or [None])
        first_scenario = active_scenarios[0] if active_scenarios[0] in all_scenarios else None
        (demand_data, forecast_data, lead_time, initial_inventory, week_labels,
         future_forecast, future_week_labels) = load_data(
            config.file_path, config.product, config.location, scenario=first_scenario,
        )

    effective_max_order_qty, effective_n_forecast_weeks, effective_initial_inventory = \
        _auto_calibrate_training_params(config, demand_data, lead_time, initial_inventory, verbose)

    # -----------------------------------------------------------------------
    # Build training environment
    # -----------------------------------------------------------------------
    if use_csv:
        env = SingleEchelonEnv(
            demand_data=train_arrays[0],
            forecast_data=train_arrays[0],
            demand_scenarios=train_arrays,
            lead_time=lead_time,
            initial_inventory=effective_initial_inventory,
            holding_cost=config.holding_cost,
            ordering_cost=config.ordering_cost,
            lost_sales_cost=config.lost_sales_cost,
            max_order_qty=effective_max_order_qty,
            n_forecast_weeks=effective_n_forecast_weeks,
            order_smoothing_penalty=config.order_smoothing_penalty,
            forecast_mode=config.forecast_mode,
            forecast_ewma_alpha=config.forecast_ewma_alpha,
            forecast_noise_sigma=config.forecast_noise_sigma,
        )
    else:
        has_historical_forecast = len(forecast_data) > len(future_forecast)
        training_forecast = forecast_data if has_historical_forecast else demand_data
        env = SingleEchelonEnv(
            demand_data=demand_data,
            forecast_data=training_forecast,
            # 'given' when the Excel file carries a real Forecast sheet — that series is an
            # actual forecast with its own error, so deriving one would discard real data.
            # Without it, training_forecast falls back to demand itself, which is the same
            # perfect-foresight leak the CSV path had, so derive causally in that case.
            forecast_mode='given' if has_historical_forecast else config.forecast_mode,
            forecast_ewma_alpha=config.forecast_ewma_alpha,
            forecast_noise_sigma=config.forecast_noise_sigma,
            lead_time=lead_time,
            initial_inventory=effective_initial_inventory,
            holding_cost=config.holding_cost,
            ordering_cost=config.ordering_cost,
            lost_sales_cost=config.lost_sales_cost,
            max_order_qty=effective_max_order_qty,
            n_forecast_weeks=effective_n_forecast_weeks,
            order_smoothing_penalty=config.order_smoothing_penalty,
        )

    # -----------------------------------------------------------------------
    # Training-horizon trim: orders placed in the last `lead_time` steps of an
    # episode are charged their ordering cost but the episode ends before they
    # arrive, so the agent never sees the inventory/lost-sales benefit. Across
    # many resets this teaches "ordering near the end is pure loss" — an
    # artifact of the finite training episode, not something that holds during
    # deployment (which is a rolling horizon with no such cutoff). Ending
    # training episodes `lead_time` steps early keeps every order the agent
    # takes evaluable within the same episode.
    # -----------------------------------------------------------------------
    if env.max_steps > lead_time:
        env.max_steps -= lead_time

    effective_n_steps = _cap_n_steps(config, env.max_steps, verbose)

    callbacks = []
    if progress_callback:
        callbacks.append(ProgressCallback(config.timesteps, on_progress=progress_callback))

    # -----------------------------------------------------------------------
    # Checkpoint selection: measure real cost on validation scenarios at intervals, keep the
    # cheapest policy, and stop once it stalls. The env mirrors the training env but draws no
    # scenarios of its own (demand_scenarios=None) so evaluate_scenario_costs can drive it.
    # -----------------------------------------------------------------------
    if use_csv:
        checkpoint_scenarios = val_arrays[:config.checkpoint_eval_scenarios]
        checkpoint_prior = float(np.concatenate(train_arrays).mean())
    else:
        # Excel mode has a single demand series, so there is nothing to hold out. Selection
        # still fixes the "last policy is the worst policy" problem, but it is selection on
        # training data — weaker, and called out as such.
        checkpoint_scenarios = [np.asarray(demand_data, dtype=float)]
        checkpoint_prior = None
        if verbose:
            print("[checkpoint] single-series mode: selecting on training data "
                  "(no scenarios available to hold out)")

    checkpoint_env = SingleEchelonEnv(
        demand_data=checkpoint_scenarios[0],
        forecast_data=checkpoint_scenarios[0],
        demand_scenarios=None,
        lead_time=lead_time,
        initial_inventory=effective_initial_inventory,
        holding_cost=config.holding_cost,
        ordering_cost=config.ordering_cost,
        lost_sales_cost=config.lost_sales_cost,
        max_order_qty=effective_max_order_qty,
        n_forecast_weeks=effective_n_forecast_weeks,
        order_smoothing_penalty=config.order_smoothing_penalty,
        forecast_mode=env.forecast_mode,
        forecast_ewma_alpha=config.forecast_ewma_alpha,
        forecast_noise_sigma=config.forecast_noise_sigma,
        forecast_prior=checkpoint_prior,
    )
    if checkpoint_env.max_steps > lead_time:
        checkpoint_env.max_steps -= lead_time

    requested_every = config.checkpoint_every or max(config.timesteps // 20, 500)
    checkpoint_every = align_checkpoint_interval(requested_every, effective_n_steps)
    if verbose and checkpoint_every != requested_every:
        print(f"[auto] checkpoint interval {requested_every:,} -> {checkpoint_every:,} "
              f"(aligned to n_steps={effective_n_steps}; a shorter interval would re-measure "
              f"an unchanged policy and burn early-stopping patience)")
    best_cb = BestCostCallback(
        checkpoint_scenarios, checkpoint_env, checkpoint_every,
        patience=config.early_stopping_patience,
        min_delta_pct=config.checkpoint_min_delta_pct,
        label='val', verbose=1 if verbose else 0,
    )
    callbacks.append(best_cb)

    if verbose:
        print(f"Starting training for {config.timesteps} steps... (seed={config.seed})")
        print(f"[checkpoint] every {checkpoint_every:,} steps on "
              f"{len(checkpoint_scenarios)} scenarios, patience={config.early_stopping_patience}")
    # Seed the env before PPO so the first episode's scenario draw is reproducible too;
    # PPO(seed=...) then covers weight init and action sampling.
    env.reset(seed=int(config.seed))
    env.action_space.seed(int(config.seed))
    model = PPO(
        "MlpPolicy",
        env,
        verbose=config.verbose,
        learning_rate=config.learning_rate,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_range=config.clip_range,
        ent_coef=config.ent_coef,
        n_steps=effective_n_steps,
        batch_size=config.batch_size,
        seed=int(config.seed),
    )
    model.learn(total_timesteps=config.timesteps, callback=callbacks or None)

    # Discard the final policy in favour of the cheapest checkpoint. Without this the run
    # keeps whatever training happened to end on, which on this problem is reliably worse.
    restored = best_cb.restore_best(model)
    if verbose:
        print("Training complete.")
        if restored:
            final_cost = best_cb.checkpoints[-1][1] if best_cb.checkpoints else float('nan')
            saved_pct = ((final_cost - best_cb.best_cost) / final_cost * 100.0
                         if final_cost and np.isfinite(final_cost) else float('nan'))
            print(f"[checkpoint] restored best policy: {best_cb.best_cost:,.0f} EUR at "
                  f"{best_cb.best_timesteps:,} steps "
                  f"(last checkpoint {final_cost:,.0f} EUR, {saved_pct:+.1f} %)")
            if best_cb.stopped_early:
                print(f"[checkpoint] stopped early after {best_cb.num_timesteps:,} of "
                      f"{config.timesteps:,} steps")
        else:
            print("[checkpoint] no checkpoint recorded — keeping the final policy")

    # -----------------------------------------------------------------------
    # Future projection: run each scenario individually, then average
    # -----------------------------------------------------------------------
    def _project(inputs, tag):
        """Roll the policy over one scenario set and average into a single record series."""
        per_scenario, records_list = _project_scenarios(
            model, inputs, lead_time, effective_n_forecast_weeks, config,
            effective_initial_inventory, effective_max_order_qty, verbose,
        )
        if len(records_list) > 1:
            averaged = _average_records(records_list)
            if verbose:
                print(f"\n[scenarios] Averaged {tag} results across {len(records_list)} scenarios")
        elif records_list:
            averaged = records_list[0]
        else:
            averaged = []
        return per_scenario, averaged

    train_records, train_kpis = [], {}
    if use_csv:
        # Headline records come from the held-out scenarios; the training set is projected
        # separately so the in-sample/held-out difference stays visible in the run record
        # rather than being collapsed into one number.
        if test_idx:
            test_inputs = [(csv_scenarios[i]['id'], csv_scenarios[i]['demand'], week_labels)
                           for i in test_idx]
            train_inputs = [(csv_scenarios[i]['id'], csv_scenarios[i]['demand'], week_labels)
                            for i in train_idx]
        else:
            test_inputs = [(sc['id'], sc['demand'], week_labels) for sc in csv_scenarios]
            train_inputs = []
        per_scenario_records, records = _project(test_inputs, 'held-out')
        if train_inputs:
            _, train_records = _project(train_inputs, 'training')
            train_kpis = compute_kpis(train_records) if train_records else {}
    else:
        scenario_inputs = []
        for sc in active_scenarios:
            sc_key = sc if sc in all_scenarios else None
            _, _, _, _, _, sc_future_forecast, sc_future_week_labels = load_data(
                config.file_path, config.product, config.location, scenario=sc_key,
            )
            scenario_inputs.append((sc_key or 'default', sc_future_forecast, sc_future_week_labels))
        per_scenario_records, records = _project(scenario_inputs, 'scenario')

    split_info = ({'n_train': len(train_arrays), 'n_validation': len(val_arrays),
                   'n_test': len(test_arrays), 'test_fraction': config.test_fraction,
                   'split_seed': config.split_seed,
                   'kpis_are_held_out': bool(test_arrays)} if use_csv else
                  {'n_train': 0, 'n_validation': 0, 'n_test': 0, 'kpis_are_held_out': False})

    total_cost = float(sum(-r['reward'] for r in records))
    train_total_cost = float(sum(-r['reward'] for r in train_records)) if train_records else float('nan')
    if verbose and train_records:
        gap_pct = ((total_cost - train_total_cost) / train_total_cost * 100.0
                   if train_total_cost else float('nan'))
        print(f"\n[split] training cost {train_total_cost:,.0f} EUR | "
              f"held-out cost {total_cost:,.0f} EUR | gap {gap_pct:+.2f} %")
        print("[split] reported KPIs below are the held-out numbers")
    future_records = []

    # -----------------------------------------------------------------------
    # Base-stock baselines
    # -----------------------------------------------------------------------
    if use_csv:
        # Baselines are scored on the same scenarios as the agent's headline KPIs, so the
        # comparison is like-for-like. With the split off, both fall back to all scenarios.
        baseline_scenarios = test_arrays if test_arrays else [
            np.asarray(d, dtype=float) for d in demand_arrays]
        bs_results = compute_base_stock_baselines(
            config, demand_data, lead_time, effective_initial_inventory,
            scenario_demands=baseline_scenarios, week_labels=list(week_labels),
            max_order_qty=effective_max_order_qty,
        )
    else:
        bs_results = compute_base_stock_baselines(
            config, demand_data, lead_time, effective_initial_inventory,
            active_scenarios=active_scenarios, all_scenarios=all_scenarios,
            max_order_qty=effective_max_order_qty,
        )

    if verbose and bs_results:
        avg_demand = float(np.mean(demand_data))
        print(f"\n--- Base Stock Baselines (avg demand={avg_demand:.1f}) ---")
        for b in bs_results:
            kpi = b['kpis']
            print(f"  S={b['S']} ({b['variant']}): Cost €{kpi['Total Cost (€)']:,.2f}, "
                  f"Service Level {kpi['Service Level (%)']:.1f}%")

    if verbose and records:
        fut_header = (f"{'Week':<7} | {'Forecast':<8} | {'Arrived':<7} | {'Order':<5} | "
                      f"{'Due':<7} | {'Inv':<5} | {'Hold':<7} | {'OrdC':<7} | {'LostC':<8}")
        print(fut_header)
        print("-" * len(fut_header))
        for r in records:
            print(f"{r['week']:<7} | {r['actual_demand']:<8} | {r['arriving_qty']:<7} | "
                  f"{r['order_qty']:<5} | {r.get('due', ''):<7} | {r['inventory']:<5} | "
                  f"{r['holding_cost_total']:<7.0f} | {r['ordering_cost_total']:<7.0f} | "
                  f"{r['lost_sales_cost_total']:<8.0f}")
        print("-" * len(fut_header))

    finished_at = datetime.now()
    finished_at_iso = finished_at.isoformat()
    duration_seconds = (finished_at - started_at).total_seconds()

    if run_dir is None:
        run_dir = make_run_dir(config.product)

    hist_demand_list = demand_data.tolist()
    hist_week_labels_list = [str(w) for w in week_labels]

    save_run_artifacts(
        run_dir, config, model, records, future_records,
        config.product, config.location, total_cost, lead_time,
        started_at_iso, finished_at_iso, duration_seconds,
        hist_demand=hist_demand_list, hist_week_labels=hist_week_labels_list,
        base_stock_results_data=bs_results,
        per_scenario_records=per_scenario_records,
        split=split_info,
    )

    # Validation cost curve alongside the run's other artifacts, so a reviewer can see where
    # the kept policy sat relative to where training ended.
    if best_cb.checkpoints:
        with open(Path(run_dir) / 'checkpoints.csv', 'w', encoding='utf-8') as f:
            f.write('timesteps,val_cost,is_best\n')
            for ts, cost in best_cb.checkpoints:
                f.write(f'{ts},{cost:.2f},{1 if ts == best_cb.best_timesteps else 0}\n')

    kpis = compute_kpis(records)
    return RunResult(
        config=config,
        records=records,
        future_records=future_records,
        product=config.product,
        location=config.location,
        lead_time=lead_time,
        total_cost=total_cost,
        service_level=kpis['service_level'],
        total_ordered=kpis['total_ordered'],
        avg_inventory=kpis['avg_inventory'],
        run_dir=Path(run_dir),
        started_at=started_at_iso,
        finished_at=finished_at_iso,
        duration_seconds=duration_seconds,
        hist_demand=hist_demand_list,
        hist_week_labels=hist_week_labels_list,
        base_stock_results=bs_results,
        model=model,
        per_scenario_records=per_scenario_records,
        checkpoints=list(best_cb.checkpoints),
        best_timesteps=best_cb.best_timesteps,
        best_val_cost=best_cb.best_cost,
        stopped_early=best_cb.stopped_early,
        train_records=train_records,
        train_kpis=train_kpis,
        train_total_cost=train_total_cost,
        split=split_info,
    )


# =============================================================================
# 7. Plotting & Export Utilities
# =============================================================================
def export_to_excel(records, future_records, product, location, total_cost, out_path='results.xlsx',
                    hist_demand=None, hist_week_labels=None, base_stock_results=None,
                    split=None):
    base_stock_results = base_stock_results or []

    hist_rows = [{
        'Week':                r['week'],
        'Due Week':            r.get('due', ''),
        'Forecast Demand':     r['actual_demand'],
        'Arrived Qty':         r['arriving_qty'],
        'Order Qty':           r['order_qty'],
        'Unmet Demand':        r['unmet_demand'],
        'Inventory (End)':     r['inventory'],
        'Holding Cost (€)':    r['holding_cost_total'],
        'Ordering Cost (€)':   r['ordering_cost_total'],
        'Lost Sales Cost (€)': r['lost_sales_cost_total'],
        'Total Cost (€)':      -r['reward'],
    } for r in records]

    fut_rows = [{
        'Week':                r['week'],
        'Due Week':            r.get('due', ''),
        'Forecast Demand':     r['actual_demand'],
        'Arrived Qty':         r['arriving_qty'],
        'Order Qty':           r['order_qty'],
        'Inventory (End)':     r['inventory'],
        'Holding Cost (€)':    r['holding_cost_total'],
        'Ordering Cost (€)':   r['ordering_cost_total'],
        'Lost Sales Cost (€)': r['lost_sales_cost_total'],
        'Total Cost (€)':      -r['reward'],
    } for r in future_records]

    ppo_kpis = _policy_kpis(records)
    summary_rows = [
        {'Metric': 'Product',               'Value': product},
        {'Metric': 'Location',              'Value': location},
        {'Metric': 'Total Cost (€)',         'Value': round(total_cost, 2)},
        {'Metric': 'Service Level (%)',      'Value': round(ppo_kpis['Service Level (%)'], 2)},
        {'Metric': 'Total Ordered (units)',  'Value': ppo_kpis['Total Ordered']},
        {'Metric': 'Avg Inventory (units)',  'Value': round(ppo_kpis['Avg Inventory'], 2)},
        {'Metric': 'Forecast Weeks',          'Value': len(records)},
    ]
    # State plainly what the numbers above were measured on — a spreadsheet detached from
    # the run directory would otherwise carry no trace of the train/test split.
    if split and split.get('kpis_are_held_out'):
        summary_rows.append({'Metric': 'KPI Scope',
                             'Value': f"Held-out ({split.get('n_test')} test scenarios, "
                                      "never trained on)"})
    else:
        summary_rows.append({'Metric': 'KPI Scope',
                             'Value': 'In-sample (measured on training scenarios)'})

    comp_rows = [{'Policy': 'PPO Agent', **ppo_kpis}]
    for b in base_stock_results:
        label = b.get('label', BS_VARIANT_LABELS.get(b['variant'], b['variant']))
        policy_name = f"{label} (S={b['S']})" if b.get('S') is not None else label
        if b.get('theoretical'):
            policy_name += ' [theoretical]'
        comp_rows.append({'Policy': policy_name, **b['kpis']})

    with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
        pd.DataFrame(summary_rows).to_excel(writer, sheet_name='Summary', index=False)
        if len(comp_rows) > 1:
            pd.DataFrame(comp_rows).to_excel(writer, sheet_name='Policy Comparison', index=False)
        if hist_demand is not None and len(hist_demand) > 0:
            hist_labels = hist_week_labels if hist_week_labels else list(range(len(hist_demand)))
            pd.DataFrame({'Week': hist_labels, 'Actual Demand': hist_demand}).to_excel(
                writer, sheet_name='Historical Demand', index=False)
        pd.DataFrame(hist_rows).to_excel(writer, sheet_name='Inventory Plan (PPO)', index=False)
        if fut_rows:
            pd.DataFrame(fut_rows).to_excel(writer, sheet_name='Future Projection', index=False)
        for b in base_stock_results:
            bs_rows = [{
                'Week':                r['week'],
                'Demand':              r['actual_demand'],
                'Arrived Qty':         r['arriving_qty'],
                'Order Qty':           r['order_qty'],
                'Unmet Demand':        r['unmet_demand'],
                'Inventory (End)':     r['inventory'],
                'Holding Cost (€)':    r['holding_cost_total'],
                'Ordering Cost (€)':   r['ordering_cost_total'],
                'Lost Sales Cost (€)': r['lost_sales_cost_total'],
                'Total Cost (€)':      -r['reward'],
            } for r in b['records']]
            sheet_name = f"BS {b['variant']} S={b['S']}" if b.get('S') is not None else f"BS {b['variant']}"
            pd.DataFrame(bs_rows).to_excel(writer, sheet_name=sheet_name[:31], index=False)

    print(f"Results exported to {out_path}")


def save_run_artifacts(run_dir, config, model, records, future_records, product, location,
                       total_cost, lead_time, started_at, finished_at, duration_seconds,
                       hist_demand=None, hist_week_labels=None, base_stock_results_data=None,
                       per_scenario_records=None, split=None):

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    hist_demand = list(hist_demand) if hist_demand is not None else []
    hist_week_labels = [str(w) for w in hist_week_labels] if hist_week_labels is not None else []
    base_stock_results_data = base_stock_results_data or []
    per_scenario_records = per_scenario_records or {}

    kpis = compute_kpis(records)
    config_payload = {
        **asdict(config),
        'lead_time': lead_time,
        'started_at': started_at,
        'finished_at': finished_at,
        'duration_seconds': duration_seconds,
        'total_cost': round(total_cost, 2),
        'service_level': round(kpis['service_level'], 2),
        'total_ordered': kpis['total_ordered'],
        'avg_inventory': round(kpis['avg_inventory'], 2),
        'forecast_weeks': len(records),
        # Records whether the KPIs above are held-out or in-sample. Runs saved before the
        # split existed carry no 'split' key at all, and readers treat that as in-sample.
        'split': split or {},
    }
    with open(run_dir / 'config.json', 'w', encoding='utf-8') as f:
        json.dump(config_payload, f, indent=2, default=_json_default)

    model.save(str(run_dir / 'model'))

    export_to_excel(
        records, future_records, product, location, total_cost,
        out_path=str(run_dir / 'results.xlsx'),
        hist_demand=hist_demand, hist_week_labels=hist_week_labels,
        base_stock_results=base_stock_results_data,
        split=split,
    )
    visualize_results(
        records, product, location, future_records=future_records,
        out_path=str(run_dir / 'results.png'), show=False,
        base_stock_results=base_stock_results_data,
    )

    records_payload = {
        'product': product,
        'location': location,
        'lead_time': lead_time,
        'records': _serialize_records(records),
        'future_records': _serialize_records(future_records),
        'hist_demand': [int(v) for v in hist_demand],
        'hist_week_labels': hist_week_labels,
        'kpis': {
            'total_cost': total_cost,
            'service_level': kpis['service_level'],
            'total_ordered': kpis['total_ordered'],
            'avg_inventory': kpis['avg_inventory'],
            'forecast_weeks': len(records),
        },
        'base_stock_results': _serialize_base_stock_results(base_stock_results_data),
        'split': split or {},
    }
    if per_scenario_records:
        records_payload['per_scenario_records'] = {
            sc: _serialize_records(recs) for sc, recs in per_scenario_records.items()
        }
    with open(run_dir / 'records.json', 'w', encoding='utf-8') as f:
        json.dump(records_payload, f, indent=2, default=_json_default)

    print(f"Run artifacts saved to {run_dir}")


def _iter_baselines_with_style(base_stock_results):
    """Yield (baseline_dict, color, label, linestyle, alpha) for each baseline, cycling
    the color palette (never silently truncating) and giving theoretical entries (e.g.
    the perfect-foresight oracle) a dotted, muted, clearly-flagged style."""
    for i, b in enumerate(base_stock_results):
        color = BS_COLORS[i % len(BS_COLORS)]
        label = b.get('label', BS_VARIANT_LABELS.get(b['variant'], b['variant']))
        if b.get('theoretical'):
            label = f'⌐ {label} (theoretical)'
            linestyle, alpha = ':', 0.55
        else:
            linestyle, alpha = '--', 0.85
        yield b, color, label, linestyle, alpha


def visualize_results(records, product, location, future_records=None, out_path='results.png',
                      show=True, base_stock_results=None):
    future_records = future_records or []
    base_stock_results = base_stock_results or []

    all_agent = records + future_records

    def col(key):
        return [r[key] for r in all_agent]

    demand_agent            = np.array(col('actual_demand'),           dtype=float)
    orders                  = np.array(col('order_qty'),               dtype=float)
    inventory               = np.array(col('inventory'),               dtype=float)
    inventory_after_arrival = np.array(col('inventory_after_arrival'), dtype=float)
    unmet                   = np.array(col('unmet_demand'),            dtype=float)
    hold_c = np.array(col('holding_cost_total'),    dtype=float)
    ord_c  = np.array(col('ordering_cost_total'),   dtype=float)
    lost_c = np.array(col('lost_sales_cost_total'), dtype=float)
    rewards  = np.array(col('reward'), dtype=float)
    cum_cost = np.cumsum(-rewards)

    n_hist = len(records)
    weeks  = [r['week'] for r in all_agent]
    x      = list(range(len(weeks)))
    x_hist = list(range(n_hist))
    x_fut  = list(range(n_hist, len(all_agent)))
    total_cost    = float(-rewards[:n_hist].sum())
    service_level = 100.0 * (1 - unmet[:n_hist].sum() / max(demand_agent[:n_hist].sum(), 1))
    total_ordered = int(orders[:n_hist].sum())
    avg_inventory = float(inventory[:n_hist].mean()) if n_hist else 0.0

    _dpi, fig_w, fig_h = 100, 20, 12

    theme = _load_chart_theme()
    BG = theme['BG']
    PANEL = theme['PANEL']
    GRID = theme['GRID']
    TEXT = theme['TEXT']
    MUTED = theme['MUTED']
    C_INV = theme['C_INV']
    C_DEM = theme['C_DEM']
    C_UNM = theme['C_UNM']
    C_ORD = theme['C_ORD']
    C_HLD = theme['C_HLD']
    C_ORC = theme['C_ORC']
    C_LST = theme['C_LST']
    C_HOR = theme['C_HOR']
    FUT_SHADE = theme['FUT_SHADE']
    font_family = theme['FONT_FAMILY']

    plt.rcParams.update({
        'font.family':       'sans-serif',
        'font.sans-serif':   ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
        'font.size':         10,
        'axes.facecolor':    PANEL,
        'axes.edgecolor':    GRID,
        'axes.labelcolor':   MUTED,
        'axes.titlecolor':   TEXT,
        'axes.titlesize':    10.5,
        'axes.titleweight':  'semibold',
        'axes.titlepad':     8,
        'axes.spines.top':   False,
        'axes.spines.right': False,
        'axes.spines.left':  True,
        'axes.spines.bottom':True,
        'axes.grid':         True,
        'axes.grid.axis':    'y',
        'grid.color':        GRID,
        'grid.linewidth':    0.8,
        'grid.linestyle':    '-',
        'xtick.color':       MUTED,
        'ytick.color':       MUTED,
        'xtick.labelsize':   8,
        'ytick.labelsize':   8,
        'legend.frameon':    True,
        'legend.framealpha': 0.92,
        'legend.edgecolor':  GRID,
        'legend.fontsize':   8,
    })

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor=BG, dpi=_dpi)
    gs  = fig.add_gridspec(
        5, 1,
        height_ratios=[0.20, 1.35, 0.85, 0.85, 0.85],
        hspace=0.55,
        left=0.07, right=0.97, top=0.93, bottom=0.08,
    )

    title_suffix = '  ·  vs Base Stock' if base_stock_results else ''
    fig.text(0.5, 0.968, f'PPO Inventory Policy{title_suffix}  ·  {product}',
             ha='center', va='top', fontsize=14, fontweight='bold', color=TEXT)
    fig.text(0.5, 0.948, location,
             ha='center', va='top', fontsize=9, color=MUTED)

    ax_kpi = fig.add_subplot(gs[0])
    ax_kpi.set_facecolor(BG)
    for sp in ax_kpi.spines.values(): sp.set_visible(False)
    ax_kpi.set_xticks([]); ax_kpi.set_yticks([])

    n_planning_weeks = n_hist
    kpis = [
        ('Total Cost',       f'€{total_cost:,.0f}'),
        ('Service Level',    f'{service_level:.1f}%'),
        ('Total Ordered',    f'{total_ordered:,} units'),
        ('Avg Inventory',    f'{avg_inventory:,.0f} units'),
        ('Planning Weeks',   str(n_planning_weeks)),
    ]
    for i, (label, value) in enumerate(kpis):
        cx = (i + 0.5) / len(kpis)
        ax_kpi.text(cx, 0.78, value, transform=ax_kpi.transAxes,
                    ha='center', va='center', fontsize=12, fontweight='bold', color=TEXT)
        ax_kpi.text(cx, 0.18, label, transform=ax_kpi.transAxes,
                    ha='center', va='center', fontsize=7.5, color=MUTED, style='italic')

    ax0 = fig.add_subplot(gs[1])
    ax1 = fig.add_subplot(gs[2], sharex=ax0)
    ax2 = fig.add_subplot(gs[3], sharex=ax0)
    ax3 = fig.add_subplot(gs[4], sharex=ax0)
    plt.setp([ax0.get_xticklabels(), ax1.get_xticklabels(),
              ax2.get_xticklabels()], visible=False)

    fmt_k = mticker.FuncFormatter(lambda v, _: f'{int(v):,}')
    fmt_e = mticker.FuncFormatter(lambda v, _: f'€{int(v):,}')

    def shade_future(ax):
        if x_fut:
            ax.axvspan(n_hist - 0.5, x_fut[-1] + 0.5,
                       alpha=0.07, color=FUT_SHADE, zorder=0)
            ax.axvline(n_hist - 0.5, color=C_HOR, linewidth=1.2,
                       linestyle='--', alpha=0.85, zorder=1, label='Forecast horizon')

    # ── Panel 1: Inventory & Demand ───────────────────────────────────────────
    ax = ax0
    shade_future(ax)
    ax.bar(x_hist, demand_agent[:n_hist], color=C_DEM, alpha=0.28, zorder=2, label='Actual demand')
    ax.bar(x_hist, unmet[:n_hist],  color=C_UNM, alpha=0.85, zorder=3, label='Unmet demand')
    if x_fut:
        ax.bar(x_fut, demand_agent[n_hist:], color=C_DEM, alpha=0.18,
               hatch='//', zorder=2, label='Forecast demand')
    ax.fill_between(x, inventory_after_arrival, alpha=0.15, color=C_INV, zorder=4)
    ax.plot(x, inventory_after_arrival, color=C_INV, linewidth=2.2, zorder=5,
            label='PPO inventory')
    for b, color, label, ls, alpha in _iter_baselines_with_style(base_stock_results):
        bs_inv = np.array([r['inventory_after_arrival'] for r in b['records']], dtype=float)
        ax.plot(x_hist, bs_inv, color=color, linewidth=1.5, linestyle=ls,
                alpha=alpha, zorder=6, label=label)
    ax.set_ylabel('Units')
    ax.set_title('Inventory Level vs Demand')
    ax.legend(loc='upper right', ncol=max(1, 3 + len(base_stock_results)))
    ax.yaxis.set_major_formatter(fmt_k)

    # ── Panel 2: Order Quantities ─────────────────────────────────────────────
    ax = ax1
    shade_future(ax)
    ax.bar(x_hist, orders[:n_hist], color=C_ORD, alpha=0.85, label='Order qty (PPO)')
    if x_fut:
        ax.bar(x_fut, orders[n_hist:], color=C_ORD, alpha=0.35,
               hatch='//', label='Projected order qty')
    ax.set_ylabel('Units ordered')
    ax.set_title('Weekly Order Quantities (PPO)')
    ax.legend(loc='upper right', ncol=1)
    ax.yaxis.set_major_formatter(fmt_k)

    # ── Panel 3: Cost Breakdown ───────────────────────────────────────────────
    ax = ax2
    shade_future(ax)
    bh = hold_c[:n_hist]
    bo = hold_c[:n_hist] + ord_c[:n_hist]
    ax.bar(x_hist, hold_c[:n_hist], color=C_HLD, alpha=0.90, label='Holding')
    ax.bar(x_hist, ord_c[:n_hist],  color=C_ORC, alpha=0.90, bottom=bh,  label='Ordering')
    ax.bar(x_hist, lost_c[:n_hist], color=C_LST, alpha=0.90, bottom=bo,  label='Lost sales')
    if x_fut:
        bf  = hold_c[n_hist:]
        bof = hold_c[n_hist:] + ord_c[n_hist:]
        ax.bar(x_fut, hold_c[n_hist:], color=C_HLD, alpha=0.35, hatch='//')
        ax.bar(x_fut, ord_c[n_hist:],  color=C_ORC, alpha=0.35, hatch='//', bottom=bf)
        ax.bar(x_fut, lost_c[n_hist:], color=C_LST, alpha=0.35, hatch='//', bottom=bof)
    ax.set_ylabel('Cost (€)')
    ax.set_title('Weekly Cost Breakdown (PPO)')
    ax.legend(loc='upper right', ncol=3)
    ax.yaxis.set_major_formatter(fmt_e)

    # ── Panel 4: Cumulative Cost ──────────────────────────────────────────────
    ax = ax3
    shade_future(ax)
    ax.fill_between(x[:n_hist], cum_cost[:n_hist], alpha=0.12, color=C_LST)
    ax.plot(x[:n_hist], cum_cost[:n_hist], color=C_LST, linewidth=2.2, label='PPO')
    if x_fut:
        jx = x[n_hist - 1:]; jy = cum_cost[n_hist - 1:]
        ax.fill_between(jx, jy, alpha=0.06, color=C_LST)
        ax.plot(jx, jy, color=C_LST, linewidth=2.2, linestyle='--', alpha=0.55,
                label='PPO (projected)')
    for b, color, label, ls, alpha in _iter_baselines_with_style(base_stock_results):
        bs_cum = np.cumsum([-r['reward'] for r in b['records']])
        ax.plot(x_hist, bs_cum, color=color, linewidth=1.5, linestyle=ls,
                alpha=alpha, zorder=4, label=label)
    ax.set_ylabel('Cumulative cost (€)')
    ax.set_title('Cumulative Cost (Planning Period)')
    ax.legend(loc='upper left', ncol=1 + len(base_stock_results))
    ax.yaxis.set_major_formatter(fmt_e)

    tick_step = max(1, len(weeks) // 24)
    ax3.set_xticks(x[::tick_step])
    ax3.set_xticklabels([str(w) for w in weeks[::tick_step]],
                        rotation=40, ha='right', fontsize=7.5)
    ax3.set_xlabel('Week', color=MUTED)
    ax3.set_xlim(-0.5, len(weeks) - 0.5)

    fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor=BG)
    print(f"\nVisualization saved to {out_path}")

    if show:
        try:
            plt.get_current_fig_manager().window.state('zoomed')   # TkAgg / Windows
        except Exception:
            try:
                plt.get_current_fig_manager().window.showMaximized()  # Qt backends
            except Exception:
                pass
        plt.show()
    else:
        plt.close(fig)


# =============================================================================
# 8. CLI / Entrypoint
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description='Inventory Optimization using PPO')
    parser.add_argument('--csv-path',   type=str, default='',
                        help='Path to generated-scenario CSV file (new mode)')
    parser.add_argument('--file-path',  type=str, default=DEFAULT_FILE_PATH,
                        help='Path to the Excel data file (legacy mode, used when --csv-path is empty)')
    parser.add_argument('--product',    type=str, default='Ice Cream Strawberry Flavor',
                        help='Name of the product')
    parser.add_argument('--location',   type=str, default='Logistics Hub Lissabon',
                        help='Location of the warehouse')
    parser.add_argument('--timesteps',  type=int, default=10000,
                        help='Number of training timesteps')
    parser.add_argument('--lead-time',  type=int, default=2,
                        help='Lead time in weeks (required in CSV mode)')
    parser.add_argument('--initial-inventory', type=int, default=0,
                        help='Initial inventory level (required in CSV mode)')
    parser.add_argument('--seed', type=int, default=TrainingConfig.seed,
                        help='Random seed — same seed + same config reproduces a run exactly')
    args = parser.parse_args()

    config = TrainingConfig(
        csv_path=args.csv_path,
        file_path=args.file_path,
        product=args.product,
        location=args.location,
        lead_time=args.lead_time,
        initial_inventory=args.initial_inventory,
        timesteps=args.timesteps,
        seed=args.seed,
        verbose=1,
    )
    try:
        result = run_training_pipeline(config)
        visualize_results(
            result.records, result.product, result.location,
            future_records=result.future_records, show=True,
            base_stock_results=result.base_stock_results,
        )
    except Exception as e:
        print(f"Error: {e}")
        return


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
