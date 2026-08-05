"""Overfitting / underfitting test for the PPO inventory agent.

Trains on a held-out split of the demand scenarios and tracks cost on *seen* and
*unseen* scenarios throughout training, so both failure modes are separable:

    train cost falls, test cost rises    -> overfitting
    both plateau well above the baseline -> underfitting
    both fall together and converge      -> healthy fit

Runs **5 seeds by default**. A single run is not evidence here: total cost varies by tens
of percent between seeds, which is larger than most effects worth measuring. The verdict
is therefore formed across seeds — each seed contributes one paired train/test gap, and
the mean gap is tested against the spread *between* seeds.

Run standalone:

    python FittingTest.py                          # full test, 5 seeds x 5,000,000 steps
    python FittingTest.py --timesteps 200000       # quick smoke test (still 5 seeds)
    python FittingTest.py --seeds 42               # single seed (not recommended)
    python FittingTest.py --help                   # all options

Evaluation reuses the project's own ``SingleEchelonEnv`` rather than reimplementing the
rollout, so the numbers are directly comparable to ``run_training_pipeline`` results, and
costs are read from ``info`` (real economic cost) — never the shaped training reward.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inventory_ppo import (  # noqa: E402
    DEFAULT_CSV_PATH,
    FORECAST_MODES,
    FORECAST_MODES_WITH_LOOKAHEAD,
    BestCostCallback,
    SingleEchelonEnv,
    TrainingConfig,
    _service_level_S,
    _simulate_policy,
    align_checkpoint_interval,
    compute_base_stock_baselines,
    evaluate_scenario_costs,
    load_csv_scenarios,
)

# --------------------------------------------------------------------------------------
# Defaults — taken from TrainingConfig so the test measures the configuration the pipeline
# actually runs. These used to be hardcoded and had drifted: order_smoothing_penalty sat at
# 0 while the pipeline used 50, and gamma / gae_lambda / clip_range / ent_coef were never
# passed to PPO at all, so the test silently ran on stable-baselines3 defaults instead of
# the project's tuned values. Anything genuinely test-specific is spelled out below.
# --------------------------------------------------------------------------------------
_CFG = TrainingConfig()

D_PRODUCT = _CFG.product
D_LOCATION = _CFG.location
D_LEARNING_RATE = _CFG.learning_rate      # UI shows this as 0.00050
D_LEAD_TIME = _CFG.lead_time
D_HOLDING_COST = float(_CFG.holding_cost)
D_ORDERING_COST = float(_CFG.ordering_cost)
D_LOST_SALES_COST = float(_CFG.lost_sales_cost)
D_N_FORECAST_WEEKS = _CFG.n_forecast_weeks
D_INITIAL_INVENTORY = _CFG.initial_inventory  # raised by the cold-start guard, as the pipeline does
D_ORDER_SMOOTHING = _CFG.order_smoothing_penalty
D_N_STEPS = _CFG.n_steps
D_BATCH_SIZE = _CFG.batch_size
D_GAMMA = _CFG.gamma
D_GAE_LAMBDA = _CFG.gae_lambda
D_CLIP_RANGE = _CFG.clip_range
D_ENT_COEF = _CFG.ent_coef
D_FORECAST_MODE = _CFG.forecast_mode
D_FORECAST_EWMA_ALPHA = _CFG.forecast_ewma_alpha
D_FORECAST_NOISE_SIGMA = _CFG.forecast_noise_sigma
D_VALIDATION_FRACTION = _CFG.validation_fraction
D_CHECKPOINT_EVAL_SCENARIOS = _CFG.checkpoint_eval_scenarios
D_EARLY_STOPPING_PATIENCE = _CFG.early_stopping_patience

# Test-specific: the pipeline default of 10,000 steps is far too short to diagnose a fit.
D_TIMESTEPS = 5_000_000
# The pipeline derives this from the data (4x peak demand); pinned here so the split and the
# baselines see one fixed cap. Verified to equal suggest_max_order_qty() for this product.
D_MAX_ORDER_QTY = 216

# Five seeds is the minimum that makes a median meaningful and gives a usable estimate of
# the between-seed spread. 42 first so the headline run matches the project default.
D_SEEDS = [42, 1, 7, 123, 2024]

# 80/20 is the standard split for a single train/test estimate: enough held-out scenarios
# for a tight standard error, without starving training. Scenarios are i.i.d. draws from
# one demand distribution, so a plain random split is appropriate — no stratification needed.
D_TEST_FRACTION = 0.20
# Deliberately independent of the training seeds: the held-out set must stay identical
# across seeds, otherwise seed effects and split effects are confounded.
D_SPLIT_SEED = 7
D_EVAL_EVERY = 250_000       # learning-curve checkpoint interval (in timesteps)
D_EVAL_SAMPLE = 150          # scenarios per side at each checkpoint (final eval uses more)
D_FINAL_SAMPLE = 555         # scenarios per side for the final measurement

UNDERFIT_THRESHOLD_PCT = 10.0   # % above the best realizable baseline

# --- Overfitting criterion -------------------------------------------------------------
# A pure significance test ("is the mean gap distinguishable from zero across seeds?") is
# not enough here. With five seeds whose gaps are highly consistent, the between-seed SE
# collapses to a few hundred EUR, so *any* systematic offset — including one produced by
# the split rather than by training — clears 2 SE and reads as overfitting. The earlier
# 5M-step run tripped exactly that way on a 0.37 % gap.
#
# Two extra conditions close it:
#   * the gap must beat what a *fixed, non-learning* policy shows on the same two subsets
#     (the null model — see null_model_gap), which is the gap the split itself produces;
#   * the gap must exceed an absolute floor, so economically irrelevant effects never
#     become a finding.
# The gap's trend over training is reported alongside: overfitting grows with training, so
# a flat gap is the strongest single indicator that the effect is not caused by learning.
OVERFIT_MIN_PCT = 2.0          # absolute floor for the median gap
OVERFIT_NULL_MARGIN_PCT = 1.0  # how far the gap must exceed the null model's gap

# --- Stress holdout (Fix 6, option B) --------------------------------------------------
# The scenario split can't measure real generalization: all 2,778 scenarios are i.i.d.
# draws from one generator, so held-out scenarios are statistically identical to training
# ones. These transforms create the distribution shift the split lacks. Each is a
# deterministic function of a held-out scenario — no new data, no extra RNG — answering
# "what happens to the trained policy when demand behaves differently than history?"
# The agent and the base-stock reference face the shift equally blind: neither is
# recalibrated on the stressed series.
STRESS_TRANSFORMS = {
    'level_up_30': ('demand surge +30 %', lambda x: x * 1.3),
    'level_down_30': ('demand slump -30 %', lambda x: x * 0.7),
    'vol_up_50': ('volatility +50 % around the scenario mean',
                  lambda x: np.clip(x.mean() + (x - x.mean()) * 1.5, 0.0, None)),
}


def build_stress_sets(scenarios):
    """Apply every stress transform to a scenario list. Inputs are not mutated."""
    return {name: [fn(np.asarray(s, dtype=float)) for s in scenarios]
            for name, (_, fn) in STRESS_TRANSFORMS.items()}


@dataclass
class FitResult:
    """One measurement of seen vs unseen cost."""
    timesteps: int
    train_mean: float
    train_std: float
    test_mean: float
    test_std: float
    n_train: int
    n_test: int
    seed: int | None = None

    @property
    def gap_abs(self) -> float:
        return self.test_mean - self.train_mean

    @property
    def gap_pct(self) -> float:
        return self.gap_abs / self.train_mean * 100.0 if self.train_mean else 0.0

    @property
    def standard_error(self) -> float:
        """Scenario-sampling error within this one run."""
        return float(np.sqrt(self.train_std ** 2 / max(self.n_train, 1)
                             + self.test_std ** 2 / max(self.n_test, 1)))


@dataclass
class SeedRun:
    seed: int
    final: FitResult
    curve: list[FitResult] = field(default_factory=list)
    seconds: float = 0.0
    # Checkpoint selection (Fix 2): which policy was actually kept, and how the training
    # scenarios were divided between fitting and selection.
    best_timesteps: int = 0
    best_val_cost: float = float('nan')
    stopped_early: bool = False
    n_fit: int = 0
    n_val: int = 0
    # Stress holdout (Fix 6, option B): mean cost per stress variant on the transformed
    # held-out sample.
    stress: dict = field(default_factory=dict)


def build_env(demand, args, initial_inventory, scenarios=None, forecast_prior=None):
    """Environment matching run_training_pipeline, including its max_steps trim."""
    env = SingleEchelonEnv(
        demand_data=demand,
        forecast_data=demand,
        demand_scenarios=scenarios,
        lead_time=args.lead_time,
        initial_inventory=initial_inventory,
        holding_cost=args.holding_cost,
        ordering_cost=args.ordering_cost,
        lost_sales_cost=args.lost_sales_cost,
        max_order_qty=args.max_order_qty,
        n_forecast_weeks=args.n_forecast_weeks,
        order_smoothing_penalty=args.order_smoothing_penalty,
        forecast_mode=args.forecast_mode,
        forecast_ewma_alpha=args.forecast_ewma_alpha,
        forecast_noise_sigma=args.forecast_noise_sigma,
        # Always the pooled *training* prior, including for the held-out env: the forecaster's
        # starting level must not be seeded from data the agent is being tested on.
        forecast_prior=forecast_prior,
    )
    # The pipeline drops the last lead_time steps so every order placed is still
    # evaluable inside the episode — mirror that here or costs are not comparable.
    if env.max_steps > args.lead_time:
        env.max_steps -= args.lead_time
    return env


def evaluate(model, scenarios, eval_env) -> np.ndarray:
    """Deterministic rollout per scenario; returns real total cost per scenario.

    Reuses one env and swaps its demand series. Safe because the eval env is built with
    ``demand_scenarios=None``, so ``reset()`` never overwrites the assignment below.
    """
    # Delegates to the shared implementation so the fitting test and the training pipeline
    # cannot drift apart in how they roll out and price a policy.
    return evaluate_scenario_costs(model, scenarios, eval_env)


class FitCurveCallback(BaseCallback):
    """Records seen/unseen cost at fixed intervals so the fit can be diagnosed over time."""

    def __init__(self, train_sample, test_sample, eval_env, every, seed, verbose=0):
        super().__init__(verbose)
        self.train_sample = train_sample
        self.test_sample = test_sample
        self.eval_env = eval_env
        self.every = every
        self.seed = seed
        self.history: list[FitResult] = []

    def _on_step(self) -> bool:
        if self.num_timesteps % self.every < self.training_env.num_envs:
            tr = evaluate(self.model, self.train_sample, self.eval_env)
            te = evaluate(self.model, self.test_sample, self.eval_env)
            res = FitResult(self.num_timesteps, float(tr.mean()), float(tr.std()),
                            float(te.mean()), float(te.std()), len(tr), len(te), self.seed)
            self.history.append(res)
            print(f"    [{res.timesteps:>9,}] train {res.train_mean:>10,.0f} | "
                  f"test {res.test_mean:>10,.0f} | gap {res.gap_pct:+6.2f} %", flush=True)
        return True


def carve_validation(train_arrays, validation_fraction):
    """Split the training scenarios into (fit, validation).

    Checkpoint selection needs its own scenarios. They come out of the *training* side:
    selecting on the held-out set would tune the model against the very scenarios the
    generalization gap is measured on, quietly turning the held-out estimate into a training
    estimate. Seeded independently of the training seed so every seed — and the null-model
    control — sees the same division.
    """
    vr = np.random.default_rng(0)
    v_perm = vr.permutation(len(train_arrays))
    n_val = min(max(int(round(validation_fraction * len(train_arrays))), 1),
                len(train_arrays) - 1)
    return ([train_arrays[i] for i in v_perm[n_val:]],
            [train_arrays[i] for i in v_perm[:n_val]])


def final_samples(fit_arrays, test_arrays, final_sample):
    """The scenario subsets the final measurement runs on, identical across seeds.

    Shared with the null-model control so the agent's gap and the reference gap are computed
    over exactly the same scenarios — otherwise the comparison would confound the two
    policies with two different samples.
    """
    fr = np.random.default_rng(1)
    n_tr = min(final_sample, len(fit_arrays))
    n_te = min(final_sample, len(test_arrays))
    return ([fit_arrays[i] for i in fr.choice(len(fit_arrays), n_tr, replace=False)],
            [test_arrays[i] for i in fr.choice(len(test_arrays), n_te, replace=False)])


def fixed_base_stock_cost(args, scenarios, initial_inventory, S):
    """Mean total cost of a fixed base-stock policy over a scenario set.

    Episodes are trimmed to the agent's effective horizon (``- n_forecast_weeks - lead_time``,
    matching build_env), otherwise the reference would price more weeks than the agent does
    and the costs would not be comparable.
    """
    totals = []
    for demand in scenarios:
        demand = np.asarray(demand, dtype=float)
        horizon = max(len(demand) - args.n_forecast_weeks - args.lead_time, 1)
        demand = demand[:horizon]
        records = _simulate_policy(
            'null', demand, demand, list(range(len(demand))), args.lead_time,
            initial_inventory, args.holding_cost, args.ordering_cost,
            args.lost_sales_cost,
            lambda _step, pos, _fc: max(float(S) - pos, 0.0),
        )
        totals.append(sum(-r['reward'] for r in records))
    return float(np.mean(totals))


def null_model_gap(args, final_tr, final_te, initial_inventory, S):
    """Train/test gap of a fixed, non-learning base-stock policy on the same two subsets.

    A policy with no fitted parameters cannot overfit, so any gap it shows is sampling noise
    between the two scenario sets. That is the floor an agent's gap has to clear before
    "the agent overfits" is a defensible reading of it.
    """
    tr = fixed_base_stock_cost(args, final_tr, initial_inventory, S)
    te = fixed_base_stock_cost(args, final_te, initial_inventory, S)
    return tr, te, ((te - tr) / tr * 100.0 if tr else 0.0)


def gap_trend_per_million(run):
    """Slope of the train/test gap across training, in percentage points per 1M timesteps.

    Overfitting is a process: the gap widens as the model absorbs more of the training set.
    A gap that is already at its final size after the first few checkpoints is a property of
    the two samples, not of learning.
    """
    if len(run.curve) < 3:
        return float('nan')
    x = np.array([c.timesteps for c in run.curve], dtype=float)
    y = np.array([c.gap_pct for c in run.curve], dtype=float)
    return float(np.polyfit(x, y, 1)[0] * 1_000_000)


def run_single_seed(args, seed, train_arrays, test_arrays, initial_inventory,
                    forecast_prior, stress_sets=None) -> SeedRun:
    """Train one agent and measure its seen/unseen cost. Envs are rebuilt per seed so no
    state leaks between runs."""
    fit_arrays, val_arrays = carve_validation(train_arrays, args.validation_fraction)

    train_env = build_env(fit_arrays[0], args, initial_inventory, scenarios=fit_arrays,
                          forecast_prior=forecast_prior)
    eval_env = build_env(fit_arrays[0], args, initial_inventory, scenarios=None,
                         forecast_prior=forecast_prior)
    ckpt_env = build_env(fit_arrays[0], args, initial_inventory, scenarios=None,
                         forecast_prior=forecast_prior)
    train_env.reset(seed=seed)
    train_env.action_space.seed(seed)

    # Same evaluation subsets for every seed -> differences are training effects only.
    er = np.random.default_rng(0)
    tr_sample = [fit_arrays[i] for i in
                 er.choice(len(fit_arrays), min(args.eval_sample, len(fit_arrays)), replace=False)]
    te_sample = [test_arrays[i] for i in
                 er.choice(len(test_arrays), min(args.eval_sample, len(test_arrays)), replace=False)]
    curve = FitCurveCallback(tr_sample, te_sample, eval_env, args.eval_every, seed)
    # Never checkpoint more often than PPO updates: between two rollouts the policy is
    # unchanged, so the extra measurement is identical and would count against `patience`.
    # A no-op at the default (eval_every 250k vs n_steps 2048), a guard against odd configs.
    ckpt_every = align_checkpoint_interval(args.eval_every, args.n_steps)
    best_cb = BestCostCallback(
        val_arrays[:args.checkpoint_eval_scenarios], ckpt_env, ckpt_every,
        patience=args.early_stopping_patience, label='val', verbose=0,
    )

    t0 = time.time()
    model = PPO('MlpPolicy', train_env, verbose=0, learning_rate=args.learning_rate,
                gamma=args.gamma, gae_lambda=args.gae_lambda, clip_range=args.clip_range,
                ent_coef=args.ent_coef,
                n_steps=args.n_steps, batch_size=args.batch_size, seed=seed)
    model.learn(total_timesteps=args.timesteps, callback=[curve, best_cb])
    best_cb.restore_best(model)
    elapsed = time.time() - t0

    final_tr, final_te = final_samples(fit_arrays, test_arrays, args.final_sample)
    n_tr, n_te = len(final_tr), len(final_te)
    tr_costs = evaluate(model, final_tr, eval_env)
    te_costs = evaluate(model, final_te, eval_env)
    # Recorded at the checkpoint actually kept, not at the timestep budget — otherwise the
    # artifacts would claim a policy was trained for longer than the one being measured.
    final = FitResult(best_cb.best_timesteps or args.timesteps,
                      float(tr_costs.mean()), float(tr_costs.std()),
                      float(te_costs.mean()), float(te_costs.std()), n_tr, n_te, seed)

    # Stress evaluation runs on the *kept* policy — restore_best already happened above.
    # The eval env keeps its training forecast prior: a deployed forecaster would enter a
    # demand shift with its historical level too, so adapting from the old prior is part of
    # what is being measured.
    stress = {}
    if stress_sets:
        for name, scen in stress_sets.items():
            stress[name] = float(evaluate(model, scen, eval_env).mean())

    return SeedRun(seed=seed, final=final, curve=curve.history, seconds=elapsed,
                   best_timesteps=best_cb.best_timesteps, best_val_cost=best_cb.best_cost,
                   stopped_early=best_cb.stopped_early, n_fit=len(fit_arrays),
                   n_val=len(val_arrays), stress=stress)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--csv-path', default=str(ROOT / DEFAULT_CSV_PATH))
    p.add_argument('--product', default=D_PRODUCT)
    p.add_argument('--location', default=D_LOCATION)
    p.add_argument('--timesteps', type=int, default=D_TIMESTEPS)
    p.add_argument('--learning-rate', type=float, default=D_LEARNING_RATE)
    p.add_argument('--seeds', type=int, nargs='+', default=D_SEEDS,
                   help='training seeds; the verdict is formed across all of them '
                        f'(default: {" ".join(map(str, D_SEEDS))})')
    p.add_argument('--lead-time', type=int, default=D_LEAD_TIME)
    p.add_argument('--holding-cost', type=float, default=D_HOLDING_COST)
    p.add_argument('--ordering-cost', type=float, default=D_ORDERING_COST)
    p.add_argument('--lost-sales-cost', type=float, default=D_LOST_SALES_COST)
    p.add_argument('--max-order-qty', type=int, default=D_MAX_ORDER_QTY)
    p.add_argument('--n-forecast-weeks', type=int, default=D_N_FORECAST_WEEKS)
    p.add_argument('--initial-inventory', type=int, default=D_INITIAL_INVENTORY)
    p.add_argument('--order-smoothing-penalty', type=float, default=D_ORDER_SMOOTHING)
    p.add_argument('--n-steps', type=int, default=D_N_STEPS)
    p.add_argument('--batch-size', type=int, default=D_BATCH_SIZE)
    p.add_argument('--gamma', type=float, default=D_GAMMA)
    p.add_argument('--gae-lambda', type=float, default=D_GAE_LAMBDA)
    p.add_argument('--clip-range', type=float, default=D_CLIP_RANGE)
    p.add_argument('--ent-coef', type=float, default=D_ENT_COEF)
    p.add_argument('--forecast-mode', choices=FORECAST_MODES, default=D_FORECAST_MODE,
                   help="how the observable forecast is derived from demand; 'ewma' (default) "
                        "uses no future information, 'perfect'/'noisy' are lookahead ablations")
    p.add_argument('--forecast-ewma-alpha', type=float, default=D_FORECAST_EWMA_ALPHA)
    p.add_argument('--forecast-noise-sigma', type=float, default=D_FORECAST_NOISE_SIGMA)
    p.add_argument('--validation-fraction', type=float, default=D_VALIDATION_FRACTION,
                   help='share of the training scenarios reserved for checkpoint selection')
    p.add_argument('--checkpoint-eval-scenarios', type=int, default=D_CHECKPOINT_EVAL_SCENARIOS)
    p.add_argument('--early-stopping-patience', type=int, default=D_EARLY_STOPPING_PATIENCE,
                   help='checkpoints without improvement before training stops; 0 disables')
    p.add_argument('--test-fraction', type=float, default=D_TEST_FRACTION)
    p.add_argument('--split-seed', type=int, default=D_SPLIT_SEED)
    p.add_argument('--eval-every', type=int, default=D_EVAL_EVERY)
    p.add_argument('--eval-sample', type=int, default=D_EVAL_SAMPLE)
    p.add_argument('--final-sample', type=int, default=D_FINAL_SAMPLE)
    p.add_argument('--out-dir', default=str(ROOT / 'fitting_tests'))
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    started = datetime.now()

    print('=' * 78)
    print('FITTING TEST — overfitting / underfitting diagnosis')
    print('=' * 78)

    scenarios, _ = load_csv_scenarios(args.csv_path, args.product, args.location)
    arrays = [np.asarray(s['demand'], dtype=float) for s in scenarios]
    if not arrays:
        print(f'ERROR: no scenarios for {args.product} @ {args.location}')
        return 1

    # Cold-start guard, identical to run_training_pipeline: without it every episode
    # opens with unavoidable stockouts that dominate the gradient.
    avg_demand = float(np.concatenate(arrays).mean())
    initial_inventory = max(args.initial_inventory,
                            int(round(avg_demand * (args.lead_time + 0.4))))

    rng = np.random.default_rng(args.split_seed)
    perm = rng.permutation(len(arrays))
    n_test = max(1, int(round(args.test_fraction * len(arrays))))
    train_arrays = [arrays[i] for i in perm[n_test:]]
    test_arrays = [arrays[i] for i in perm[:n_test]]

    # Prior for the causal EWMA forecaster, pooled over the *training* scenarios only. Used
    # for both envs so the held-out evaluation cannot leak its own level back through the
    # forecaster's seed value.
    forecast_prior = float(np.concatenate(train_arrays).mean())

    est_min = len(args.seeds) * args.timesteps / 1_000_000 * 190 / 60
    print(f'Product / location : {args.product} @ {args.location}')
    print(f'Scenarios          : {len(arrays):,} total -> {len(train_arrays):,} train / '
          f'{len(test_arrays):,} held out ({args.test_fraction:.0%}, split seed {args.split_seed})')
    print(f'Seeds              : {args.seeds}  ({len(args.seeds)} runs)')
    print(f'Timesteps per seed : {args.timesteps:,}   lr {args.learning_rate}')
    print(f'Costs              : holding {args.holding_cost} / ordering {args.ordering_cost} '
          f'/ lost sales {args.lost_sales_cost} EUR per unit')
    print(f'Environment        : lead time {args.lead_time} wk, max order {args.max_order_qty}, '
          f'forecast horizon {args.n_forecast_weeks} wk')
    print(f'Initial inventory  : {initial_inventory} (cold-start guard from {args.initial_inventory})')
    print(f'Forecast           : {args.forecast_mode}'
          + (f' (alpha {args.forecast_ewma_alpha}, prior {forecast_prior:.1f})'
             if args.forecast_mode == 'ewma' else '')
          + (f' (sigma {args.forecast_noise_sigma})' if args.forecast_mode == 'noisy' else ''))
    print(f'Estimated runtime  : ~{est_min:.0f} min')

    if args.forecast_mode in FORECAST_MODES_WITH_LOOKAHEAD:
        print(f"\nWARNING: forecast_mode='{args.forecast_mode}' builds the observed forecast "
              'from realized future demand. Costs from this run are an ablation bound, not a '
              'deployment-realistic result — do not report them as achievable.')

    if len(args.seeds) < 5:
        print(f'\nWARNING: only {len(args.seeds)} seed(s). Between-seed spread on this '
              'problem reaches ~40 %, so a verdict from fewer than 5 seeds is not reliable.')

    # ---- baselines: deterministic, so computed once for all seeds ---------------------
    print('\nComputing baseline policies on the held-out scenarios...')
    cfg = TrainingConfig(
        csv_path=args.csv_path, product=args.product, location=args.location,
        lead_time=args.lead_time, initial_inventory=initial_inventory,
        holding_cost=args.holding_cost, ordering_cost=args.ordering_cost,
        lost_sales_cost=args.lost_sales_cost, max_order_qty=args.max_order_qty,
        n_forecast_weeks=args.n_forecast_weeks, verbose=0,
    )
    baselines = compute_base_stock_baselines(
        cfg, np.mean(test_arrays, axis=0), args.lead_time, initial_inventory,
        scenario_demands=test_arrays, week_labels=list(range(len(test_arrays[0]))),
        max_order_qty=args.max_order_qty,
    )
    realizable = [b for b in baselines if not b.get('theoretical')]
    best = min(realizable, key=lambda b: b['kpis']['Total Cost (€)']) if realizable else None
    if best:
        print(f'  best realizable baseline: {best["label"]} at '
              f'{best["kpis"]["Total Cost (€)"]:,.0f} EUR')

    # ---- null model: the gap the split produces on its own ----------------------------
    # Measured on exactly the subsets the agents are scored on, with a fixed policy that has
    # nothing to fit. Prefers the best realizable baseline's own S; the dynamic order-up-to
    # policies carry no S, so fall back to a high-service-level base stock.
    fit_arrays, _ = carve_validation(train_arrays, args.validation_fraction)
    null_tr_sample, null_te_sample = final_samples(fit_arrays, test_arrays, args.final_sample)
    null_S = best.get('S') if best else None
    if null_S is None:
        pooled = np.concatenate(train_arrays)
        null_S = _service_level_S(float(pooled.mean()), float(pooled.std()), args.lead_time, 0.999)
    null_train, null_test, null_gap_pct = null_model_gap(
        args, null_tr_sample, null_te_sample, initial_inventory, null_S)
    print(f'  null model (fixed base stock S={null_S}): train {null_train:,.0f} | '
          f'test {null_test:,.0f} | gap {null_gap_pct:+.2f} % '
          f'(n={len(null_tr_sample)}/{len(null_te_sample)})')

    # ---- stress holdout (Fix 6, option B) ---------------------------------------------
    # Deterministic transforms of the held-out sample; the base-stock reference keeps its
    # training-calibrated S, so agent and reference face the shift equally unprepared.
    stress_sets = build_stress_sets(null_te_sample)
    stress_refs = {name: fixed_base_stock_cost(args, scen, initial_inventory, null_S)
                   for name, scen in stress_sets.items()}
    print('  -> a policy that cannot overfit still shows this gap; it is the split\'s own noise')
    if min(len(null_tr_sample), len(null_te_sample)) < 200:
        print('  NOTE: few scenarios per side — this reference gap is itself noisy; treat the '
              'overfitting verdict as indicative only')

    # ---- train every seed --------------------------------------------------------------
    runs: list[SeedRun] = []
    for i, seed in enumerate(args.seeds, 1):
        print(f'\n--- Seed {seed}  ({i}/{len(args.seeds)}) ---', flush=True)
        run = run_single_seed(args, seed, train_arrays, test_arrays, initial_inventory,
                              forecast_prior, stress_sets=stress_sets)
        runs.append(run)
        kept = (f'kept checkpoint @ {run.best_timesteps:,}'
                + (' (early stop)' if run.stopped_early else ''))
        print(f'    final: train {run.final.train_mean:,.0f} | test {run.final.test_mean:,.0f} '
              f'| gap {run.final.gap_pct:+.2f} %  ({run.seconds / 60:.1f} min, {kept})', flush=True)

    # ---- aggregate across seeds --------------------------------------------------------
    gaps_abs = [r.final.gap_abs for r in runs]
    gaps_pct = [r.final.gap_pct for r in runs]
    test_means = [r.final.test_mean for r in runs]
    train_means = [r.final.train_mean for r in runs]

    mean_gap = float(np.mean(gaps_abs))
    # The seed is the unit of replication for "does training overfit", so the gap is
    # tested against the spread *between* seeds, not against scenario sampling noise.
    gap_se = float(np.std(gaps_abs, ddof=1) / np.sqrt(len(gaps_abs))) if len(gaps_abs) > 1 else float('nan')
    median_gap_pct = float(statistics.median(gaps_pct))
    trends = [gap_trend_per_million(r) for r in runs]
    trends = [t for t in trends if np.isfinite(t)]
    median_trend = float(statistics.median(trends)) if trends else float('nan')

    # All three must hold. Significance alone flagged a 0.37 % gap as overfitting on the
    # previous run purely because the seeds agreed with each other.
    sig = bool(len(gaps_abs) > 1 and mean_gap > 2 * gap_se)
    beats_null = bool(median_gap_pct > null_gap_pct + OVERFIT_NULL_MARGIN_PCT)
    material = bool(median_gap_pct > OVERFIT_MIN_PCT)
    overfit = bool(sig and beats_null and material)

    median_test = float(statistics.median(test_means))
    underfit, excess = None, None
    if best:
        ref = best['kpis']['Total Cost (€)']
        excess = (median_test - ref) / ref * 100.0
        underfit = bool(excess > UNDERFIT_THRESHOLD_PCT)

    print('\n' + '=' * 78)
    print(f'RESULT — {len(runs)} seeds')
    print('=' * 78)
    print(f"{'Seed':>8}{'train':>14}{'held out':>14}{'gap':>12}")
    for r in runs:
        print(f"{r.seed:>8}{r.final.train_mean:>14,.0f}{r.final.test_mean:>14,.0f}"
              f"{r.final.gap_pct:>11.2f} %")
    print('-' * 48)
    print(f"{'median':>8}{statistics.median(train_means):>14,.0f}{median_test:>14,.0f}"
          f"{statistics.median(gaps_pct):>11.2f} %")

    spread = (max(test_means) - min(test_means)) / min(test_means) * 100.0
    print(f'\nBetween-seed spread (held out): {spread:.1f} %  '
          f'({min(test_means):,.0f} - {max(test_means):,.0f} EUR)')
    print(f'Mean generalization gap      : {mean_gap:+,.0f} EUR', end='')
    if len(gaps_abs) > 1:
        print(f'  (between-seed SE +/-{gap_se:,.0f})')
    else:
        print('  (single seed — no between-seed error available)')

    print(f'Null-model gap (fixed policy): {null_gap_pct:+.2f} %   '
          f'agent gap (median): {median_gap_pct:+.2f} %')
    # A rising trend only points at overfitting when the gap is actually positive. A gap
    # that drifts upward while still sitting below zero is closing, not widening — reading
    # that as overfitting would contradict the verdict printed a few lines down.
    if median_trend > 0.1 and median_gap_pct > 0:
        trend_note = 'widening on a positive gap — consistent with overfitting'
    elif median_trend > 0.1:
        trend_note = 'rising, but the gap is still negative — held-out remains cheaper'
    else:
        trend_note = 'flat/narrowing — not driven by training'
    print(f'Gap trend over training      : {median_trend:+.2f} pp per 1M steps ({trend_note})')

    print('\nOverfitting criterion (all three must hold):')
    print(f'  [{"x" if sig else " "}] gap distinguishable from zero across seeds '
          f'(mean {mean_gap:+,.0f} vs 2 SE {2 * gap_se:,.0f})')
    print(f'  [{"x" if beats_null else " "}] gap exceeds the null model by >{OVERFIT_NULL_MARGIN_PCT:.1f} pp '
          f'({median_gap_pct:+.2f} % vs {null_gap_pct:+.2f} %)')
    print(f'  [{"x" if material else " "}] gap exceeds the {OVERFIT_MIN_PCT:.1f} % materiality floor')
    print(f"\nOverfitting  : {'YES — larger than the split can explain, across seeds' if overfit else 'no'}")
    if best:
        print(f"Underfitting : {f'YES — median is {excess:+.1f} % vs best realizable baseline' if underfit else f'no ({excess:+.1f} % vs baseline)'}")

    verdict = 'OVERFITTING' if overfit else ('UNDERFITTING' if underfit else 'HEALTHY FIT')
    print(f'\nVERDICT ({len(runs)} seeds): {verdict}')

    # ---- stress robustness report ------------------------------------------------------
    stress_summary = {}
    if runs and runs[0].stress:
        print('\nStress robustness (deterministic transforms of the held-out sample):')
        print(f"{'variant':<16}{'agent (median)':>16}{'vs unstressed':>15}"
              f"{'base-stock ref':>16}{'agent/ref':>11}")
        for name, (label, _) in STRESS_TRANSFORMS.items():
            agent_med = float(statistics.median(r.stress[name] for r in runs))
            delta_pct = (agent_med - median_test) / median_test * 100.0 if median_test else 0.0
            ref = stress_refs[name]
            ratio = agent_med / ref if ref else float('nan')
            stress_summary[name] = {
                'label': label,
                'agent_median': agent_med,
                'delta_vs_unstressed_pct': delta_pct,
                'base_stock_ref': ref,
                'agent_over_ref': ratio,
                'per_seed': {r.seed: r.stress[name] for r in runs},
            }
            print(f'{name:<16}{agent_med:>16,.0f}{delta_pct:>+14.1f} %'
                  f'{ref:>16,.0f}{ratio:>11.2f}')
        print('  agent/ref < 1: the agent handles the shift better than a fixed base-stock '
              'policy calibrated on the same training data')

    # ---- artifacts ----------------------------------------------------------------------
    out_dir = Path(args.out_dir) / started.strftime('%Y-%m-%d_%H%M%S')
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / 'learning_curve.csv', 'w', encoding='utf-8') as f:
        f.write('seed,timesteps,train_mean,train_std,test_mean,test_std,gap_pct,is_final\n')
        for r in runs:
            for c in r.curve:
                f.write(f'{r.seed},{c.timesteps},{c.train_mean:.2f},{c.train_std:.2f},'
                        f'{c.test_mean:.2f},{c.test_std:.2f},{c.gap_pct:.4f},0\n')
            fin = r.final
            f.write(f'{r.seed},{fin.timesteps},{fin.train_mean:.2f},{fin.train_std:.2f},'
                    f'{fin.test_mean:.2f},{fin.test_std:.2f},{fin.gap_pct:.4f},1\n')

    with open(out_dir / 'per_seed.csv', 'w', encoding='utf-8') as f:
        f.write('seed,train_mean,test_mean,gap_abs,gap_pct,within_run_se,seconds,'
                'best_timesteps,best_val_cost,stopped_early\n')
        for r in runs:
            fin = r.final
            f.write(f'{r.seed},{fin.train_mean:.2f},{fin.test_mean:.2f},{fin.gap_abs:.2f},'
                    f'{fin.gap_pct:.4f},{fin.standard_error:.2f},{r.seconds:.1f},'
                    f'{r.best_timesteps},{r.best_val_cost:.2f},{int(r.stopped_early)}\n')

    summary = {
        'config': {**vars(args), 'effective_initial_inventory': initial_inventory,
                   'forecast_prior': forecast_prior,
                   'forecast_uses_lookahead': args.forecast_mode in FORECAST_MODES_WITH_LOOKAHEAD},
        'split': {'n_total': len(arrays), 'n_train': len(train_arrays),
                  'n_test': len(test_arrays), 'test_fraction': args.test_fraction,
                  'split_seed': args.split_seed,
                  'n_fit': runs[0].n_fit if runs else 0,
                  'n_validation': runs[0].n_val if runs else 0,
                  'validation_fraction': args.validation_fraction},
        'checkpoint_selection': {
            'patience': args.early_stopping_patience,
            'eval_every': args.eval_every,
            'best_timesteps': [r.best_timesteps for r in runs],
            'stopped_early': [r.stopped_early for r in runs],
        },
        'per_seed': [asdict(r.final) for r in runs],
        'aggregate': {
            'n_seeds': len(runs),
            'median_train': statistics.median(train_means),
            'median_test': median_test,
            'median_gap_pct': statistics.median(gaps_pct),
            'mean_gap_abs': mean_gap,
            'between_seed_se': gap_se,
            'between_seed_spread_pct': spread,
            'gap_trend_pp_per_million': median_trend,
        },
        'null_model': {
            'S': int(null_S),
            'train_mean': null_train,
            'test_mean': null_test,
            'gap_pct': null_gap_pct,
            'note': 'fixed base-stock policy on the same subsets; cannot overfit, so this '
                    'gap is what the train/test split produces by itself',
        },
        'overfit_criterion': {
            'significant_across_seeds': sig,
            'exceeds_null_model': beats_null,
            'exceeds_materiality_floor': material,
            'min_pct': OVERFIT_MIN_PCT,
            'null_margin_pct': OVERFIT_NULL_MARGIN_PCT,
        },
        'stress': stress_summary,
        'overfitting': overfit,
        'underfitting': underfit,
        'excess_vs_baseline_pct': excess,
        'verdict': verdict,
        'best_baseline': ({'label': best['label'],
                           'total_cost': best['kpis']['Total Cost (€)']} if best else None),
        'total_seconds': round(sum(r.seconds for r in runs), 1),
    }
    with open(out_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f'\nArtifacts: {out_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
