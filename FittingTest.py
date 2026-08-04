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
    SingleEchelonEnv,
    TrainingConfig,
    compute_base_stock_baselines,
    load_csv_scenarios,
)

# --------------------------------------------------------------------------------------
# Defaults — the project's standard configuration for Strawberry / Lissabon
# --------------------------------------------------------------------------------------
D_PRODUCT = 'Ice Cream Strawberry Flavor'
D_LOCATION = 'Logistics Hub Lissabon'
D_TIMESTEPS = 5_000_000
D_LEARNING_RATE = 5e-4       # UI shows this as 0.00050
D_LEAD_TIME = 2
D_HOLDING_COST = 13.0
D_ORDERING_COST = 60.0
D_LOST_SALES_COST = 2500.0
D_MAX_ORDER_QTY = 216
D_N_FORECAST_WEEKS = 4
D_INITIAL_INVENTORY = 0      # raised by the cold-start guard, exactly as the pipeline does
D_ORDER_SMOOTHING = 0 #50
D_N_STEPS = 2048
D_BATCH_SIZE = 64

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


def build_env(demand, args, initial_inventory, scenarios=None):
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
    costs = []
    for demand in scenarios:
        eval_env.demand_data = demand
        eval_env.forecast_data = demand
        obs, _ = eval_env.reset()
        total, done = 0.0, False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = eval_env.step(action)
            total += -float(info['reward'])   # info carries real cost, not shaped reward
            done = terminated or truncated
        costs.append(total)
    return np.array(costs, dtype=float)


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


def run_single_seed(args, seed, train_arrays, test_arrays, initial_inventory) -> SeedRun:
    """Train one agent and measure its seen/unseen cost. Envs are rebuilt per seed so no
    state leaks between runs."""
    train_env = build_env(train_arrays[0], args, initial_inventory, scenarios=train_arrays)
    eval_env = build_env(train_arrays[0], args, initial_inventory, scenarios=None)
    train_env.reset(seed=seed)
    train_env.action_space.seed(seed)

    # Same evaluation subsets for every seed -> differences are training effects only.
    er = np.random.default_rng(0)
    tr_sample = [train_arrays[i] for i in
                 er.choice(len(train_arrays), min(args.eval_sample, len(train_arrays)), replace=False)]
    te_sample = [test_arrays[i] for i in
                 er.choice(len(test_arrays), min(args.eval_sample, len(test_arrays)), replace=False)]
    curve = FitCurveCallback(tr_sample, te_sample, eval_env, args.eval_every, seed)

    t0 = time.time()
    model = PPO('MlpPolicy', train_env, verbose=0, learning_rate=args.learning_rate,
                n_steps=args.n_steps, batch_size=args.batch_size, seed=seed)
    model.learn(total_timesteps=args.timesteps, callback=curve)
    elapsed = time.time() - t0

    n_tr = min(args.final_sample, len(train_arrays))
    n_te = min(args.final_sample, len(test_arrays))
    fr = np.random.default_rng(1)
    final_tr = [train_arrays[i] for i in fr.choice(len(train_arrays), n_tr, replace=False)]
    final_te = [test_arrays[i] for i in fr.choice(len(test_arrays), n_te, replace=False)]
    tr_costs = evaluate(model, final_tr, eval_env)
    te_costs = evaluate(model, final_te, eval_env)
    final = FitResult(args.timesteps, float(tr_costs.mean()), float(tr_costs.std()),
                      float(te_costs.mean()), float(te_costs.std()), n_tr, n_te, seed)
    return SeedRun(seed=seed, final=final, curve=curve.history, seconds=elapsed)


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
    print(f'Estimated runtime  : ~{est_min:.0f} min')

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

    # ---- train every seed --------------------------------------------------------------
    runs: list[SeedRun] = []
    for i, seed in enumerate(args.seeds, 1):
        print(f'\n--- Seed {seed}  ({i}/{len(args.seeds)}) ---', flush=True)
        run = run_single_seed(args, seed, train_arrays, test_arrays, initial_inventory)
        runs.append(run)
        print(f'    final: train {run.final.train_mean:,.0f} | test {run.final.test_mean:,.0f} '
              f'| gap {run.final.gap_pct:+.2f} %  ({run.seconds / 60:.1f} min)', flush=True)

    # ---- aggregate across seeds --------------------------------------------------------
    gaps_abs = [r.final.gap_abs for r in runs]
    gaps_pct = [r.final.gap_pct for r in runs]
    test_means = [r.final.test_mean for r in runs]
    train_means = [r.final.train_mean for r in runs]

    mean_gap = float(np.mean(gaps_abs))
    # The seed is the unit of replication for "does training overfit", so the gap is
    # tested against the spread *between* seeds, not against scenario sampling noise.
    gap_se = float(np.std(gaps_abs, ddof=1) / np.sqrt(len(gaps_abs))) if len(gaps_abs) > 1 else float('nan')
    overfit = bool(len(gaps_abs) > 1 and mean_gap > 2 * gap_se)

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

    print(f"\nOverfitting  : {'YES — held-out cost significantly higher across seeds' if overfit else 'no (mean gap within between-seed noise)'}")
    if best:
        print(f"Underfitting : {f'YES — median is {excess:+.1f} % vs best realizable baseline' if underfit else f'no ({excess:+.1f} % vs baseline)'}")

    verdict = 'OVERFITTING' if overfit else ('UNDERFITTING' if underfit else 'HEALTHY FIT')
    print(f'\nVERDICT ({len(runs)} seeds): {verdict}')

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
        f.write('seed,train_mean,test_mean,gap_abs,gap_pct,within_run_se,seconds\n')
        for r in runs:
            fin = r.final
            f.write(f'{r.seed},{fin.train_mean:.2f},{fin.test_mean:.2f},{fin.gap_abs:.2f},'
                    f'{fin.gap_pct:.4f},{fin.standard_error:.2f},{r.seconds:.1f}\n')

    summary = {
        'config': {**vars(args), 'effective_initial_inventory': initial_inventory},
        'split': {'n_total': len(arrays), 'n_train': len(train_arrays),
                  'n_test': len(test_arrays), 'test_fraction': args.test_fraction,
                  'split_seed': args.split_seed},
        'per_seed': [asdict(r.final) for r in runs],
        'aggregate': {
            'n_seeds': len(runs),
            'median_train': statistics.median(train_means),
            'median_test': median_test,
            'median_gap_pct': statistics.median(gaps_pct),
            'mean_gap_abs': mean_gap,
            'between_seed_se': gap_se,
            'between_seed_spread_pct': spread,
        },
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
