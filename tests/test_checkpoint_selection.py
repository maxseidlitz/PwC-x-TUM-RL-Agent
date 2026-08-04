"""Regression tests for checkpoint selection and early stopping (Fix 2).

Training dynamics are too noisy to assert on directly at test speed, so the evaluation step
is scripted: a subclass feeds BestCostCallback a fixed cost sequence. That makes "which
checkpoint gets kept" and "when does training stop" deterministic and independent of whether
PPO happens to learn anything in a few hundred steps.

Run standalone:

    python tests/test_checkpoint_selection.py
    pytest tests/test_checkpoint_selection.py -q
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inventory_ppo import (  # noqa: E402
    BestCostCallback,
    SingleEchelonEnv,
    TrainingConfig,
    align_checkpoint_interval,
    evaluate_scenario_costs,
)

EVERY = 64
N_STEPS = 64
BUDGET = EVERY * 12


def _env(scenarios=None):
    demand = np.tile(np.array([10.0, 25.0, 15.0, 30.0, 20.0, 12.0]), 6)
    return SingleEchelonEnv(
        demand_data=demand, forecast_data=demand, demand_scenarios=scenarios,
        lead_time=2, initial_inventory=40, holding_cost=13.0, ordering_cost=60.0,
        lost_sales_cost=2500.0, max_order_qty=100, n_forecast_weeks=4,
        order_smoothing_penalty=0.0, forecast_mode='ewma',
    )


class ScriptedCallback(BestCostCallback):
    """BestCostCallback with the rollout replaced by a fixed cost sequence."""

    def __init__(self, costs, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scripted = list(costs)
        self.calls = 0

    def _evaluate(self):
        cost = self.scripted[min(self.calls, len(self.scripted) - 1)]
        self.calls += 1
        return cost


def _train(costs, patience):
    train_env = _env(scenarios=[_env().demand_data])
    cb = ScriptedCallback(costs, [_env().demand_data], _env(), EVERY,
                          patience=patience, verbose=0)
    model = PPO('MlpPolicy', train_env, verbose=0, n_steps=N_STEPS, batch_size=32, seed=0)
    model.learn(total_timesteps=BUDGET, callback=cb)
    return model, cb


def test_keeps_cheapest_not_last():
    """Cost falls then rises: the minimum must be kept, not the final checkpoint."""
    costs = [100.0, 90.0, 80.0, 85.0, 88.0, 92.0, 95.0, 99.0, 101.0, 103.0, 105.0, 107.0]
    _, cb = _train(costs, patience=0)          # patience off: run the full budget
    assert cb.best_cost == 80.0, f'kept {cb.best_cost}, expected the minimum 80.0'
    assert cb.best_timesteps == 3 * EVERY, (
        f'best recorded at {cb.best_timesteps}, expected the 3rd checkpoint ({3 * EVERY})')
    assert cb.checkpoints[-1][1] > cb.best_cost, 'sanity: final checkpoint should be worse'


def test_early_stopping_cuts_the_run_short():
    """Three checkpoints without improvement must end training before the budget."""
    costs = [100.0, 90.0, 80.0, 85.0, 88.0, 92.0, 95.0, 99.0, 101.0, 103.0, 105.0, 107.0]
    _, cb = _train(costs, patience=3)
    assert cb.stopped_early, 'patience was not honoured'
    assert cb.best_cost == 80.0
    assert cb.num_timesteps < BUDGET, (
        f'ran {cb.num_timesteps} of {BUDGET} steps — training did not actually stop')
    assert len(cb.checkpoints) == 6, (
        f'{len(cb.checkpoints)} checkpoints; expected 6 (3 improving + 3 stalled)')


def test_no_early_stop_while_improving():
    """A monotonically improving run must use its whole budget."""
    costs = [100.0 - 5 * i for i in range(12)]
    _, cb = _train(costs, patience=3)
    assert not cb.stopped_early, 'stopped early despite continuous improvement'
    assert cb.best_cost == min(costs[:len(cb.checkpoints)])


def test_restore_best_actually_changes_the_policy():
    """restore_best must load the stored weights back, not silently no-op."""
    costs = [10.0] + [1000.0] * 11          # best is the very first checkpoint
    model, cb = _train(costs, patience=0)

    # get_parameters() hands back live tensors, so this snapshot must be a deep copy —
    # otherwise `before` would track the restore and the comparison would always pass.
    before = copy.deepcopy(model.get_parameters()['policy'])
    assert cb.restore_best(model) is True
    after = model.get_parameters()['policy']

    comparable = [k for k in before if hasattr(before[k], 'cpu')]
    assert comparable, 'no tensor parameters found to compare'
    changed = any(not np.allclose(before[k].cpu().numpy(), after[k].cpu().numpy())
                  for k in comparable)
    assert changed, 'weights identical after restore — the early checkpoint was not loaded'


def test_restore_best_is_noop_without_checkpoints():
    cb = BestCostCallback([], _env(), EVERY, patience=0)
    model = PPO('MlpPolicy', _env(scenarios=[_env().demand_data]), verbose=0,
                n_steps=N_STEPS, batch_size=32, seed=0)
    assert cb.restore_best(model) is False


def test_min_delta_rejects_marginal_improvement():
    """With min_delta_pct set, a negligible gain must not count as an improvement."""
    costs = [100.0, 99.9, 99.8, 99.7, 99.6, 99.5, 99.4, 99.3, 99.2, 99.1, 99.0, 98.9]
    train_env = _env(scenarios=[_env().demand_data])
    cb = ScriptedCallback(costs, [_env().demand_data], _env(), EVERY,
                          patience=3, min_delta_pct=1.0, verbose=0)
    model = PPO('MlpPolicy', train_env, verbose=0, n_steps=N_STEPS, batch_size=32, seed=0)
    model.learn(total_timesteps=BUDGET, callback=cb)
    assert cb.best_cost == 100.0, 'sub-threshold gains should not move the best'
    assert cb.stopped_early, '0.1 %% steps are below the 1 %% threshold — should have stopped'


def test_evaluate_scenario_costs_uses_real_cost():
    """Costs must come from info['reward'], not the shaped training reward."""
    env = _env()
    env.order_smoothing_penalty = 5000.0     # large shaping term; must not appear in the cost
    model = PPO('MlpPolicy', _env(scenarios=[_env().demand_data]), verbose=0,
                n_steps=N_STEPS, batch_size=32, seed=0)
    demand = env.demand_data

    costs = evaluate_scenario_costs(model, [demand], env)

    # Recompute the linear economic cost by replaying the same deterministic policy.
    env.set_demand_series(demand)
    obs, _ = env.reset()
    manual, done = 0.0, False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        manual += (info['holding_cost_total'] + info['ordering_cost_total']
                   + info['lost_sales_cost_total'])
        done = terminated or truncated
    assert np.isclose(costs[0], manual), (
        f'{costs[0]} != {manual} — shaping leaked into the selection signal')


def test_checkpoint_interval_aligns_to_rollout_boundary():
    """An interval below or between rollout boundaries must snap to a whole rollout.

    Unaligned intervals produced duplicate checkpoints in practice: with n_steps=1972 and a
    1000-step interval, every second measurement scored a policy that had not been updated,
    and the duplicate consumed early-stopping patience.
    """
    assert align_checkpoint_interval(1000, 1972) == 1972, 'shorter than a rollout must snap up'
    assert align_checkpoint_interval(1972, 1972) == 1972, 'already aligned must not move'
    assert align_checkpoint_interval(5000, 2000) == 4000, 'must round to a whole rollout'
    assert align_checkpoint_interval(250_000, 2048) % 2048 == 0
    # The default fitting-test interval is far above n_steps, so alignment barely moves it.
    assert abs(align_checkpoint_interval(250_000, 2048) - 250_000) < 2048

    for every, n_steps in [(1, 64), (63, 64), (100, 7), (999_999, 2048)]:
        aligned = align_checkpoint_interval(every, n_steps)
        assert aligned % n_steps == 0 and aligned >= n_steps, (every, n_steps, aligned)


def test_config_exposes_checkpoint_settings():
    cfg = TrainingConfig()
    assert cfg.early_stopping_patience > 0, 'early stopping should be on by default'
    assert 0.0 < cfg.validation_fraction < 1.0
    assert cfg.checkpoint_eval_scenarios > 0

    import FittingTest as ft
    args = ft.parse_args([])
    assert args.validation_fraction == cfg.validation_fraction
    assert args.early_stopping_patience == cfg.early_stopping_patience


def _main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f'  PASS  {t.__name__}')
        except AssertionError as e:
            failed += 1
            print(f'  FAIL  {t.__name__}\n        {e}')
    print(f'\n{len(tests) - failed}/{len(tests)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(_main())
