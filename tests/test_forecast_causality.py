"""Regression tests for the forecast leak (Fix 1) and the baseline/config fixes (Fix 3, 7).

The central test is `test_ewma_forecast_is_causal`: it feeds the env two demand series that
are *identical up to week t and different afterwards*, and asserts the observation at week t
is bit-identical. Any path by which future demand reaches the observation breaks that
equality, so the test catches a reintroduced leak regardless of how it is reintroduced.

`test_perfect_mode_leaks` is the control. Without it a causality test could pass simply
because the harness never varied anything the observation depends on.

Run standalone:

    python tests/test_forecast_causality.py      # prints one line per test
    pytest tests/test_forecast_causality.py -q   # same tests under pytest
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inventory_ppo import (  # noqa: E402
    BS_THEORETICAL,
    FORECAST_MODES_WITH_LOOKAHEAD,
    SingleEchelonEnv,
    TrainingConfig,
    compute_base_stock_baselines,
)

LEAD_TIME = 2
N_FORECAST = 4
SPLIT_AT = 6          # week from which the two demand series diverge
PRIOR = 20.0


def _env(mode, **kw):
    return SingleEchelonEnv(
        demand_data=np.zeros(20), forecast_data=np.zeros(20),
        lead_time=LEAD_TIME, initial_inventory=40, holding_cost=13.0,
        ordering_cost=60.0, lost_sales_cost=2500.0, max_order_qty=100,
        n_forecast_weeks=N_FORECAST, order_smoothing_penalty=0.0,
        forecast_mode=mode, forecast_prior=PRIOR, **kw,
    )


def _twin_series():
    """Two series sharing weeks 0..SPLIT_AT-1, wildly different from SPLIT_AT on."""
    rng = np.random.default_rng(0)
    shared = rng.integers(5, 35, size=SPLIT_AT).astype(float)
    a = np.concatenate([shared, np.full(20 - SPLIT_AT, 3.0)])
    b = np.concatenate([shared, np.full(20 - SPLIT_AT, 90.0)])
    return a, b


def _obs_at(env, demand, step, actions):
    """Roll the env to `step` with fixed actions and return the observation there."""
    env.set_demand_series(demand)
    obs, _ = env.reset()
    for i in range(step):
        obs, _, terminated, truncated, _ = env.step(np.array([actions[i]], dtype=np.float32))
        assert not (terminated or truncated), 'episode ended before the split week'
    return obs


def test_ewma_forecast_is_causal():
    """Demand from week SPLIT_AT onward must not influence the week-SPLIT_AT observation."""
    a, b = _twin_series()
    actions = [0.3] * SPLIT_AT
    obs_a = _obs_at(_env('ewma'), a, SPLIT_AT, actions)
    obs_b = _obs_at(_env('ewma'), b, SPLIT_AT, actions)
    assert np.array_equal(obs_a, obs_b), (
        f'future demand reached the observation: {obs_a} vs {obs_b}')


def test_perfect_mode_leaks():
    """Control: the same comparison must FAIL under forecast_mode='perfect'."""
    a, b = _twin_series()
    actions = [0.3] * SPLIT_AT
    obs_a = _obs_at(_env('perfect'), a, SPLIT_AT, actions)
    obs_b = _obs_at(_env('perfect'), b, SPLIT_AT, actions)
    assert not np.array_equal(obs_a, obs_b), (
        'perfect mode did not leak — the causality test above proves nothing')
    assert 'perfect' in FORECAST_MODES_WITH_LOOKAHEAD


def test_ewma_level_matches_manual_recursion():
    """The observed level equals a hand-rolled EWMA over demand observed so far."""
    demand = np.array([10.0, 40.0, 25.0, 5.0, 30.0, 12.0, 18.0, 22.0, 9.0, 31.0])
    env = _env('ewma')
    alpha = env.forecast_ewma_alpha
    env.set_demand_series(demand)
    obs, _ = env.reset()

    level = PRIOR
    for t in range(6):
        seen = obs[1 + LEAD_TIME:] * env._obs_scale     # de-normalize forecast slots
        assert np.allclose(seen, level, atol=1e-4), f'week {t}: expected {level}, got {seen}'
        assert np.allclose(seen, seen[0]), 'flat EWMA forecast must be identical across horizons'
        level = alpha * demand[t] + (1 - alpha) * level  # fold in the week just observed
        obs, _, _, _, _ = env.step(np.array([0.2], dtype=np.float32))


def test_reset_restores_prior_between_episodes():
    """Forecaster state must not bleed from one episode into the next."""
    env = _env('ewma')
    env.set_demand_series(np.full(20, 80.0))
    env.reset()
    for _ in range(8):
        env.step(np.array([0.5], dtype=np.float32))
    assert env._ewma_level > PRIOR, 'sanity: high demand should have raised the level'

    env.set_demand_series(np.full(20, 5.0))
    obs, _ = env.reset()
    level = obs[1 + LEAD_TIME] * env._obs_scale
    assert np.isclose(level, PRIOR, atol=1e-4), (
        f'episode opened at level {level}, expected the prior {PRIOR}')


def test_multi_scenario_reset_derives_forecast():
    """The multi-scenario reset path (where the leak lived) must not copy demand to forecast."""
    scenarios = [np.full(20, 10.0), np.full(20, 60.0)]
    env = SingleEchelonEnv(
        demand_data=scenarios[0], forecast_data=scenarios[0], demand_scenarios=scenarios,
        lead_time=LEAD_TIME, initial_inventory=40, holding_cost=13.0, ordering_cost=60.0,
        lost_sales_cost=2500.0, max_order_qty=100, n_forecast_weeks=N_FORECAST,
        order_smoothing_penalty=0.0, forecast_mode='ewma',
    )
    # Whichever scenario is drawn, week 0 must be forecast from the shared prior, so the
    # opening observation cannot reveal which one it is.
    seen = set()
    for seed in range(12):
        obs, _ = env.reset(seed=seed)
        seen.add(round(float(obs[1 + LEAD_TIME]) * env._obs_scale, 6))
    assert len(seen) == 1, f'opening forecast varied by scenario: {seen}'
    assert np.isclose(seen.pop(), env.forecast_prior, atol=1e-4)


def test_forecast_order_up_to_is_theoretical():
    """Fix 3: the perfect-foresight order-up-to baseline must not count as realizable."""
    demand = [np.array([10.0, 20.0, 30.0, 15.0, 25.0, 12.0, 18.0, 22.0], dtype=float)]
    cfg = TrainingConfig(holding_cost=13.0, ordering_cost=60.0, lost_sales_cost=2500.0)
    baselines = compute_base_stock_baselines(
        cfg, demand[0], LEAD_TIME, 20, scenario_demands=demand,
        week_labels=list(range(len(demand[0]))), max_order_qty=100,
    )
    by_key = {b['variant']: b for b in baselines}
    assert by_key['forecast_order_up_to']['theoretical'] is True
    assert by_key['ewma_order_up_to']['theoretical'] is False, (
        'the EWMA policy is causal and must stay the realizable forecast-driven reference')
    assert 'forecast_order_up_to' in BS_THEORETICAL, (
        'legacy runs fall back to BS_THEORETICAL, so the key must be listed there too')


def test_fitting_test_defaults_track_training_config():
    """Fix 7: the fitting test must not drift away from the pipeline's configuration."""
    import FittingTest as ft

    cfg = TrainingConfig()
    for cfg_attr, ft_attr in [
        ('order_smoothing_penalty', 'D_ORDER_SMOOTHING'), ('gamma', 'D_GAMMA'),
        ('gae_lambda', 'D_GAE_LAMBDA'), ('clip_range', 'D_CLIP_RANGE'),
        ('ent_coef', 'D_ENT_COEF'), ('learning_rate', 'D_LEARNING_RATE'),
        ('forecast_mode', 'D_FORECAST_MODE'), ('lead_time', 'D_LEAD_TIME'),
        ('n_forecast_weeks', 'D_N_FORECAST_WEEKS'), ('n_steps', 'D_N_STEPS'),
        ('batch_size', 'D_BATCH_SIZE'),
    ]:
        assert getattr(ft, ft_attr) == getattr(cfg, cfg_attr), (
            f'{ft_attr} ({getattr(ft, ft_attr)}) drifted from '
            f'TrainingConfig.{cfg_attr} ({getattr(cfg, cfg_attr)})')

    args = ft.parse_args([])
    for name in ('gamma', 'gae_lambda', 'clip_range', 'ent_coef', 'forecast_mode'):
        assert hasattr(args, name), f'--{name.replace("_", "-")} is not wired into parse_args'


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
