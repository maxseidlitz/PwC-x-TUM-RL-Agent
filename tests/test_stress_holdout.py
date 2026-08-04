"""Regression tests for the stress holdout (Fix 6, option B).

The transforms are deterministic functions of held-out scenarios, so they can be tested
exactly: level shifts must move the mean by their factor, the volatility transform must
widen the spread without moving the level, and nothing may go negative or mutate its input.
The cost-side test pins the economic sanity check — more demand must cost a fixed policy
more — since that reference is what the agent's robustness is judged against.

Run standalone:

    python tests/test_stress_holdout.py
    pytest tests/test_stress_holdout.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import FittingTest as ft  # noqa: E402


class _Args:
    lead_time = 2
    n_forecast_weeks = 4
    holding_cost = 13.0
    ordering_cost = 60.0
    lost_sales_cost = 2500.0


def _scenarios(n=20, seed=0, level=20.0, spread=5.0):
    rng = np.random.default_rng(seed)
    return [rng.normal(level, spread, size=30).clip(0) for _ in range(n)]


def test_level_transforms_scale_the_mean_exactly():
    scen = _scenarios()
    sets = ft.build_stress_sets(scen)
    for orig, up, down in zip(scen, sets['level_up_30'], sets['level_down_30']):
        assert np.isclose(up.mean(), orig.mean() * 1.3)
        assert np.isclose(down.mean(), orig.mean() * 0.7)
        assert len(up) == len(down) == len(orig)


def test_vol_transform_widens_spread_but_keeps_the_level():
    # High level, tight spread: amplified deviations stay far from zero, so the clip never
    # fires and the identity is exact.
    scen = _scenarios(level=50.0, spread=3.0)
    sets = ft.build_stress_sets(scen)
    for orig, vol in zip(scen, sets['vol_up_50']):
        assert np.isclose(vol.mean(), orig.mean(), rtol=1e-9)
        assert np.isclose(vol.std(), orig.std() * 1.5, rtol=1e-9)


def test_vol_transform_clipping_biases_upward_only_slightly():
    """Where amplification would go negative, the clip floors it at zero.

    That is intended — negative demand is meaningless — but it nudges the mean upward, so
    this pins that the distortion stays small rather than silently growing if the transform
    is ever changed.
    """
    scen = _scenarios(level=20.0, spread=5.0)     # ~25 % of these scenarios hit the clip
    sets = ft.build_stress_sets(scen)
    for orig, vol in zip(scen, sets['vol_up_50']):
        drift = (vol.mean() - orig.mean()) / orig.mean()
        # Lower bound allows float error on clip-free scenarios (drift is then exactly 0).
        assert -1e-9 <= drift < 0.02, f'clip drifted the mean by {drift:+.2%}'
        assert vol.std() > orig.std(), 'spread must still widen despite clipping'


def test_transforms_never_go_negative():
    # Near-zero demand with high spread forces the vol transform into clipping territory.
    scen = _scenarios(level=3.0, spread=6.0, seed=4)
    for name, stressed in ft.build_stress_sets(scen).items():
        for s in stressed:
            assert (s >= 0).all(), f'{name} produced negative demand'


def test_transforms_do_not_mutate_inputs():
    scen = _scenarios(n=5, seed=7)
    copies = [s.copy() for s in scen]
    ft.build_stress_sets(scen)
    for orig, cop in zip(scen, copies):
        assert np.array_equal(orig, cop), 'a transform mutated its input scenario'


def test_transforms_are_deterministic():
    scen = _scenarios(n=5, seed=8)
    a, b = ft.build_stress_sets(scen), ft.build_stress_sets(scen)
    for name in ft.STRESS_TRANSFORMS:
        for x, y in zip(a[name], b[name]):
            assert np.array_equal(x, y)


def test_fixed_policy_costs_more_under_demand_surge():
    """The base-stock reference must react economically sensibly to the shift."""
    scen = _scenarios(n=15, seed=9)
    sets = ft.build_stress_sets(scen)
    base = ft.fixed_base_stock_cost(_Args(), scen, 40, S=60)
    surge = ft.fixed_base_stock_cost(_Args(), sets['level_up_30'], 40, S=60)
    assert surge > base, (
        f'surge cost {surge:,.0f} <= base cost {base:,.0f} — reference is not credible')


def test_every_transform_is_reported():
    """The summary structure must cover each declared transform (no silent drops)."""
    scen = _scenarios(n=4, seed=10)
    sets = ft.build_stress_sets(scen)
    assert set(sets) == set(ft.STRESS_TRANSFORMS)
    assert all(len(v) == len(scen) for v in sets.values())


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
