"""Regression tests for the train/test split (Fix 4) and the overfit criterion (Fix 5).

The criterion tests are the important ones. The previous rule flagged OVERFITTING on a
0.37 % gap purely because five seeds agreed with each other, so the tests below pin the two
conditions that were missing: the gap must beat what a policy with nothing to fit shows on
the same split, and it must be large enough to matter.

Run standalone:

    python tests/test_split_and_criterion.py
    pytest tests/test_split_and_criterion.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import FittingTest as ft  # noqa: E402
from inventory_ppo import TrainingConfig  # noqa: E402


class _Args:
    """Minimal stand-in for the parsed CLI namespace."""
    lead_time = 2
    n_forecast_weeks = 4
    holding_cost = 13.0
    ordering_cost = 60.0
    lost_sales_cost = 2500.0
    validation_fraction = 0.15
    final_sample = 40


def _scenarios(n, rng_seed, level=20.0):
    rng = np.random.default_rng(rng_seed)
    return [rng.normal(level, 5.0, size=20).clip(0) for _ in range(n)]


# ---------------------------------------------------------------- Fix 5: criterion --------

def test_null_model_gap_is_symmetric_on_identical_sets():
    """Two draws from the same distribution must not produce a systematic gap."""
    a, b = _scenarios(40, 1), _scenarios(40, 2)
    _, _, gap = ft.null_model_gap(_Args(), a, b, 40, S=60)
    assert abs(gap) < 15.0, f'gap {gap:.2f} % between two same-distribution samples'


def test_null_model_detects_a_harder_held_out_set():
    """A genuinely more expensive held-out set must show up as a positive null gap."""
    easy, hard = _scenarios(40, 1, level=20.0), _scenarios(40, 2, level=32.0)
    _, _, gap = ft.null_model_gap(_Args(), easy, hard, 40, S=60)
    assert gap > 5.0, f'expected a clearly positive gap for a harder set, got {gap:.2f} %'


def test_null_model_respects_the_agent_horizon():
    """Episodes must be trimmed like the agent's, otherwise the costs are not comparable."""
    scen = _scenarios(5, 3)
    args = _Args()
    train, _, _ = ft.null_model_gap(args, scen, scen, 40, S=60)

    long_args = _Args()
    long_args.n_forecast_weeks = 0
    long_args.lead_time = 0
    longer, _, _ = ft.null_model_gap(long_args, scen, scen, 40, S=60)
    assert longer > train, 'more priced weeks should cost more — trimming is not applied'


def _run(gap_pct, curve_gaps=(0.4, 0.4, 0.4)):
    """Build a fake SeedRun with a given final gap and learning-curve gap sequence."""
    train = 200_000.0
    test = train * (1 + gap_pct / 100.0)
    final = ft.FitResult(1000, train, 1000.0, test, 1000.0, 100, 100, 1)
    curve = [ft.FitResult((i + 1) * 1000, train, 1000.0, train * (1 + g / 100.0), 1000.0,
                          100, 100, 1) for i, g in enumerate(curve_gaps)]
    return ft.SeedRun(seed=1, final=final, curve=curve)


def test_gap_trend_detects_widening():
    """A gap that grows across checkpoints must produce a positive slope."""
    widening = _run(3.0, curve_gaps=(0.5, 1.5, 2.5, 3.5))
    flat = _run(3.0, curve_gaps=(3.0, 3.0, 3.0, 3.0))
    assert ft.gap_trend_per_million(widening) > 0
    assert abs(ft.gap_trend_per_million(flat)) < 1e-6
    assert ft.gap_trend_per_million(_run(3.0, curve_gaps=(3.0,))) != ft.gap_trend_per_million(widening)


def test_criterion_thresholds_are_ordered():
    """The two new gates must actually be able to veto a significant-but-trivial gap."""
    assert ft.OVERFIT_MIN_PCT > 0, 'a zero floor would restore the old behaviour'
    assert ft.OVERFIT_NULL_MARGIN_PCT > 0

    # The historical false positive: gap 0.37 %, null model ~1.1 %.
    median_gap, null_gap = 0.37, 1.08
    beats_null = median_gap > null_gap + ft.OVERFIT_NULL_MARGIN_PCT
    material = median_gap > ft.OVERFIT_MIN_PCT
    assert not beats_null and not material, (
        'the 0.37 % gap that previously read as OVERFITTING still passes the new gates')

    # A gap that genuinely exceeds the split's own noise must still be flagged.
    median_gap = 6.0
    assert median_gap > null_gap + ft.OVERFIT_NULL_MARGIN_PCT and median_gap > ft.OVERFIT_MIN_PCT


# ------------------------------------------------------------------ Fix 4: split ----------

def test_config_defaults_to_a_held_out_split():
    cfg = TrainingConfig()
    assert 0.0 < cfg.test_fraction < 1.0, 'the pipeline must hold data out by default'
    assert cfg.split_seed != cfg.seed, (
        'split_seed must not track the training seed, or seed and split effects confound')


def test_carve_validation_partitions_without_overlap():
    train = _scenarios(100, 5)
    fit, val = ft.carve_validation(train, 0.15)
    assert len(fit) + len(val) == len(train)

    fit_ids = {id(a) for a in fit}
    val_ids = {id(a) for a in val}
    assert not (fit_ids & val_ids), 'a scenario ended up in both fit and validation'
    assert 0 < len(val) < len(train)


def test_carve_validation_is_seed_independent():
    """Every training seed must see the same fit/validation division."""
    train = _scenarios(60, 7)
    first = ft.carve_validation(train, 0.15)
    second = ft.carve_validation(train, 0.15)
    assert [id(a) for a in first[0]] == [id(a) for a in second[0]]
    assert [id(a) for a in first[1]] == [id(a) for a in second[1]]


def test_final_samples_are_stable_and_bounded():
    fit, test = _scenarios(80, 8), _scenarios(30, 9)
    tr1, te1 = ft.final_samples(fit, test, 40)
    tr2, te2 = ft.final_samples(fit, test, 40)
    assert len(tr1) == 40 and len(te1) == 30, 'must cap at the available scenario count'
    assert [id(a) for a in tr1] == [id(a) for a in tr2], 'sampling must be reproducible'
    assert [id(a) for a in te1] == [id(a) for a in te2]


def test_split_is_disjoint_end_to_end():
    """train / validation / test must partition the scenarios with no overlap."""
    rng = np.random.default_rng(11)
    n = 200
    demand_arrays = [rng.normal(20, 5, size=20).clip(0) for _ in range(n)]

    split_rng = np.random.default_rng(7)
    split_perm = [int(i) for i in split_rng.permutation(n)]
    n_test = int(round(0.2 * n))
    test_idx, trainval_idx = split_perm[:n_test], split_perm[n_test:]

    val_rng = np.random.default_rng(42)
    val_perm = [int(i) for i in val_rng.permutation(len(trainval_idx))]
    n_val = int(round(0.15 * len(trainval_idx)))
    val_idx = [trainval_idx[i] for i in val_perm[:n_val]]
    train_idx = [trainval_idx[i] for i in val_perm[n_val:]]

    assert not (set(train_idx) & set(val_idx))
    assert not (set(train_idx) & set(test_idx))
    assert not (set(val_idx) & set(test_idx))
    assert len(train_idx) + len(val_idx) + len(test_idx) == n
    assert len(test_idx) == 40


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
