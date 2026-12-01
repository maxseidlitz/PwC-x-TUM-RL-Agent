#!/usr/bin/env python3
"""Slide-ready PPO vs classical-policy tables.

Single combo (default: Strawberry @ Lissabon, seed 42, lead-time corrected):

    python diagnostics/benchmark_slides.py

Median Δ% over all combos in a seed-42 sweep:

    python diagnostics/benchmark_slides.py --median-delta
    python diagnostics/benchmark_slides.py --median-delta \\
        --runs-dir runs_lt_corrected --date 2026-08-05 --seed 42
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
UI_DIR = ROOT / 'ui'
for _p in (ROOT, UI_DIR, ROOT / 'diagnostics'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dashboard import (  # noqa: E402
    _best_realizable_baseline,
    _cost_breakdown,
    build_cost_breakdown_df,
    build_policy_comparison_df,
    ppo_kpis_for_table,
)
from run_loader import load_run  # noqa: E402
from seed42_overview import find_seed_runs  # noqa: E402
from tum_theme import (  # noqa: E402
    BG,
    FONT_FAMILY_PLOTLY,
    MUTED,
    TUM_BLUE,
    TUM_BLUE_DARK,
    TUM_BLUE_LIGHT,
    TUM_GRAY_DARK,
    WIN_BG,
    WIN_TEXT,
)

DEFAULT_RUN = (
    ROOT / 'runs_lt_corrected'
    / '2026-08-05_124406_ice-cream-strawberry-flavor__logistics-hub-lissabon__seed42'
)
LOGO_PATH = UI_DIR / 'assets' / 'tum_logo_blue.png'
PPO_FILL = '#D6E8F7'
PPO_TEXT = TUM_BLUE_DARK
ORACLE_FILL = WIN_BG
ORACLE_TEXT = WIN_TEXT
ALT_FILL = '#F7FAFC'
DELTA_GOOD = WIN_TEXT
DELTA_BAD = '#C62828'

SLIDE_POLICY_LABELS = {
    'oracle': 'Perfect-Foresight Oracle *',
    'forecast_order_up_to': 'Forecast Order-up-to',
    'sl_999': 'Base Stock (99.9% SL)',
    'ppo': 'PPO Agent (RL)',
    'sl_newsvendor': 'Base Stock (Cost-Optimal, 99.5% SL)',
    'ewma_order_up_to': 'EWMA Order-up-to',
    'sl_95': 'Base Stock (95% SL)',
    'sl_90': 'Base Stock (90% SL)',
    'best_realizable': 'Best realizable baseline **',
}

KPI_DELTA_COLS = [
    ('Total Cost (€)', 'Median Δ% Cost', True),
    ('Service Level (%)', 'Median Δ% SL', False),
    ('Total Ordered', 'Median Δ% Ordered', True),
    ('Avg Inventory', 'Median Δ% Inventory', True),
]
COST_DELTA_COLS = [
    ('Holding', 'Median Δ% Holding', True),
    ('Ordering', 'Median Δ% Ordering', True),
    ('Lost Sales', 'Median Δ% Lost Sales', True),
    ('Controllable (H+L)', 'Median Δ% Control. (H+L)', True),
]


def _fmt_timesteps(n: int) -> str:
    if n >= 1_000_000 and n % 1_000_000 == 0:
        return f'{n // 1_000_000}M'
    if n >= 1_000:
        return f'{n:,}'
    return str(n)


def _fmt_cost_delta(delta: float) -> str:
    if abs(delta) >= 1000:
        return f'{delta / 1000:+.0f}k'
    return f'{delta:+,.0f}'


def _slide_policy_name(raw: str, is_ppo: bool, is_oracle: bool, is_best: bool) -> str:
    if is_ppo:
        name = 'PPO Agent (RL)'
    else:
        name = raw.replace(' [theoretical]', '').replace(' (perfect foresight)', '')
    if is_oracle:
        name += ' *'
    if is_best:
        name += ' **'
    return name


def _row_flags(policy: str, best_label: str) -> tuple[bool, bool, bool]:
    is_ppo = policy.startswith('PPO Agent')
    is_oracle = 'Oracle' in policy
    is_best = (not is_ppo) and (best_label in policy) and ('Oracle' not in policy)
    # best_label is e.g. "Base Stock (99.9% SL)" — match without requiring S=
    if not is_best and not is_ppo and best_label:
        is_best = policy.startswith(best_label) and 'theoretical' not in policy.lower()
    return is_ppo, is_oracle, is_best


def build_ordered_frames(run) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cfg = run.config
    ppo = ppo_kpis_for_table(
        cfg['total_cost'], cfg['service_level'],
        cfg['total_ordered'], cfg['avg_inventory'],
    )
    policy_df = build_policy_comparison_df(ppo, run.base_stock_results)
    cost_df = build_cost_breakdown_df(run.records, run.base_stock_results)

    best = _best_realizable_baseline(run.base_stock_results)
    best_label = (best or {}).get('label') or ''
    best_kpis = (best or {}).get('kpis') or {}

    merged = policy_df.merge(cost_df, on='Policy', how='left')
    merged = merged.sort_values('Total Cost (€)').reset_index(drop=True)

    names, ppo_mask, oracle_mask, best_mask = [], [], [], []
    for raw in merged['Policy']:
        is_ppo, is_oracle, is_best = _row_flags(raw, best_label)
        names.append(_slide_policy_name(raw, is_ppo, is_oracle, is_best))
        ppo_mask.append(is_ppo)
        oracle_mask.append(is_oracle)
        best_mask.append(is_best)

    merged['#'] = range(len(merged))
    merged['Policy'] = names
    meta = {
        'product': run.summary.product,
        'location': run.summary.location,
        'seed': cfg.get('seed'),
        'timesteps': int(cfg.get('timesteps') or 0),
        'held_out': bool((cfg.get('split') or {}).get('kpis_are_held_out')),
        'best_label': best_label,
        'best_S': (best or {}).get('S'),
        'ppo_mask': ppo_mask,
        'oracle_mask': oracle_mask,
        'best_mask': best_mask,
        'ppo_cost': float(ppo['Total Cost (€)']),
        'ppo_sl': float(ppo['Service Level (%)']),
        'ppo_inv': float(ppo['Avg Inventory']),
        'bl_cost': float(best_kpis.get('Total Cost (€)', float('nan'))),
        'bl_sl': float(best_kpis.get('Service Level (%)', float('nan'))),
        'bl_inv': float(best_kpis.get('Avg Inventory', float('nan'))),
    }
    kpi_cols = ['#', 'Policy', 'Total Cost (€)', 'Service Level (%)',
                'Total Ordered', 'Avg Inventory']
    cost_cols = ['#', 'Policy', 'Holding', 'Ordering', 'Lost Sales',
                 'Controllable (H+L)']
    return merged[kpi_cols].copy(), merged[cost_cols].copy(), meta


def _cell_colors(n_rows: int, n_cols: int, ppo_mask, oracle_mask) -> list[list[str]]:
    fills = []
    for i in range(n_rows):
        if oracle_mask[i]:
            fills.append(ORACLE_FILL)
        elif ppo_mask[i]:
            fills.append(PPO_FILL)
        else:
            fills.append('#FFFFFF' if i % 2 == 0 else ALT_FILL)
    return [fills] * n_cols


def _font_colors(n_rows: int, n_cols: int, ppo_mask, oracle_mask, bold_col: int | None = 1):
    colors = []
    for c in range(n_cols):
        col = []
        for i in range(n_rows):
            if oracle_mask[i]:
                col.append(ORACLE_TEXT)
            elif ppo_mask[i]:
                col.append(PPO_TEXT)
            else:
                col.append(TUM_GRAY_DARK)
        colors.append(col)
    return colors


def _format_kpi_cells(df: pd.DataFrame) -> list[list]:
    cells = [df['#'].tolist(), df['Policy'].tolist()]
    cells.append([f'{v:,.2f}' for v in df['Total Cost (€)']])
    cells.append([f'{v:.2f}' for v in df['Service Level (%)']])
    cells.append([f'{int(v):,}' for v in df['Total Ordered']])
    cells.append([f'{v:.2f}' for v in df['Avg Inventory']])
    return cells


def _format_cost_cells(df: pd.DataFrame) -> list[list]:
    cells = [df['#'].tolist(), df['Policy'].tolist()]
    for col in ['Holding', 'Ordering', 'Lost Sales', 'Controllable (H+L)']:
        cells.append([f'€ {v:,.0f}' for v in df[col]])
    return cells


def _add_header(fig: go.Figure, title: str, meta: dict, y_title: float = 0.96):
    if meta.get('subtitle'):
        subtitle = meta['subtitle']
    else:
        scope = 'held-out test scenarios' if meta.get('held_out') else 'in-sample'
        subtitle = (
            f"{meta['product']}  ·  {meta['location']}"
            f"  ·  Seed {meta['seed']}  ·  {scope}"
        )
    badge = meta.get('badge') or f"Timesteps: {_fmt_timesteps(int(meta.get('timesteps') or 0))}"
    fig.add_annotation(
        text=title, xref='paper', yref='paper',
        x=0.0, y=y_title, xanchor='left', yanchor='top', showarrow=False,
        font=dict(size=22, color=TUM_BLUE_DARK, family=FONT_FAMILY_PLOTLY),
    )
    fig.add_annotation(
        text=subtitle, xref='paper', yref='paper',
        x=0.0, y=y_title - 0.055, xanchor='left', yanchor='top', showarrow=False,
        font=dict(size=13, color=MUTED, family=FONT_FAMILY_PLOTLY),
    )
    fig.add_annotation(
        text=f'<b>{badge}</b>', xref='paper', yref='paper',
        x=0.82, y=y_title - 0.005, xanchor='right', yanchor='top', showarrow=False,
        bgcolor=TUM_BLUE, borderpad=8,
        font=dict(size=14, color='white', family=FONT_FAMILY_PLOTLY),
    )
    if LOGO_PATH.exists():
        fig.add_layout_image(dict(
            source=Image.open(LOGO_PATH),
            xref='paper', yref='paper',
            x=1.0, y=1.0, sizex=0.10, sizey=0.10,
            xanchor='right', yanchor='top',
        ))


def _table_trace(header: list[str], cells: list[list], fills, fonts,
                 y_domain=(0.22, 0.82)) -> go.Table:
    return go.Table(
        domain=dict(x=[0.0, 1.0], y=list(y_domain)),
        columnwidth=[4, 38, 16, 16, 16, 16],
        header=dict(
            values=[f'<b>{h}</b>' for h in header],
            fill_color=TUM_BLUE_DARK,
            font=dict(color='white', size=13, family=FONT_FAMILY_PLOTLY),
            align=['center', 'left'] + ['right'] * (len(header) - 2),
            height=36,
        ),
        cells=dict(
            values=cells,
            fill_color=fills,
            font=dict(color=fonts, size=13, family=FONT_FAMILY_PLOTLY),
            align=['center', 'left'] + ['right'] * (len(header) - 2),
            height=32,
        ),
    )


def build_kpi_slide(df: pd.DataFrame, meta: dict) -> go.Figure:
    header = ['#', 'Policy', 'Total Cost (€)', 'Service Level (%)',
              'Total Ordered', 'Avg Inventory']
    cells = _format_kpi_cells(df)
    fills = _cell_colors(len(df), len(header), meta['ppo_mask'], meta['oracle_mask'])
    fonts = _font_colors(len(df), len(header), meta['ppo_mask'], meta['oracle_mask'])
    fig = go.Figure(data=[_table_trace(header, cells, fills, fonts)])
    _add_header(fig, 'RESULTS AND BENCHMARK COMPARISON: PPO vs. Classical Inventory Policies', meta)

    d_cost = meta['ppo_cost'] - meta['bl_cost']
    d_sl = meta['ppo_sl'] - meta['bl_sl']
    d_inv = meta['ppo_inv'] - meta['bl_inv']
    cards = [
        (_fmt_cost_delta(d_cost), 'Cost / PPO vs best realizable baseline'),
        (f'{d_sl:+.2f}', 'Service Level / PPO vs best realizable baseline'),
        (f'{d_inv:+.1f}', 'Average inventory / PPO vs best realizable baseline'),
    ]
    xs = [0.02, 0.35, 0.68]
    for x0, (value, label) in zip(xs, cards):
        fig.add_shape(
            type='rect', xref='paper', yref='paper',
            x0=x0, x1=x0 + 0.30, y0=0.035, y1=0.175,
            fillcolor=TUM_BLUE_LIGHT, line=dict(width=0),
        )
        fig.add_annotation(
            text=f'<b>{value}</b>', xref='paper', yref='paper',
            x=x0 + 0.15, y=0.145, xanchor='center', yanchor='middle',
            showarrow=False,
            font=dict(size=26, color=TUM_BLUE_DARK, family=FONT_FAMILY_PLOTLY),
        )
        fig.add_annotation(
            text=label, xref='paper', yref='paper',
            x=x0 + 0.15, y=0.065, xanchor='center', yanchor='middle',
            showarrow=False,
            font=dict(size=11, color=MUTED, family=FONT_FAMILY_PLOTLY),
        )

    fig.add_annotation(
        text='* The oracle uses hindsight knowledge of realized demand and is therefore not a '
             'deployable policy — it bounds the maximum achievable saving.<br>'
             f'** Best realizable baseline: {meta["best_label"]}'
             + (f' (S={int(meta["best_S"])})' if meta['best_S'] is not None else ''),
        xref='paper', yref='paper', x=0.0, y=0.205, xanchor='left', yanchor='top',
        showarrow=False, align='left',
        font=dict(size=11, color=MUTED, family=FONT_FAMILY_PLOTLY),
    )
    fig.update_layout(
        width=1920, height=1080, paper_bgcolor=BG, margin=dict(l=48, r=48, t=36, b=24),
    )
    return fig


def build_cost_slide(df: pd.DataFrame, meta: dict) -> go.Figure:
    header = ['#', 'Policy', 'Holding (€)', 'Ordering (€)', 'Lost Sales (€)',
              'Control. (H+L) (€)*']
    cells = _format_cost_cells(df)
    fills = _cell_colors(len(df), len(header), meta['ppo_mask'], meta['oracle_mask'])
    fonts = _font_colors(len(df), len(header), meta['ppo_mask'], meta['oracle_mask'])
    fig = go.Figure(data=[_table_trace(header, cells, fills, fonts, y_domain=(0.16, 0.82))])
    _add_header(fig, 'RESULTS AND BENCHMARK COMPARISON: Full Cost Breakdown', meta)
    fig.add_annotation(
        text='* "Control. (H+L)" = Controllable (Holding + Lost Sales). Ordering spend is driven by '
             'demand at a fixed unit price; holding and lost sales are the part a replenishment '
             'policy can actually move.<br>'
             '* The oracle uses hindsight knowledge of realized demand and is therefore not a '
             'deployable policy.  ** Best realizable baseline.',
        xref='paper', yref='paper', x=0.0, y=0.13, xanchor='left', yanchor='top',
        showarrow=False, align='left',
        font=dict(size=12, color=MUTED, family=FONT_FAMILY_PLOTLY),
    )
    fig.update_layout(
        width=1920, height=1080, paper_bgcolor=BG, margin=dict(l=48, r=48, t=36, b=24),
    )
    return fig


def _delta_pct(ppo: float, baseline: float) -> float:
    if baseline is None or float(baseline) == 0.0:
        return float('nan')
    return (float(ppo) - float(baseline)) / float(baseline) * 100.0


def _combo_policy_metrics(run) -> dict[str, dict[str, float]]:
    cfg = run.config
    ppo_kpis = ppo_kpis_for_table(
        cfg['total_cost'], cfg['service_level'],
        cfg['total_ordered'], cfg['avg_inventory'],
    )
    ppo_cost = _cost_breakdown(run.records)
    out = {'ppo': {**ppo_kpis, **ppo_cost}}
    for bs in run.base_stock_results or []:
        variant = bs.get('variant')
        if not variant:
            continue
        out[variant] = {**(bs.get('kpis') or {}), **_cost_breakdown(bs.get('records') or [])}
    best = _best_realizable_baseline(run.base_stock_results)
    if best:
        out['best_realizable'] = {
            **(best.get('kpis') or {}),
            **_cost_breakdown(best.get('records') or []),
        }
    return out


def build_median_delta_frames(run_paths: list[Path]):
    """Median Δ% of PPO vs each policy across combos. Δ% = (PPO − policy) / policy."""
    buckets = defaultdict(lambda: defaultdict(list))
    n = 0
    timesteps = 0
    held_out = True
    seed = 42
    for path in tqdm(run_paths, desc='Median Δ%'):
        run = load_run(path)
        n += 1
        timesteps = int(run.config.get('timesteps') or timesteps)
        held_out = held_out and bool((run.config.get('split') or {}).get('kpis_are_held_out'))
        seed = run.config.get('seed', seed)
        metrics = _combo_policy_metrics(run)
        ppo = metrics['ppo']
        for variant, vals in metrics.items():
            for key in ppo:
                buckets[variant][key].append(_delta_pct(ppo[key], vals.get(key)))

    def median_row(variant: str) -> dict:
        row = {'variant': variant, 'Policy': SLIDE_POLICY_LABELS.get(variant, variant)}
        for src, _, _ in KPI_DELTA_COLS + COST_DELTA_COLS:
            series = pd.Series(buckets[variant][src], dtype=float)
            row[src] = float(series.median()) if not series.empty else float('nan')
        return row

    variants = [v for v in SLIDE_POLICY_LABELS if v in buckets]
    df = pd.DataFrame([median_row(v) for v in variants])
    df = df.sort_values('Total Cost (€)', ascending=False).reset_index(drop=True)
    df['#'] = range(len(df))
    ppo_mask = [v == 'ppo' for v in df['variant']]
    oracle_mask = [v == 'oracle' for v in df['variant']]
    kpi_cols = ['#', 'Policy'] + [src for src, _, _ in KPI_DELTA_COLS]
    cost_cols = ['#', 'Policy'] + [src for src, _, _ in COST_DELTA_COLS]
    best = df.loc[df['variant'] == 'best_realizable']
    meta = {
        'n_combos': n,
        'seed': seed,
        'timesteps': timesteps,
        'held_out': held_out,
        'ppo_mask': ppo_mask,
        'oracle_mask': oracle_mask,
        'subtitle': (
            f'{n} product × location combos  ·  Seed {seed}  ·  lead-time corrected'
            f'  ·  {"held-out" if held_out else "in-sample"}'
            '  ·  Δ% = (PPO − policy) / policy'
        ),
        'badge': f'n = {n} combos',
        'median_vs_best_cost': float(best['Total Cost (€)'].iloc[0]) if len(best) else float('nan'),
        'median_vs_best_sl': float(best['Service Level (%)'].iloc[0]) if len(best) else float('nan'),
        'median_vs_best_inv': float(best['Avg Inventory'].iloc[0]) if len(best) else float('nan'),
        'lower_is_better': {src: low for src, _, low in KPI_DELTA_COLS + COST_DELTA_COLS},
    }
    return df[kpi_cols].copy(), df[cost_cols].copy(), meta


def _fmt_delta(v) -> str:
    if pd.isna(v):
        return '—'
    if abs(v) >= 1000:
        return f'{v:+,.0f}%'
    return f'{v:+.2f}%'


def _format_delta_cells(df: pd.DataFrame, value_cols: list[str]) -> list[list]:
    cells = [df['#'].tolist(), df['Policy'].tolist()]
    for col in value_cols:
        cells.append([_fmt_delta(v) for v in df[col]])
    return cells


def _delta_font_colors(df: pd.DataFrame, value_cols: list[str], meta: dict) -> list[list[str]]:
    ppo_mask = meta['ppo_mask']
    oracle_mask = meta['oracle_mask']
    lower_map = meta['lower_is_better']
    n = len(df)
    row_colors = []
    for i in range(n):
        if oracle_mask[i]:
            row_colors.append(ORACLE_TEXT)
        elif ppo_mask[i]:
            row_colors.append(PPO_TEXT)
        else:
            row_colors.append(TUM_GRAY_DARK)
    out = [row_colors, row_colors]
    for col in value_cols:
        col_colors = []
        lower_better = lower_map.get(col, True)
        for i, v in enumerate(df[col]):
            if oracle_mask[i]:
                col_colors.append(ORACLE_TEXT)
            elif ppo_mask[i]:
                col_colors.append(PPO_TEXT)
            elif pd.isna(v) or abs(v) < 0.005:
                col_colors.append(TUM_GRAY_DARK)
            else:
                ppo_better = (v < 0) if lower_better else (v > 0)
                col_colors.append(DELTA_GOOD if ppo_better else DELTA_BAD)
        out.append(col_colors)
    return out


def build_median_kpi_slide(df: pd.DataFrame, meta: dict) -> go.Figure:
    value_cols = [src for src, _, _ in KPI_DELTA_COLS]
    header = ['#', 'Policy'] + [lab for _, lab, _ in KPI_DELTA_COLS]
    cells = _format_delta_cells(df, value_cols)
    fills = _cell_colors(len(df), len(header), meta['ppo_mask'], meta['oracle_mask'])
    fonts = _delta_font_colors(df, value_cols, meta)
    fig = go.Figure(data=[_table_trace(header, cells, fills, fonts, y_domain=(0.22, 0.82))])
    _add_header(
        fig,
        'RESULTS AND BENCHMARK COMPARISON: PPO vs. Classical Policies (Median Δ%)',
        meta,
    )
    cards = [
        (f'{meta["median_vs_best_cost"]:+.2f}%', 'Median Δ% Cost / vs best realizable baseline'),
        (f'{meta["median_vs_best_sl"]:+.2f}%', 'Median Δ% Service Level / vs best realizable baseline'),
        (f'{meta["median_vs_best_inv"]:+.2f}%', 'Median Δ% Inventory / vs best realizable baseline'),
    ]
    xs = [0.02, 0.35, 0.68]
    for x0, (value, label) in zip(xs, cards):
        fig.add_shape(
            type='rect', xref='paper', yref='paper',
            x0=x0, x1=x0 + 0.30, y0=0.035, y1=0.175,
            fillcolor=TUM_BLUE_LIGHT, line=dict(width=0),
        )
        fig.add_annotation(
            text=f'<b>{value}</b>', xref='paper', yref='paper',
            x=x0 + 0.15, y=0.145, xanchor='center', yanchor='middle',
            showarrow=False,
            font=dict(size=26, color=TUM_BLUE_DARK, family=FONT_FAMILY_PLOTLY),
        )
        fig.add_annotation(
            text=label, xref='paper', yref='paper',
            x=x0 + 0.15, y=0.065, xanchor='center', yanchor='middle',
            showarrow=False,
            font=dict(size=11, color=MUTED, family=FONT_FAMILY_PLOTLY),
        )
    fig.add_annotation(
        text='Negative Cost / Ordered / Inventory = PPO lower than that policy. Positive SL = PPO higher.<br>'
             '* Oracle (and Forecast Order-up-to) use realized demand — not deployable.  '
             '** Best realizable baseline is chosen per combo by lowest cost among non-theoretical policies. '
             'S varies by combo.',
        xref='paper', yref='paper', x=0.0, y=0.205, xanchor='left', yanchor='top',
        showarrow=False, align='left',
        font=dict(size=11, color=MUTED, family=FONT_FAMILY_PLOTLY),
    )
    fig.update_layout(
        width=1920, height=1080, paper_bgcolor=BG, margin=dict(l=48, r=48, t=36, b=24),
    )
    return fig


def build_median_cost_slide(df: pd.DataFrame, meta: dict) -> go.Figure:
    value_cols = [src for src, _, _ in COST_DELTA_COLS]
    header = ['#', 'Policy'] + [lab for _, lab, _ in COST_DELTA_COLS]
    cells = _format_delta_cells(df, value_cols)
    fills = _cell_colors(len(df), len(header), meta['ppo_mask'], meta['oracle_mask'])
    fonts = _delta_font_colors(df, value_cols, meta)
    fig = go.Figure(data=[_table_trace(header, cells, fills, fonts, y_domain=(0.16, 0.82))])
    _add_header(
        fig,
        'RESULTS AND BENCHMARK COMPARISON: Cost Breakdown (Median Δ%)',
        meta,
    )
    fig.add_annotation(
        text='Δ% = (PPO − policy) / policy, median over all combos. Negative = PPO cheaper on that cost block.<br>'
             '* Control. (H+L) = Holding + Lost Sales. Oracle uses hindsight and is not deployable.  '
             '** Best realizable baseline is combo-specific.',
        xref='paper', yref='paper', x=0.0, y=0.13, xanchor='left', yanchor='top',
        showarrow=False, align='left',
        font=dict(size=12, color=MUTED, family=FONT_FAMILY_PLOTLY),
    )
    fig.update_layout(
        width=1920, height=1080, paper_bgcolor=BG, margin=dict(l=48, r=48, t=36, b=24),
    )
    return fig


def write_median_delta_slides(out_dir: Path, runs_dir: Path, date: str, seed: int):
    run_paths = find_seed_runs(runs_dir, date, seed)
    if not run_paths:
        raise SystemExit(f'No matching runs under {runs_dir}')
    kpi_df, cost_df, meta = build_median_delta_frames(run_paths)
    out_dir.mkdir(parents=True, exist_ok=True)
    kpi_path = out_dir / 'median_delta_policy.png'
    cost_path = out_dir / 'median_delta_cost_breakdown.png'
    build_median_kpi_slide(kpi_df, meta).write_image(str(kpi_path), scale=2)
    build_median_cost_slide(cost_df, meta).write_image(str(cost_path), scale=2)
    kpi_df.to_csv(out_dir / 'median_delta_policy.csv', index=False)
    cost_df.to_csv(out_dir / 'median_delta_cost_breakdown.csv', index=False)
    print(f'{meta["n_combos"]} combos  seed={meta["seed"]}')
    print(kpi_df.to_string(index=False))
    print()
    print(cost_df.to_string(index=False))
    print(f'Wrote {kpi_path}')
    print(f'Wrote {cost_path}')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--median-delta', action='store_true',
                   help='Median Δ%% over all combos instead of one run')
    p.add_argument('--runs-dir', type=Path,
                   default=ROOT / 'runs_lt_corrected')
    p.add_argument('--date', default='2026-08-05')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--run', type=Path, default=DEFAULT_RUN,
                   help='Run directory with records.json (single-combo mode)')
    p.add_argument('--out', type=Path, default=None,
                   help='Output directory (default: reports/<date>_seed42_lt_corrected/slides)')
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out or (ROOT / 'reports' / '2026-08-05_seed42_lt_corrected' / 'slides')
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    if args.median_delta:
        runs_dir = args.runs_dir if args.runs_dir.is_absolute() else ROOT / args.runs_dir
        write_median_delta_slides(out_dir, runs_dir, args.date, args.seed)
        return

    run_dir = args.run if args.run.is_absolute() else ROOT / args.run
    if not (run_dir / 'records.json').exists():
        raise SystemExit(f'No records.json in {run_dir}')
    out_dir.mkdir(parents=True, exist_ok=True)

    run = load_run(run_dir)
    kpi_df, cost_df, meta = build_ordered_frames(run)

    kpi_path = out_dir / 'policy_comparison.png'
    cost_path = out_dir / 'cost_breakdown.png'
    build_kpi_slide(kpi_df, meta).write_image(str(kpi_path), scale=2)
    build_cost_slide(cost_df, meta).write_image(str(cost_path), scale=2)
    kpi_df.to_csv(out_dir / 'policy_comparison.csv', index=False)
    cost_df.to_csv(out_dir / 'cost_breakdown.csv', index=False)

    print(f'Run : {run_dir.name}')
    print(f'{meta["product"]} @ {meta["location"]}  seed={meta["seed"]}  '
          f'timesteps={meta["timesteps"]:,}')
    print(kpi_df.to_string(index=False))
    print()
    print(f'PPO vs {meta["best_label"]}: '
          f'cost {_fmt_cost_delta(meta["ppo_cost"] - meta["bl_cost"])}  '
          f'SL {meta["ppo_sl"] - meta["bl_sl"]:+.2f} pp  '
          f'inv {meta["ppo_inv"] - meta["bl_inv"]:+.1f}')
    print(f'Wrote {kpi_path}')
    print(f'Wrote {cost_path}')


if __name__ == '__main__':
    main()
