#!/usr/bin/env python3
"""Seed-42 report overview: PPO vs best realizable baseline across all combos.

Builds static Plotly PNGs + a summary table from named runs under runs/:

    python diagnostics/seed42_overview.py
    python diagnostics/seed42_overview.py --date 2026-08-05 --seed 42 \\
        --out reports/2026-08-05_seed42

    # Lead-time corrected runs (demand overlay on detail PNGs):
    python diagnostics/seed42_overview.py \\
        --runs-dir runs_lt_corrected --date 2026-08-05 --seed 42 \\
        --out reports/2026-08-05_seed42_lt_corrected

Per combo the comparison baseline is the cost-best *realizable* policy
(theoretical=False), i.e. Oracle / Forecast Order-up-to are excluded.

Detail PNGs use ``build_demand_overlay_figure`` (Actual demand on orders + costs,
PPO weeks only, shared units scale on the cost-panel right axis).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
UI_DIR = ROOT / 'ui'
for _p in (ROOT, UI_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dashboard import (  # noqa: E402
    _cost_breakdown,
    build_demand_overlay_figure,
)
from run_loader import load_run  # noqa: E402
from tum_theme import (  # noqa: E402
    BG,
    C_HLD,
    C_LST,
    C_ORC,
    FONT_FAMILY_PLOTLY,
    GRID,
    MUTED,
    PANEL,
    TEXT,
    TUM_BLUE,
    TUM_BLUE_DARK,
)

KPI_TOTAL = 'Total Cost (€)'
KPI_SL = 'Service Level (%)'
KPI_ORDERED = 'Total Ordered'
KPI_INV = 'Avg Inventory'


def _slug(text: str) -> str:
    s = text.strip().lower()
    s = re.sub(r'[^a-z0-9]+', '-', s)
    return s.strip('-') or 'x'


def _combo_key(product: str, location: str) -> tuple[str, str]:
    return product.strip(), location.strip()


def find_seed_runs(runs_dir: Path, date: str, seed: int) -> list[Path]:
    """Named ice-cream runs for ``date`` + ``seed``; newest wins per combo."""
    pattern = f'{date}_*ice-cream*__seed{seed}'
    candidates = [p for p in runs_dir.glob(pattern) if p.is_dir() and (p / 'records.json').exists()]
    by_combo: dict[tuple[str, str], Path] = {}
    for path in sorted(candidates):
        try:
            run = load_run(path)
        except (OSError, ValueError, FileNotFoundError) as exc:
            print(f'  skip {path.name}: {exc}')
            continue
        key = _combo_key(run.summary.product, run.summary.location)
        # sorted ascending → later overwrite keeps newest timestamp prefix
        by_combo[key] = path
    return [by_combo[k] for k in sorted(by_combo)]


def best_realizable_baseline(base_stock_results: list) -> dict:
    realizable = [b for b in base_stock_results if not b.get('theoretical')]
    if not realizable:
        raise ValueError('No realizable baselines found')
    return min(realizable, key=lambda b: float(b['kpis'][KPI_TOTAL]))


def _ppo_kpis(config: dict) -> dict:
    return {
        KPI_TOTAL: float(config.get('total_cost', 0)),
        KPI_SL: float(config.get('service_level', 0)),
        KPI_ORDERED: float(config.get('total_ordered', 0)),
        KPI_INV: float(config.get('avg_inventory', 0)),
    }


def build_summary_rows(run_paths: list[Path]) -> pd.DataFrame:
    rows = []
    for path in tqdm(run_paths, desc='Loading runs'):
        run = load_run(path)
        best = best_realizable_baseline(run.base_stock_results)
        ppo = _ppo_kpis(run.config)
        ppo_bd = _cost_breakdown(run.records)
        bs_kpis = best['kpis']
        bs_bd = _cost_breakdown(best.get('records') or [])
        ppo_cost = float(ppo[KPI_TOTAL])
        bs_cost = float(bs_kpis[KPI_TOTAL])
        delta = ppo_cost - bs_cost
        delta_pct = (delta / bs_cost * 100.0) if bs_cost else float('nan')
        rows.append({
            'Product': run.summary.product,
            'Location': run.summary.location,
            'Run': path.name,
            'Best Baseline': best.get('label', best.get('variant')),
            'Best Baseline Variant': best.get('variant'),
            'PPO Total Cost (€)': round(ppo_cost, 2),
            'PPO Service Level (%)': round(float(ppo[KPI_SL]), 2),
            'PPO Total Ordered': int(ppo[KPI_ORDERED]),
            'PPO Avg Inventory': round(float(ppo[KPI_INV]), 2),
            'PPO Holding (€)': round(ppo_bd['Holding'], 2),
            'PPO Ordering (€)': round(ppo_bd['Ordering'], 2),
            'PPO Lost Sales (€)': round(ppo_bd['Lost Sales'], 2),
            'Baseline Total Cost (€)': round(bs_cost, 2),
            'Baseline Service Level (%)': round(float(bs_kpis[KPI_SL]), 2),
            'Baseline Total Ordered': int(bs_kpis[KPI_ORDERED]),
            'Baseline Avg Inventory': round(float(bs_kpis[KPI_INV]), 2),
            'Baseline Holding (€)': round(bs_bd['Holding'], 2),
            'Baseline Ordering (€)': round(bs_bd['Ordering'], 2),
            'Baseline Lost Sales (€)': round(bs_bd['Lost Sales'], 2),
            'Δ Cost (€)': round(delta, 2),
            'Δ Cost (%)': round(delta_pct, 2),
        })
    df = pd.DataFrame(rows)
    return df.sort_values(['Product', 'Location']).reset_index(drop=True)


BASELINE_SHORT = {
    'sl_90': '90% SL',
    'sl_95': '95% SL',
    'sl_newsvendor': 'NV 99.5%',
    'sl_999': '99.9% SL',
    'ewma_order_up_to': 'EWMA',
}


def _combo_label(row) -> str:
    prod = row['Product'].replace('Ice Cream ', '').replace(' Flavor', '')
    loc = row['Location'].replace('Logistics Hub ', '').replace('Production Factory ', '')
    return f'{prod} / {loc}'


def _baseline_short(row) -> str:
    variant = str(row.get('Best Baseline Variant', '') or '')
    if variant in BASELINE_SHORT:
        return BASELINE_SHORT[variant]
    label = str(row.get('Best Baseline', '') or variant)
    return label.replace('Base Stock (', '').replace(')', '')[:18]


def _combo_label_with_baseline(row) -> str:
    """Two-line x tick: combo + short baseline policy used for that bar."""
    return f'{_combo_label(row)}\n({_baseline_short(row)})'


def _layout(fig: go.Figure, title: str, height: int = 700, bottom: int = 160) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            x=0.5, xanchor='center',
            font=dict(size=16, color=TUM_BLUE_DARK, family=FONT_FAMILY_PLOTLY),
        ),
        height=height,
        paper_bgcolor=BG,
        plot_bgcolor=PANEL,
        font=dict(family=FONT_FAMILY_PLOTLY, size=11, color=TEXT),
        margin=dict(l=80, r=40, t=80, b=bottom),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0),
    )
    fig.update_xaxes(tickangle=55, gridcolor=GRID, tickfont=dict(size=9))
    fig.update_yaxes(gridcolor=GRID)
    return fig


def write_png(fig: go.Figure, path: Path, width: int = 1400, height: int = 900, scale: int = 2):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_image(str(path), width=width, height=height, scale=scale)


def build_summary_total_cost_fig(df: pd.DataFrame, seed: int) -> go.Figure:
    labels = [_combo_label_with_baseline(r) for _, r in df.iterrows()]
    bl_names = [_baseline_short(r) for _, r in df.iterrows()]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name='PPO', x=labels, y=df['PPO Total Cost (€)'],
        marker_color=TUM_BLUE,
    ))
    fig.add_trace(go.Bar(
        name='Best realizable baseline (policy on x-axis)',
        x=labels, y=df['Baseline Total Cost (€)'],
        marker_color='#F57C00',
        text=bl_names,
        textposition='outside',
        textfont=dict(size=8, color=MUTED),
        cliponaxis=False,
    ))
    fig.update_layout(barmode='group')
    fig.update_yaxes(title_text='Total Cost (€)')
    return _layout(
        fig,
        f'Seed {seed} · Total Cost — PPO vs Best Realizable Baseline'
        f'<br><sup style="color:{MUTED}">x-axis / orange labels = baseline policy used per combo</sup>',
        height=820,
        bottom=180,
    )


def build_summary_delta_fig(df: pd.DataFrame, seed: int) -> go.Figure:
    labels = [_combo_label_with_baseline(r) for _, r in df.iterrows()]
    bl_names = [_baseline_short(r) for _, r in df.iterrows()]
    colors = ['#2E7D32' if v < 0 else '#C62828' for v in df['Δ Cost (%)']]
    fig = go.Figure(go.Bar(
        x=labels, y=df['Δ Cost (%)'],
        marker_color=colors,
        name='Δ Cost (%)',
        text=bl_names,
        textposition='outside',
        textfont=dict(size=9, color=TEXT),
        cliponaxis=False,
        hovertemplate='%{x}<br>Δ Cost: %{y:.2f}%<br>Baseline: %{text}<extra></extra>',
    ))
    fig.add_hline(y=0, line_dash='dash', line_color=MUTED, line_width=1)
    fig.update_yaxes(title_text='Δ Cost (%)  (negative = PPO cheaper)')
    # Room above/below for outside text labels on tall bars
    y = df['Δ Cost (%)']
    pad = max(5.0, (y.max() - y.min()) * 0.12)
    fig.update_yaxes(range=[y.min() - pad, y.max() + pad])
    return _layout(
        fig,
        f'Seed {seed} · Cost Δ% vs Best Realizable Baseline'
        f'<br><sup style="color:{MUTED}">bar / x-axis labels = baseline policy used per combo</sup>',
        height=820,
        bottom=180,
    )


def build_summary_breakdown_fig(df: pd.DataFrame, seed: int) -> go.Figure:
    labels = [_combo_label_with_baseline(r) for _, r in df.iterrows()]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name='Holding', x=labels, y=df['PPO Holding (€)'], marker_color=C_HLD,
    ))
    fig.add_trace(go.Bar(
        name='Ordering', x=labels, y=df['PPO Ordering (€)'], marker_color=C_ORC,
    ))
    fig.add_trace(go.Bar(
        name='Lost Sales', x=labels, y=df['PPO Lost Sales (€)'], marker_color=C_LST,
    ))
    fig.update_layout(barmode='stack')
    fig.update_yaxes(title_text='Cost (€)')
    return _layout(
        fig,
        f'Seed {seed} · PPO Cost Breakdown (Holding / Ordering / Lost Sales)'
        f'<br><sup style="color:{MUTED}">x-axis labels include best realizable baseline per combo</sup>',
        height=820,
        bottom=180,
    )


def build_summary_table_fig(df: pd.DataFrame, seed: int) -> go.Figure:
    display = df[[
        'Product', 'Location', 'Best Baseline',
        'PPO Total Cost (€)', 'Baseline Total Cost (€)', 'Δ Cost (%)',
        'PPO Holding (€)', 'PPO Ordering (€)', 'PPO Lost Sales (€)',
        'Baseline Holding (€)', 'Baseline Ordering (€)', 'Baseline Lost Sales (€)',
        'PPO Service Level (%)', 'Baseline Service Level (%)',
    ]].copy()
    for col in display.columns:
        if display[col].dtype.kind == 'f':
            if 'Level' in col or '%' in col:
                display[col] = display[col].map(lambda v: f'{v:.2f}')
            else:
                display[col] = display[col].map(lambda v: f'{v:,.0f}')

    header = list(display.columns)
    # Shorten headers for PNG readability
    short = {
        'Best Baseline': 'Best BL',
        'PPO Total Cost (€)': 'PPO Cost',
        'Baseline Total Cost (€)': 'BL Cost',
        'Δ Cost (%)': 'Δ%',
        'PPO Holding (€)': 'PPO Hold',
        'PPO Ordering (€)': 'PPO Ord',
        'PPO Lost Sales (€)': 'PPO Lost',
        'Baseline Holding (€)': 'BL Hold',
        'Baseline Ordering (€)': 'BL Ord',
        'Baseline Lost Sales (€)': 'BL Lost',
        'PPO Service Level (%)': 'PPO SL%',
        'Baseline Service Level (%)': 'BL SL%',
    }
    header_short = [short.get(h, h) for h in header]
    cells = [display[c].tolist() for c in display.columns]
    n = len(display)
    fig = go.Figure(data=[go.Table(
        header=dict(
            values=header_short,
            fill_color=TUM_BLUE_DARK,
            font=dict(color='white', size=10, family=FONT_FAMILY_PLOTLY),
            align='left',
            height=28,
        ),
        cells=dict(
            values=cells,
            fill_color=[['#FFFFFF', '#F5F8FA'] * ((n + 1) // 2)][:n],
            font=dict(color=TEXT, size=9, family=FONT_FAMILY_PLOTLY),
            align='left',
            height=24,
        ),
    )])
    fig.update_layout(
        title=dict(
            text=f'Seed {seed} · Summary Table (PPO vs Best Realizable Baseline)',
            x=0.5, xanchor='center',
            font=dict(size=16, color=TUM_BLUE_DARK, family=FONT_FAMILY_PLOTLY),
        ),
        paper_bgcolor=BG,
        margin=dict(l=20, r=20, t=60, b=20),
        height=max(400, 80 + n * 26),
    )
    return fig


def write_summary_artifacts(df: pd.DataFrame, out_dir: Path, seed: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / 'summary.csv', index=False)
    df.to_excel(out_dir / 'summary.xlsx', index=False)

    write_png(build_summary_total_cost_fig(df, seed), out_dir / 'summary_total_cost.png',
              width=1800, height=900)
    write_png(build_summary_delta_fig(df, seed), out_dir / 'summary_delta_pct.png',
              width=1800, height=900)
    write_png(build_summary_breakdown_fig(df, seed), out_dir / 'summary_cost_breakdown.png',
              width=1800, height=900)
    table_fig = build_summary_table_fig(df, seed)
    write_png(table_fig, out_dir / 'summary_table.png',
              width=2000, height=max(500, 100 + len(df) * 28), scale=2)


def write_detail_pngs(run_paths: list[Path], details_dir: Path, seed: int):
    """Write per-combo detail PNGs with demand overlay on orders + costs panels."""
    details_dir.mkdir(parents=True, exist_ok=True)
    for path in tqdm(run_paths, desc='Detail PNGs'):
        run = load_run(path)
        best = best_realizable_baseline(run.base_stock_results)
        variant = best.get('variant')
        label = best.get('label', variant)
        fig, _kpis = build_demand_overlay_figure(
            run,
            visible_baselines={variant},
            title_prefix=f'PPO vs {label} · Seed {seed}',
        )
        fname = f'{_slug(run.summary.product)}__{_slug(run.summary.location)}.png'
        write_png(fig, details_dir / fname, width=1500, height=960, scale=2)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs-dir', type=Path, default=ROOT / 'runs')
    p.add_argument('--date', default='2026-08-05')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', type=Path, default=None,
                   help='Output directory (default: reports/<date>_seed<seed>)')
    p.add_argument('--skip-details', action='store_true',
                   help='Only write summary CSV/XLSX/PNGs')
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out or (ROOT / 'reports' / f'{args.date}_seed{args.seed}')
    print(f'Looking for runs: {args.runs_dir}/{args.date}_*ice-cream*__seed{args.seed}')
    run_paths = find_seed_runs(args.runs_dir, args.date, args.seed)
    if not run_paths:
        raise SystemExit(f'No matching runs found under {args.runs_dir}')
    print(f'Found {len(run_paths)} unique product×location combos')

    df = build_summary_rows(run_paths)
    write_summary_artifacts(df, out_dir, args.seed)
    print(f'Summary written to {out_dir}')

    if not args.skip_details:
        write_detail_pngs(run_paths, out_dir / 'details', args.seed)
        n_details = len(list((out_dir / 'details').glob('*.png')))
        print(f'Detail PNGs: {n_details} → {out_dir / "details"}')

    # Quick sanity: no theoretical variants as best
    bad = df[df['Best Baseline Variant'].isin({'oracle', 'forecast_order_up_to'})]
    if not bad.empty:
        raise SystemExit(f'Theoretical baseline selected as best:\n{bad}')
    print('Done.')


if __name__ == '__main__':
    main()
