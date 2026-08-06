"""Interactive Plotly dashboard matching the static matplotlib visualization."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inventory_ppo import BS_COLORS, BS_THEORETICAL, BS_VARIANT_LABELS, BS_VARIANTS  # noqa: E402

if TYPE_CHECKING:
    from run_loader import LoadedRun

from tum_theme import (
    BG,
    C_DEM,
    C_HLD,
    C_HOR,
    C_INV,
    C_LST,
    C_ORD,
    C_ORC,
    C_UNM,
    FONT_FAMILY_PLOTLY,
    FUT_SHADE,
    GRID,
    MUTED,
    PANEL,
    TEXT,
    TUM_BLACK,
    TUM_BLUE_DARK,
    WIN_BG,
    WIN_TEXT,
)


def _rgba(hex_color, alpha):
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f'rgba({r},{g},{b},{alpha})'


def _hatch_marker(color, alpha=0.35):
    """Projected bars: same hue as historical, hatched like matplotlib."""
    return dict(
        color=_rgba(color, alpha),
        line=dict(width=0),
        pattern=dict(
            shape='/',
            fgcolor=_rgba(color, min(alpha + 0.35, 1.0)),
            bgcolor=PANEL,
            size=6,
            solidity=0.35,
        ),
    )

ALL_SERIES = [
    'Actual demand',
    'Unmet demand',
    'Forecast demand',
    'Inventory (after arrival)',
    'Order qty',
    'Projected order qty',
    'Holding',
    'Ordering',
    'Lost sales',
    'Cumulative cost',
    'Projected cumulative cost',
    'Forecast horizon',
]

DEFAULT_VISIBLE = list(ALL_SERIES)

RUN_COLORS = ['#0065BD', '#F57C00', '#2E7D32', '#7B1FA2', '#D32F2F']

COMPARE_SERIES = [
    'Actual demand',
    'Unmet demand',
    'Forecast demand',
    'Forecast horizon',
    'Inventory (after arrival)',
    'Order qty',
    'Weekly total cost',
    'Cumulative cost',
    'Projected cumulative cost',
]

DEFAULT_COMPARE_VISIBLE = list(COMPARE_SERIES)

BASELINE_POLICY_OPTIONS = [(key, BS_VARIANT_LABELS[key]) for key in BS_VARIANTS]


def _bs_visible(bs_item, visible_baselines):
    if visible_baselines is None:
        return True
    return bs_item.get('variant', 'middle') in visible_baselines


def _bs_chart_arrays(bs_records):
    inv = np.array([r['inventory_after_arrival'] for r in bs_records], dtype=float)
    orders = np.array([r['order_qty'] for r in bs_records], dtype=float)
    hold = np.array([r['holding_cost_total'] for r in bs_records], dtype=float)
    ord_c = np.array([r['ordering_cost_total'] for r in bs_records], dtype=float)
    lost = np.array([r['lost_sales_cost_total'] for r in bs_records], dtype=float)
    cum = np.cumsum([-r['reward'] for r in bs_records])
    return inv, orders, hold, ord_c, lost, cum


def _add_baseline_traces(fig, base_stock_results, plot_x, visible_baselines=None):
    if not base_stock_results or not plot_x:
        return
    n_weeks = len(plot_x)
    for i, bs in enumerate(base_stock_results):
        if not _bs_visible(bs, visible_baselines):
            continue
        recs = bs.get('records', [])
        if len(recs) != n_weeks:
            continue
        variant = bs.get('variant', 'middle')
        S = bs.get('S')
        label = bs.get('label', BS_VARIANT_LABELS.get(variant, variant))
        theoretical = bool(bs.get('theoretical', variant in BS_THEORETICAL))
        color = BS_COLORS[i % len(BS_COLORS)]
        inv, orders, hold, ord_c, lost, cum = _bs_chart_arrays(recs)
        if theoretical:
            name_prefix = f'⌐ {label} (theoretical)'
            line_kwargs = dict(color=color, width=1.5, dash='dot')
            opacity = 0.55
        else:
            name_prefix = f'{label} S={S}' if S is not None else label
            line_kwargs = dict(color=color, width=1.5, dash='dash')
            opacity = 0.9
        lg = f'bs_{variant}'

        # Only the first trace gets a legend entry (the rest share its legendgroup with
        # showlegend=False) — one baseline used to add 4 near-identical rows to the legend
        # ("· Inventory" / "· Orders" / "· Weekly cost" / "· Cumulative"), which is what
        # pushed the legend tall enough to overlap the title. With legend.groupclick=
        # 'togglegroup' (set once in update_layout), clicking that single entry still
        # shows/hides all 4 of the baseline's traces together.
        fig.add_trace(go.Scatter(
            x=plot_x, y=inv, name=name_prefix,
            mode='lines', line=line_kwargs, opacity=opacity,
            legendgroup=lg,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=plot_x, y=orders, name=f'{name_prefix} · Orders',
            mode='lines', line=line_kwargs, opacity=opacity,
            legendgroup=lg, showlegend=False,
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=plot_x, y=hold + ord_c + lost, name=f'{name_prefix} · Weekly cost',
            mode='lines', line=line_kwargs, opacity=opacity,
            legendgroup=lg, showlegend=False,
        ), row=3, col=1)
        fig.add_trace(go.Scatter(
            x=plot_x, y=cum, name=f'{name_prefix} · Cumulative',
            mode='lines', line=line_kwargs, opacity=opacity,
            legendgroup=lg, showlegend=False,
        ), row=4, col=1)


def ppo_kpis_for_table(total_cost, service_level, total_ordered, avg_inventory):
    return {
        'Total Cost (€)': round(float(total_cost), 2),
        'Service Level (%)': round(float(service_level), 2),
        'Total Ordered': int(total_ordered),
        'Avg Inventory': round(float(avg_inventory), 2),
    }


def _policy_display_name(bs):
    variant = bs.get('variant', 'middle')
    label = bs.get('label', BS_VARIANT_LABELS.get(variant, variant))
    S = bs.get('S')
    policy_name = f'{label} (S={S})' if S is not None else label
    if bs.get('theoretical'):
        policy_name += ' [theoretical]'
    return policy_name


MARGINAL_COST_COLUMN = 'Marginal €/Unit'


def _marginal_cost_per_unit(records, holding_cost, ordering_cost):
    """Cost of ordering one *additional* unit under this policy's inventory regime.

    ordering_cost is paid immediately; the extra unit then accrues holding_cost for as
    long as it sits in stock. That dwell time comes from Little's Law — average stock
    divided by average weekly demand — so demand is the denominator, and a policy that
    runs leaner shows a genuinely lower marginal cost.

    Note this is a diagnostic, not a quality score: a policy can post low marginal cost
    precisely because it under-stocks and eats expensive stockouts instead (see
    POLICY_METRIC_LOWER_IS_BETTER, which deliberately omits this column).
    """
    if not records:
        return None
    weeks = len(records)
    total_demand = sum(float(r['actual_demand']) for r in records)
    weekly_demand = total_demand / weeks if weeks else 0.0
    if weekly_demand <= 0:
        return None
    avg_inventory = sum(float(r['inventory']) for r in records) / weeks
    weeks_of_cover = avg_inventory / weekly_demand
    return float(ordering_cost) + float(holding_cost) * weeks_of_cover


def build_policy_comparison_df(ppo_kpis, base_stock_results, ppo_records=None,
                               holding_cost=None, ordering_cost=None):
    """Policy KPI table. Passing records + cost rates adds the marginal-cost column."""
    show_marginal = (ppo_records is not None
                     and holding_cost is not None and ordering_cost is not None)

    def marginal(records):
        if not show_marginal:
            return {}
        val = _marginal_cost_per_unit(records, holding_cost, ordering_cost)
        return {MARGINAL_COST_COLUMN: val} if val is not None else {}

    rows = [{'Policy': 'PPO Agent', **ppo_kpis, **marginal(ppo_records)}]
    for bs in base_stock_results or []:
        rows.append({
            'Policy': _policy_display_name(bs),
            **bs.get('kpis', {}),
            **marginal(bs.get('records') or []),
        })
    return pd.DataFrame(rows)


COST_BREAKDOWN_COLUMNS = ['Holding', 'Ordering', 'Lost Sales', 'Controllable (H+L)']


def _cost_breakdown(records):
    """Sum a policy's three weekly cost components.

    'Controllable' deliberately excludes ordering cost: at a fixed price per unit the
    purchase spend is driven by demand, not by the replenishment decision, so holding +
    lost sales is the part a policy can actually move.
    """
    holding = sum(float(r['holding_cost_total']) for r in records)
    ordering = sum(float(r['ordering_cost_total']) for r in records)
    lost = sum(float(r['lost_sales_cost_total']) for r in records)
    return {
        'Holding': holding,
        'Ordering': ordering,
        'Lost Sales': lost,
        'Controllable (H+L)': holding + lost,
    }


def build_cost_breakdown_df(ppo_records, base_stock_results):
    """Per-policy cost decomposition — shows *where* a policy wins or loses, not just by how much."""
    rows = [{'Policy': 'PPO Agent', **_cost_breakdown(ppo_records or [])}]
    for bs in base_stock_results or []:
        rows.append({
            'Policy': _policy_display_name(bs),
            **_cost_breakdown(bs.get('records') or []),
        })
    return pd.DataFrame(rows)


# Per KPI column: whether the lowest ('total ordered' and 'avg inventory' — less
# capital/handling overhead) or the highest ('service level') value wins.
# MARGINAL_COST_COLUMN is deliberately absent: it is a diagnostic, not a score. The
# leanest policy posts the lowest marginal cost even when it is the worst overall —
# Base Stock (90 % SL) wins that column at €68.6 while costing the most in total —
# so highlighting it as "best" would actively mislead.
POLICY_METRIC_LOWER_IS_BETTER = {
    'Total Cost (€)': True,
    'Service Level (%)': False,
    'Total Ordered': True,
    'Avg Inventory': True,
}

_WIN_CELL_STYLE = f'background-color: {WIN_BG}; color: {WIN_TEXT}; font-weight: 700;'


def _highlight_best(col: pd.Series, lower_is_better: bool) -> list[str]:
    if col.dropna().empty:
        return ['' for _ in col]
    target = col.min() if lower_is_better else col.max()
    return [_WIN_CELL_STYLE if v == target else '' for v in col]


def _highlight_column_winner(col: pd.Series) -> list[str]:
    lower_is_better = POLICY_METRIC_LOWER_IS_BETTER.get(col.name)
    if lower_is_better is None:
        return ['' for _ in col]
    return _highlight_best(col, lower_is_better)


def style_policy_comparison(df: pd.DataFrame):
    """Highlight, per KPI column, the policy row that wins that metric."""
    metric_cols = [c for c in POLICY_METRIC_LOWER_IS_BETTER if c in df.columns]
    styler = df.style.apply(_highlight_column_winner, subset=metric_cols)
    if MARGINAL_COST_COLUMN in df.columns:
        styler = styler.format('€{:,.2f}', subset=[MARGINAL_COST_COLUMN])
    return styler


def style_cost_breakdown(df: pd.DataFrame):
    """Highlight the cheapest policy per cost column (lower is better throughout)."""
    cost_cols = [c for c in COST_BREAKDOWN_COLUMNS if c in df.columns]
    return (
        df.style
        .apply(_highlight_best, lower_is_better=True, subset=cost_cols)
        .format('€{:,.0f}', subset=cost_cols)
    )


def baseline_by_variant(base_stock_results, variant):
    for bs in base_stock_results or []:
        if bs.get('variant') == variant:
            return bs
    return None


def format_metric_delta(ppo_val, baseline_val, lower_is_better=True):
    if baseline_val == 0:
        return None, 'off'
    diff = ppo_val - baseline_val
    pct = diff / baseline_val * 100.0
    if lower_is_better:
        color = 'inverse' if diff < 0 else 'normal'
    else:
        color = 'normal' if diff > 0 else 'inverse'
    return f'{pct:+.1f}%', color


def _visible(name, visible_series):
    return name in visible_series


def prepare_chart_data(records, future_records=None, hist_demand=None, hist_week_labels=None):
    """Split the run into three x-ranges that mirror visualize_results() in inventory_ppo.py:
    x_pre (optional prior-demand context), x_plan (agent's realized/historical weeks = `records`,
    drawn solid), and x_proj (agent's forecast projection = `future_records`, drawn hatched/dashed).
    """
    future_records = future_records or []
    hist_demand = list(hist_demand) if hist_demand else []
    hist_week_labels = list(hist_week_labels) if hist_week_labels else []
    all_agent = records + future_records

    def col(recs, key):
        return [r[key] for r in recs]

    n_pre = len(hist_demand)
    n_plan = len(records)

    weeks = hist_week_labels + col(all_agent, 'week')
    x = list(range(len(weeks)))
    x_pre = x[:n_pre]
    x_plan = x[n_pre:n_pre + n_plan]
    x_proj = x[n_pre + n_plan:]

    demand_agent = np.array(col(all_agent, 'actual_demand'), dtype=float)
    orders = np.array(col(all_agent, 'order_qty'), dtype=float)
    inventory_after_arrival = np.array(col(all_agent, 'inventory_after_arrival'), dtype=float)
    unmet = np.array(col(all_agent, 'unmet_demand'), dtype=float)
    hold_c = np.array(col(all_agent, 'holding_cost_total'), dtype=float)
    ord_c = np.array(col(all_agent, 'ordering_cost_total'), dtype=float)
    lost_c = np.array(col(all_agent, 'lost_sales_cost_total'), dtype=float)
    rewards = np.array(col(all_agent, 'reward'), dtype=float)
    cum_cost = np.cumsum(-rewards)

    kpis = {
        'total_cost': float(-rewards[:n_plan].sum()) if n_plan else 0.0,
        'service_level': 100.0 * (1 - unmet[:n_plan].sum() / max(demand_agent[:n_plan].sum(), 1)) if n_plan else 0.0,
        'total_ordered': int(orders[:n_plan].sum()) if n_plan else 0,
        'avg_inventory': float(np.mean([r['inventory'] for r in records])) if n_plan else 0.0,
        'forecast_weeks': n_plan,
    }

    return {
        'weeks': weeks,
        'hist_demand_values': np.array(hist_demand, dtype=float),
        'demand': demand_agent,
        'orders': orders,
        'inventory_after_arrival': inventory_after_arrival,
        'unmet': unmet,
        'hold_c': hold_c,
        'ord_c': ord_c,
        'lost_c': lost_c,
        'cum_cost': cum_cost,
        'x': x,
        'x_pre': x_pre,
        'x_plan': x_plan,
        'x_proj': x_proj,
        'n_pre': n_pre,
        'n_plan': n_plan,
        'has_hist': n_pre > 0,
        'kpis': kpis,
    }


def build_dashboard_figure(records, product, location, future_records=None,
                           visible_series=None, hist_demand=None, hist_week_labels=None,
                           base_stock_results=None, visible_baselines=None):
    visible_series = visible_series if visible_series is not None else DEFAULT_VISIBLE
    data = prepare_chart_data(records, future_records, hist_demand, hist_week_labels)
    weeks = data['weeks']
    x = data['x']
    x_pre = data['x_pre']
    x_plan = data['x_plan']
    x_proj = data['x_proj']
    n_plan = data['n_plan']
    x_agent = x_plan + x_proj

    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.32, 0.22, 0.22, 0.24],
        subplot_titles=(
            'Inventory Level vs Demand',
            'Weekly Order Quantities',
            'Weekly Cost Breakdown',
            'Cumulative Cost',
        ),
    )

    def _show(name):
        return 'legendonly' if not _visible(name, visible_series) else True

    # Forecast horizon: boundary between the agent's realized weeks (x_plan, solid)
    # and its forward projection (x_proj, hatched/dashed) — mirrors shade_future() in
    # inventory_ppo.py's visualize_results(), drawn on every panel.
    if x_plan and x_proj and _visible('Forecast horizon', visible_series):
        boundary = x_plan[-1] + 0.5
        for row in range(1, 5):
            fig.add_vrect(
                x0=boundary, x1=x_agent[-1] + 0.5, fillcolor=FUT_SHADE, opacity=0.07,
                layer='below', line_width=0, row=row, col=1,
            )
            if row == 1:
                fig.add_vline(
                    x=boundary, line_dash='dash', line_color=C_HOR,
                    line_width=1.2, opacity=0.85, row=row, col=1,
                    annotation_text='Forecast horizon',
                    annotation_position='top right',
                )
            else:
                fig.add_vline(
                    x=boundary, line_dash='dash', line_color=C_HOR,
                    line_width=1.2, opacity=0.85, row=row, col=1,
                )

    # ── Panel 1: Inventory & demand ─────────────────────────────────────
    actual_x = x_pre + x_plan
    actual_y = np.concatenate([data['hist_demand_values'], data['demand'][:n_plan]])
    if actual_x:
        fig.add_trace(go.Bar(
            x=actual_x, y=actual_y, name='Actual demand',
            marker=dict(color=_rgba(C_DEM, 0.28), line=dict(width=0)),
            legendgroup='p1', visible=_show('Actual demand'),
        ), row=1, col=1)
    if x_plan:
        fig.add_trace(go.Bar(
            x=x_plan, y=data['unmet'][:n_plan], name='Unmet demand',
            marker=dict(color=_rgba(C_UNM, 0.85), line=dict(width=0)),
            legendgroup='p1', visible=_show('Unmet demand'),
        ), row=1, col=1)
    if x_proj:
        fig.add_trace(go.Bar(
            x=x_proj, y=data['demand'][n_plan:], name='Forecast demand',
            marker=_hatch_marker(C_DEM, alpha=0.18),
            legendgroup='p1', visible=_show('Forecast demand'),
        ), row=1, col=1)
    if x_agent:
        fig.add_trace(go.Scatter(
            x=x_agent, y=data['inventory_after_arrival'], name='Inventory (after arrival)',
            mode='lines', line=dict(color=C_INV, width=2.2),
            fill='tozeroy', fillcolor=_rgba(C_INV, 0.15),
            visible=_show('Inventory (after arrival)'),
        ), row=1, col=1)

    # ── Panel 2: Order quantities ───────────────────────────────────────
    if x_plan:
        fig.add_trace(go.Bar(
            x=x_plan, y=data['orders'][:n_plan], name='Order qty',
            marker=dict(color=_rgba(C_ORD, 0.85), line=dict(width=0)),
            legendgroup='p2', visible=_show('Order qty'),
        ), row=2, col=1)
    if x_proj:
        fig.add_trace(go.Bar(
            x=x_proj, y=data['orders'][n_plan:], name='Projected order qty',
            marker=_hatch_marker(C_ORD, alpha=0.35),
            legendgroup='p2', visible=_show('Projected order qty'),
        ), row=2, col=1)

    # ── Panel 3: Cost breakdown ──────────────────────────────────────────
    if x_plan:
        bh = data['hold_c'][:n_plan]
        bo = bh + data['ord_c'][:n_plan]
        fig.add_trace(go.Bar(
            x=x_plan, y=bh, name='Holding',
            marker=dict(color=_rgba(C_HLD, 0.90), line=dict(width=0)),
            legendgroup='p3', visible=_show('Holding'),
        ), row=3, col=1)
        fig.add_trace(go.Bar(
            x=x_plan, y=data['ord_c'][:n_plan], name='Ordering',
            marker=dict(color=_rgba(C_ORC, 0.90), line=dict(width=0)),
            base=bh, legendgroup='p3', visible=_show('Ordering'),
        ), row=3, col=1)
        fig.add_trace(go.Bar(
            x=x_plan, y=data['lost_c'][:n_plan], name='Lost sales',
            marker=dict(color=_rgba(C_LST, 0.90), line=dict(width=0)),
            base=bo, legendgroup='p3', visible=_show('Lost sales'),
        ), row=3, col=1)
    if x_proj:
        bf = data['hold_c'][n_plan:]
        bof = bf + data['ord_c'][n_plan:]
        fig.add_trace(go.Bar(
            x=x_proj, y=bf, name='Holding',
            marker=_hatch_marker(C_HLD, alpha=0.35),
            showlegend=False, legendgroup='p3', visible=_show('Holding'),
        ), row=3, col=1)
        fig.add_trace(go.Bar(
            x=x_proj, y=data['ord_c'][n_plan:], name='Ordering',
            marker=_hatch_marker(C_ORC, alpha=0.35), base=bf,
            showlegend=False, legendgroup='p3', visible=_show('Ordering'),
        ), row=3, col=1)
        fig.add_trace(go.Bar(
            x=x_proj, y=data['lost_c'][n_plan:], name='Lost sales',
            marker=_hatch_marker(C_LST, alpha=0.35), base=bof,
            showlegend=False, legendgroup='p3', visible=_show('Lost sales'),
        ), row=3, col=1)

    # ── Panel 4: Cumulative cost ─────────────────────────────────────────
    if x_plan:
        fig.add_trace(go.Scatter(
            x=x_plan, y=data['cum_cost'][:n_plan], name='Cumulative cost',
            mode='lines', line=dict(color=C_LST, width=2.2),
            fill='tozeroy', fillcolor=_rgba(C_LST, 0.12),
            legendgroup='p4', visible=_show('Cumulative cost'),
        ), row=4, col=1)
    if x_proj:
        jx = x_agent[n_plan - 1:]
        jy = data['cum_cost'][n_plan - 1:]
        fig.add_trace(go.Scatter(
            x=jx, y=jy, name='Projected cumulative cost',
            mode='lines',
            line=dict(color=_rgba(C_LST, 0.55), width=2.2, dash='dash'),
            legendgroup='p4', visible=_show('Projected cumulative cost'),
        ), row=4, col=1)

    _add_baseline_traces(fig, base_stock_results, x_plan, visible_baselines)

    title_suffix = ' · vs Base Stock' if base_stock_results else ''
    tick_step = max(1, len(weeks) // 24)
    tick_idx = list(range(0, len(weeks), tick_step))
    week_labels = [str(w) for w in weeks]
    tick_vals = [x[i] for i in tick_idx]
    tick_text = [week_labels[i] for i in tick_idx]

    fig.update_layout(
        title=dict(
            text=f'PPO Inventory Policy{title_suffix} · {product}<br><sup style="color:{MUTED}">{location}</sup>',
            x=0.5, xanchor='center',
            font=dict(size=16, color=TUM_BLUE_DARK, family=FONT_FAMILY_PLOTLY),
        ),
        height=900,
        barmode='overlay',
        paper_bgcolor=BG,
        plot_bgcolor=PANEL,
        font=dict(family=FONT_FAMILY_PLOTLY, size=10, color=TEXT),
        # Vertical legend on the right rather than a horizontal strip above the plot:
        # with up to ~8 baselines the horizontal legend wrapped several rows and grew
        # tall enough to cover the title. A side legend scales with item *count*
        # (vertically, next to a 900px-tall figure) instead of fighting the title for
        # the same horizontal band. groupclick='togglegroup' makes each baseline's one
        # legend entry expand/collapse all 4 of its traces together (see
        # _add_baseline_traces, which now emits only that one entry per baseline).
        legend=dict(
            orientation='v', x=1.01, xanchor='left', y=1, yanchor='top',
            bgcolor='rgba(255,255,255,0.92)', bordercolor=GRID, borderwidth=1,
            font=dict(size=10), tracegroupgap=2, groupclick='togglegroup',
        ),
        margin=dict(l=60, r=260, t=80, b=60),
        hovermode='x unified',
    )

    fig.update_xaxes(
        tickvals=tick_vals, ticktext=tick_text, tickangle=40,
        gridcolor=GRID, linecolor=GRID, row=4, col=1,
    )
    for row in range(1, 4):
        fig.update_xaxes(showticklabels=False, gridcolor=GRID, linecolor=GRID, row=row, col=1)
    fig.update_xaxes(title_text='Week', title_font_color=MUTED, row=4, col=1)

    for ann in fig.layout.annotations:
        ann.font = dict(family=FONT_FAMILY_PLOTLY, size=11, color=TUM_BLUE_DARK)

    fig.update_yaxes(title_text='Units', gridcolor=GRID, linecolor=GRID, row=1, col=1)
    fig.update_yaxes(title_text='Units ordered', gridcolor=GRID, linecolor=GRID, row=2, col=1)
    fig.update_yaxes(title_text='Cost (€)', gridcolor=GRID, linecolor=GRID, row=3, col=1)
    fig.update_yaxes(title_text='Cumulative cost (€)', gridcolor=GRID, linecolor=GRID, row=4, col=1)

    fig.update_xaxes(range=[-0.5, len(weeks) - 0.5])

    return fig, data['kpis']


def _best_realizable_baseline(base_stock_results: list) -> dict | None:
    realizable = [b for b in (base_stock_results or []) if not b.get('theoretical')]
    if not realizable:
        return None

    def _cost(b):
        k = b.get('kpis') or {}
        return float(k.get('Total Cost (€)', k.get('total_cost', float('inf'))))

    return min(realizable, key=_cost)


def _demand_line_kwargs(name: str, legendgroup: str, showlegend: bool = True) -> dict:
    """Shared style for Actual demand on orders + costs panels."""
    return dict(
        name=name,
        mode='lines+markers',
        line=dict(color=C_DEM, width=2.4),
        marker=dict(size=5, color=C_DEM, symbol='circle'),
        legendgroup=legendgroup,
        showlegend=showlegend,
    )


def build_demand_overlay_figure(run: 'LoadedRun', visible_baselines=None,
                                title_prefix: str | None = None):
    """Detail figure with Actual demand on Orders (same axis) and Costs (right axis).

    Used by seed42 report detail PNGs. Only the PPO evaluation window is shown
    (``records`` / optional ``future_records``) — prior ``hist_demand`` weeks are omitted.
    """
    records = run.records
    future_records = run.future_records or []
    product = run.summary.product
    location = run.summary.location

    data = prepare_chart_data(records, future_records, hist_demand=[], hist_week_labels=[])
    weeks = data['weeks']
    x = data['x']
    x_plan = data['x_plan']
    x_proj = data['x_proj']
    n_plan = data['n_plan']
    x_agent = x_plan + x_proj
    demand_plan = data['demand'][:n_plan]

    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.30, 0.24, 0.24, 0.22],
        specs=[
            [{'secondary_y': False}],
            [{'secondary_y': False}],
            [{'secondary_y': True}],
            [{'secondary_y': False}],
        ],
        subplot_titles=(
            'Inventory Level vs Demand',
            'Weekly Order Quantities (+ Actual demand)',
            'Weekly Cost Breakdown (+ Actual demand, right axis)',
            'Cumulative Cost',
        ),
    )

    if x_plan:
        fig.add_trace(go.Bar(
            x=x_plan, y=demand_plan,
            name='Actual demand (bars · inventory)',
            marker=dict(color=_rgba(C_DEM, 0.45), line=dict(width=0)),
            legendgroup='dem_bars',
        ), row=1, col=1)
        fig.add_trace(go.Bar(
            x=x_plan, y=data['unmet'][:n_plan],
            name='Unmet demand (stockout qty)',
            marker=dict(color=_rgba(C_UNM, 0.85), line=dict(width=0)),
            legendgroup='dem_unmet',
        ), row=1, col=1)
    if x_agent:
        fig.add_trace(go.Scatter(
            x=x_agent, y=data['inventory_after_arrival'],
            name='PPO inventory (after arrival)',
            mode='lines', line=dict(color=C_INV, width=2.2),
            fill='tozeroy', fillcolor=_rgba(C_INV, 0.15),
            legendgroup='ppo_inv',
        ), row=1, col=1)

    if x_plan:
        fig.add_trace(go.Bar(
            x=x_plan, y=data['orders'][:n_plan],
            name='PPO order qty (bars)',
            marker=dict(color=_rgba(C_ORD, 0.80), line=dict(width=0)),
            legendgroup='ppo_ord',
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=x_plan, y=demand_plan,
            **_demand_line_kwargs('Actual demand (line · orders panel)', 'dem_line'),
        ), row=2, col=1)
    if x_proj:
        fig.add_trace(go.Bar(
            x=x_proj, y=data['orders'][n_plan:],
            name='Projected order qty',
            marker=dict(color=_rgba(C_ORD, 0.35), line=dict(width=0)),
            legendgroup='ppo_ord', showlegend=False,
        ), row=2, col=1)

    if x_plan:
        bh = data['hold_c'][:n_plan]
        bo = bh + data['ord_c'][:n_plan]
        fig.add_trace(go.Bar(
            x=x_plan, y=bh, name='PPO holding cost',
            marker=dict(color=_rgba(C_HLD, 0.90), line=dict(width=0)),
            legendgroup='ppo_cost',
        ), row=3, col=1, secondary_y=False)
        fig.add_trace(go.Bar(
            x=x_plan, y=data['ord_c'][:n_plan], name='PPO ordering cost',
            marker=dict(color=_rgba(C_ORC, 0.90), line=dict(width=0)),
            base=bh, legendgroup='ppo_cost',
        ), row=3, col=1, secondary_y=False)
        fig.add_trace(go.Bar(
            x=x_plan, y=data['lost_c'][:n_plan], name='PPO lost-sales cost',
            marker=dict(color=_rgba(C_LST, 0.90), line=dict(width=0)),
            base=bo, legendgroup='ppo_cost',
        ), row=3, col=1, secondary_y=False)
        fig.add_trace(go.Scatter(
            x=x_plan, y=demand_plan,
            **_demand_line_kwargs(
                'Actual demand (line · costs, right axis)', 'dem_line', showlegend=False,
            ),
        ), row=3, col=1, secondary_y=True)

    if x_plan:
        fig.add_trace(go.Scatter(
            x=x_plan, y=data['cum_cost'][:n_plan],
            name='PPO cumulative cost',
            mode='lines', line=dict(color=C_LST, width=2.2),
            fill='tozeroy', fillcolor=_rgba(C_LST, 0.12),
            legendgroup='ppo_cum',
        ), row=4, col=1)

    best = _best_realizable_baseline(run.base_stock_results or [])
    baseline_orders = None
    if best is not None:
        variant = best.get('variant')
        baselines = {variant} if visible_baselines is None else visible_baselines
        _add_baseline_traces(fig, run.base_stock_results, x_plan, baselines)
        bl_label = best.get('label', variant)
        for tr in fig.data:
            lg = getattr(tr, 'legendgroup', None) or ''
            if lg.startswith('bs_') and tr.showlegend is not False:
                tr.name = f'Baseline (dashed, all panels) · {bl_label}'
                break
        bs_recs = best.get('records') or []
        if len(bs_recs) == n_plan:
            baseline_orders = np.array([r['order_qty'] for r in bs_recs], dtype=float)
    else:
        bl_label = None

    units_parts = [np.asarray(demand_plan, dtype=float)]
    if n_plan:
        units_parts.append(np.asarray(data['orders'][:n_plan], dtype=float))
    if baseline_orders is not None and len(baseline_orders):
        units_parts.append(baseline_orders)
    units_max = float(np.nanmax(np.concatenate(units_parts))) if units_parts else 0.0
    if not np.isfinite(units_max) or units_max <= 0:
        units_max = 1.0
    units_range = [0.0, units_max * 1.05]

    if title_prefix:
        title = f'{title_prefix} · {product}'
    elif bl_label:
        title = f'PPO vs {bl_label} · {product}'
    else:
        title = f'PPO Inventory Policy · {product}'

    tick_step = max(1, len(weeks) // 24)
    tick_idx = list(range(0, len(weeks), tick_step))
    week_labels = [str(w) for w in weeks]
    tick_vals = [x[i] for i in tick_idx]
    tick_text = [week_labels[i] for i in tick_idx]

    fig.update_layout(
        title=dict(
            text=(
                f'{title}<br>'
                f'<sup style="color:{MUTED}">{location}</sup>'
            ),
            x=0.5, xanchor='center',
            font=dict(size=15, color=TUM_BLUE_DARK, family=FONT_FAMILY_PLOTLY),
        ),
        height=960,
        barmode='overlay',
        paper_bgcolor=BG,
        plot_bgcolor=PANEL,
        font=dict(family=FONT_FAMILY_PLOTLY, size=10, color=TEXT),
        legend=dict(
            orientation='v', x=1.02, xanchor='left', y=1, yanchor='top',
            bgcolor='rgba(255,255,255,0.92)', bordercolor=GRID, borderwidth=1,
            font=dict(size=9), tracegroupgap=6, itemwidth=40,
            groupclick='togglegroup',
            title=dict(
                text='Legend',
                font=dict(size=11, color=TUM_BLUE_DARK, family=FONT_FAMILY_PLOTLY),
            ),
        ),
        margin=dict(l=60, r=340, t=90, b=60),
        hovermode='x unified',
    )

    fig.update_xaxes(
        tickvals=tick_vals, ticktext=tick_text, tickangle=40,
        gridcolor=GRID, linecolor=GRID, row=4, col=1,
    )
    for row in range(1, 4):
        fig.update_xaxes(showticklabels=False, gridcolor=GRID, linecolor=GRID, row=row, col=1)
    fig.update_xaxes(title_text='Week', title_font_color=MUTED, row=4, col=1)

    for ann in fig.layout.annotations:
        ann.font = dict(family=FONT_FAMILY_PLOTLY, size=11, color=TUM_BLUE_DARK)

    fig.update_yaxes(title_text='Units', gridcolor=GRID, linecolor=GRID, row=1, col=1)
    fig.update_yaxes(
        title_text='Units (orders & demand)',
        gridcolor=GRID, linecolor=GRID,
        range=units_range, rangemode='tozero',
        row=2, col=1,
    )
    fig.update_yaxes(
        title_text='Cost (€)', gridcolor=GRID, linecolor=GRID,
        row=3, col=1, secondary_y=False,
    )
    fig.update_yaxes(
        title_text='Demand',
        title_font_color=TUM_BLACK,
        tickfont=dict(color=TUM_BLACK),
        linecolor=TUM_BLACK,
        showgrid=False,
        range=units_range, rangemode='tozero',
        row=3, col=1, secondary_y=True,
    )
    fig.update_yaxes(
        title_text='Cumulative cost (€)', gridcolor=GRID, linecolor=GRID, row=4, col=1,
    )
    fig.update_xaxes(range=[-0.5, len(weeks) - 0.5])

    return fig, data['kpis']


def _run_column_name(run: LoadedRun, index: int) -> str:
    steps = run.summary.timesteps
    if steps >= 1000 and steps % 1000 == 0:
        step_label = f'{steps // 1000}k'
    else:
        step_label = f'{steps:,}'
    return f'Run {index + 1} ({step_label} steps)'


def _trim_run_data(run: LoadedRun, min_hist: int, min_fut: int) -> tuple[list, list]:
    records = run.records[:min_hist]
    future_records = run.future_records[:min_fut]
    return records, future_records


def kpi_scope_label(split: dict | None) -> str:
    """Human-readable statement of what the run's KPIs were measured on.

    Runs saved before the train/test split existed carry no split info; their KPIs were
    computed on the same scenarios the agent trained on, and pre-fix runs additionally
    trained with a leaked (perfect-foresight) forecast — hence the explicit warning.
    """
    if split and split.get('kpis_are_held_out'):
        return f"Held-out ({split.get('n_test', '?')} test scenarios, never trained on)"
    return 'In-sample — KPIs measured on training scenarios (pre-split run, likely leaked forecast)'


def compute_comparison_kpis(runs: list[LoadedRun]) -> pd.DataFrame:
    rows = [
        ('Total Cost (€)', lambda r: f"€{r.config.get('total_cost', 0):,.0f}"),
        ('KPI scope', lambda r: kpi_scope_label(r.config.get('split'))),
        ('Service Level (%)', lambda r: f"{r.config.get('service_level', 0):.1f}%"),
        ('Timesteps', lambda r: f"{r.config.get('timesteps', 0):,}"),
        ('Duration (s)', lambda r: f"{r.config.get('duration_seconds', 0):.1f}"),
        ('Started at', lambda r: r.config.get('started_at', '—')),
        ('Product', lambda r: r.config.get('product', '—')),
        ('Location', lambda r: r.config.get('location', '—')),
    ]
    data: dict[str, list] = {'Metric': [name for name, _ in rows]}
    for i, run in enumerate(runs):
        col = _run_column_name(run, i)
        data[col] = [fmt(run) for _, fmt in rows]
    return pd.DataFrame(data)


def build_comparison_figure(
    runs: list[LoadedRun],
    visible_series: list[str] | None = None,
    base_stock_results: list | None = None,
    visible_baselines: set[str] | None = None,
) -> go.Figure:
    visible_series = visible_series if visible_series is not None else DEFAULT_COMPARE_VISIBLE

    def _show(name):
        return 'legendonly' if not _visible(name, visible_series) else True

    min_hist = min(len(r.records) for r in runs)
    min_fut = min(len(r.future_records) for r in runs)

    ref_run = runs[0]
    ref_records, ref_future = _trim_run_data(ref_run, min_hist, min_fut)
    ref_hist_demand = getattr(ref_run, 'hist_demand', []) or []
    ref_hist_weeks = getattr(ref_run, 'hist_week_labels', []) or []
    ref_data = prepare_chart_data(ref_records, ref_future, ref_hist_demand, ref_hist_weeks)
    weeks = ref_data['weeks']
    x = ref_data['x']
    x_pre = ref_data['x_pre']
    x_plan = ref_data['x_plan']
    x_proj = ref_data['x_proj']
    n_plan = ref_data['n_plan']
    x_agent = x_plan + x_proj

    product = runs[0].config.get('product', '')
    location = runs[0].config.get('location', '')
    title_suffix = ''
    if len({r.config.get('product') for r in runs}) > 1 or len({r.config.get('location') for r in runs}) > 1:
        title_suffix = '<br><sup>Mixed product/location selection</sup>'

    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.32, 0.22, 0.22, 0.24],
        subplot_titles=(
            'Inventory Level vs Demand',
            'Weekly Order Quantities',
            'Weekly Cost Breakdown',
            'Cumulative Cost',
        ),
    )

    # Forecast horizon: boundary between the agent's realized weeks (x_plan, solid)
    # and its forward projection (x_proj, hatched/dashed), mirrored on every panel.
    if x_plan and x_proj and _visible('Forecast horizon', visible_series):
        boundary = x_plan[-1] + 0.5
        for row in range(1, 5):
            fig.add_vrect(
                x0=boundary, x1=x_agent[-1] + 0.5, fillcolor=FUT_SHADE, opacity=0.07,
                layer='below', line_width=0, row=row, col=1,
            )
            if row == 1:
                fig.add_vline(
                    x=boundary, line_dash='dash', line_color=C_HOR,
                    line_width=1.2, opacity=0.85, row=row, col=1,
                    annotation_text='Forecast horizon',
                    annotation_position='top right',
                )
            else:
                fig.add_vline(
                    x=boundary, line_dash='dash', line_color=C_HOR,
                    line_width=1.2, opacity=0.85, row=row, col=1,
                )

    # Shared demand (reference run)
    if x_pre:
        fig.add_trace(go.Bar(
            x=x_pre, y=ref_data['hist_demand_values'], name='Actual demand',
            marker=dict(color=_rgba(C_DEM, 0.28), line=dict(width=0)),
            legendgroup='shared', visible=_show('Actual demand'),
        ), row=1, col=1)
    if x_plan:
        fig.add_trace(go.Bar(
            x=x_plan, y=ref_data['demand'][:n_plan], name='Actual demand',
            marker=dict(color=_rgba(C_DEM, 0.28), line=dict(width=0)),
            showlegend=not x_pre, legendgroup='shared', visible=_show('Actual demand'),
        ), row=1, col=1)
        fig.add_trace(go.Bar(
            x=x_plan, y=ref_data['unmet'][:n_plan], name='Unmet demand',
            marker=dict(color=_rgba(C_UNM, 0.85), line=dict(width=0)),
            legendgroup='shared', visible=_show('Unmet demand'),
        ), row=1, col=1)
    if x_proj:
        fig.add_trace(go.Bar(
            x=x_proj, y=ref_data['demand'][n_plan:], name='Forecast demand',
            marker=_hatch_marker(C_DEM, alpha=0.18),
            legendgroup='shared', visible=_show('Forecast demand'),
        ), row=1, col=1)

    for i, run in enumerate(runs):
        color = RUN_COLORS[i % len(RUN_COLORS)]
        records, future_records = _trim_run_data(run, min_hist, min_fut)
        run_hist_demand = getattr(run, 'hist_demand', []) or []
        run_hist_weeks = getattr(run, 'hist_week_labels', []) or []
        data = prepare_chart_data(records, future_records, run_hist_demand, run_hist_weeks)
        run_label = _run_column_name(run, i)
        lg = f'run{i}'

        fig.add_trace(go.Scatter(
            x=x_agent, y=data['inventory_after_arrival'],
            name=f'{run_label} · Inventory',
            mode='lines', line=dict(color=color, width=2.2),
            legendgroup=lg, visible=_show('Inventory (after arrival)'),
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=x_agent, y=data['orders'],
            name=f'{run_label} · Orders',
            mode='lines', line=dict(color=color, width=2.0, dash='dot'),
            legendgroup=lg, visible=_show('Order qty'),
        ), row=2, col=1)

        weekly_total = data['hold_c'] + data['ord_c'] + data['lost_c']
        fig.add_trace(go.Scatter(
            x=x_agent, y=weekly_total,
            name=f'{run_label} · Weekly total cost',
            mode='lines', line=dict(color=color, width=2.0),
            legendgroup=lg, visible=_show('Weekly total cost'),
        ), row=3, col=1)

        if x_plan:
            fig.add_trace(go.Scatter(
                x=x_plan, y=data['cum_cost'][:n_plan],
                name=f'{run_label} · Cumulative cost',
                mode='lines', line=dict(color=color, width=2.2),
                legendgroup=lg, visible=_show('Cumulative cost'),
            ), row=4, col=1)
        if x_proj:
            jx = x_agent[n_plan - 1:]
            jy = data['cum_cost'][n_plan - 1:]
            fig.add_trace(go.Scatter(
                x=jx, y=jy,
                name=f'{run_label} · Projected cumulative',
                mode='lines',
                line=dict(color=color, width=2.0, dash='dash'),
                legendgroup=lg, visible=_show('Projected cumulative cost'),
            ), row=4, col=1)

    if base_stock_results is None and runs:
        base_stock_results = getattr(runs[0], 'base_stock_results', None) or []

    _add_baseline_traces(fig, base_stock_results, x_plan, visible_baselines)

    week_labels = [str(w) for w in weeks]
    tick_step = max(1, len(weeks) // 24)
    tick_idx = list(range(0, len(weeks), tick_step))
    tick_vals = [x[i] for i in tick_idx]
    tick_text = [week_labels[i] for i in tick_idx]

    fig.update_layout(
        title=dict(
            text=f'Run Comparison · {product}<br><sup style="color:{MUTED}">{location}</sup>{title_suffix}',
            x=0.5, xanchor='center',
            font=dict(size=16, color=TUM_BLUE_DARK, family=FONT_FAMILY_PLOTLY),
        ),
        height=900,
        barmode='overlay',
        paper_bgcolor=BG,
        plot_bgcolor=PANEL,
        font=dict(family=FONT_FAMILY_PLOTLY, size=10, color=TEXT),
        legend=dict(
            orientation='h', yanchor='bottom', y=1.02, x=0,
            bgcolor='rgba(255,255,255,0.92)', bordercolor=GRID, borderwidth=1,
        ),
        margin=dict(l=60, r=30, t=110, b=60),
        hovermode='x unified',
    )

    fig.update_xaxes(
        tickvals=tick_vals, ticktext=tick_text, tickangle=40,
        gridcolor=GRID, linecolor=GRID, row=4, col=1,
    )
    for row in range(1, 4):
        fig.update_xaxes(showticklabels=False, gridcolor=GRID, linecolor=GRID, row=row, col=1)
    fig.update_xaxes(title_text='Week', title_font_color=MUTED, row=4, col=1)

    for ann in fig.layout.annotations:
        ann.font = dict(family=FONT_FAMILY_PLOTLY, size=11, color=TUM_BLUE_DARK)

    fig.update_yaxes(title_text='Units', gridcolor=GRID, linecolor=GRID, row=1, col=1)
    fig.update_yaxes(title_text='Units ordered', gridcolor=GRID, linecolor=GRID, row=2, col=1)
    fig.update_yaxes(title_text='Cost (€)', gridcolor=GRID, linecolor=GRID, row=3, col=1)
    fig.update_yaxes(title_text='Cumulative cost (€)', gridcolor=GRID, linecolor=GRID, row=4, col=1)
    fig.update_xaxes(range=[-0.5, len(weeks) - 0.5])

    return fig
