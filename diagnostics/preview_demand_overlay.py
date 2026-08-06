#!/usr/bin/env python3
"""One-run preview of the demand-overlay detail figure (same as seed42 report details).

Production implementation lives in ``ui/dashboard.build_demand_overlay_figure``;
``diagnostics/seed42_overview.py`` uses that for all detail PNGs.

Examples::

    python diagnostics/preview_demand_overlay.py
    python diagnostics/preview_demand_overlay.py --run-dir runs_lt_corrected/<run> --html
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UI_DIR = ROOT / 'ui'
for _p in (ROOT, UI_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dashboard import build_demand_overlay_figure  # noqa: E402
from run_loader import load_run  # noqa: E402

DEFAULT_RUN = (
    ROOT / 'runs_lt_corrected' /
    '2026-08-05_104850_ice-cream-chocolate-flavor__logistics-hub-lissabon__seed42'
)


def resolve_run_dir(arg: str | None) -> Path:
    if arg:
        p = Path(arg)
        if not p.is_absolute():
            p = ROOT / p
        if not p.is_dir():
            raise SystemExit(f'Run dir not found: {p}')
        return p

    if DEFAULT_RUN.is_dir():
        return DEFAULT_RUN

    candidates = sorted((ROOT / 'runs_lt_corrected').glob(
        '*ice-cream-chocolate-flavor__logistics-hub-lissabon__seed42'
    ))
    if not candidates:
        candidates = sorted((ROOT / 'runs_lt_corrected').glob('*__seed42'))
    if not candidates:
        candidates = sorted((ROOT / 'runs').glob('*__seed42'))
    if not candidates:
        raise SystemExit('No run directory found. Pass --run-dir explicitly.')
    return candidates[-1]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', default=None)
    p.add_argument('--out', type=Path, default=None)
    p.add_argument('--html', action='store_true')
    p.add_argument('--no-baseline', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    run_dir = resolve_run_dir(args.run_dir)
    run = load_run(run_dir)
    print(f'Run: {run_dir}')
    print(f'  {run.summary.product} @ {run.summary.location}  '
          f'LT={run.lead_time}  weeks={len(run.records)}')

    fig, _kpis = build_demand_overlay_figure(
        run,
        visible_baselines=set() if args.no_baseline else None,
    )

    out = args.out
    if out is None:
        slug_p = run.summary.product.lower().replace(' ', '-')
        slug_l = run.summary.location.lower().replace(' ', '-')
        out = ROOT / 'reports' / '_preview' / f'demand_overlay__{slug_p}__{slug_l}.png'
    else:
        out = Path(out)
        if not out.is_absolute():
            out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)

    fig.write_image(str(out), width=1500, height=960, scale=2)
    print(f'Wrote {out}')

    if args.html:
        html_path = out.with_suffix('.html')
        fig.write_html(str(html_path), include_plotlyjs='cdn')
        print(f'Wrote {html_path}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
