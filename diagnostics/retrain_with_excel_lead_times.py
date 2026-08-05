#!/usr/bin/env python3
"""Rebuild combo runs with per-(product, location) lead times from Sample Data Excel.

The scenario CSV has no lead-time column; historical sweeps under ``runs/`` therefore
used a fixed ``lead_time=2``. The Excel ``Lead Time`` sheet has 1 / 2 / 7 by combo.

This script:

1. Leaves ``--source-runs`` (default ``runs/``) untouched.
2. Writes everything under a fresh ``--out-runs`` directory (default
   ``runs_lt_corrected/``).
3. **Copies** runs whose trained lead time already matches Excel (typically LT=2).
4. **Retrains** the rest with the Excel lead time into ``--out-runs``.
5. Writes a new overview CSV; never overwrites the old one.

Progress: plan + initial ETA at start, live tqdm ETA while training, and a mid-run
refresh of the remaining-time estimate from completed wall times.

Typical usage (hours; use nohup if the terminal may close)::

    # Preview only
    python diagnostics/retrain_with_excel_lead_times.py --dry-run

    # Copy reusable runs + retrain the rest (default: 6 workers)
    nohup .venv/bin/python diagnostics/retrain_with_excel_lead_times.py \\
        > fitting_tests/retrain_lt_corrected.log 2>&1 &
    disown
    tail -f fitting_tests/retrain_lt_corrected.log

    # Seed-42 report only
    python diagnostics/retrain_with_excel_lead_times.py --seeds 42 --workers 6

Afterward, rebuild the seed-42 report from the new folder::

    python diagnostics/seed42_overview.py \\
        --runs-dir runs_lt_corrected --date 2026-08-05 --seed 42 \\
        --out reports/2026-08-05_seed42_lt_corrected
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_CSV_PATH = str(ROOT / 'demand_scenarios' / 'generated_demand_scenarios.csv')
DEFAULT_EXCEL = str(ROOT / 'Sample Data RL4IM UPDATED_with_scenarios_v3.xlsx')
DEFAULT_SOURCE_OVERVIEW = str(ROOT / 'fitting_tests' / 'by_combo_runs_overview.csv')
DEFAULT_SOURCE_RUNS = str(ROOT / 'runs')
DEFAULT_OUT_RUNS = str(ROOT / 'runs_lt_corrected')
DEFAULT_OUT_OVERVIEW = str(ROOT / 'fitting_tests' / 'by_combo_runs_overview_lt_corrected.csv')

CSV_COLUMNS = [
    'product', 'location', 'seed', 'run_dir', 'excel_lead_time', 'action',
    'total_cost', 'service_level', 'total_ordered', 'avg_inventory',
    'best_timesteps', 'stopped_early', 'elapsed_sec', 'kpis_are_held_out',
    'source_run_dir',
]


def _fmt_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f'{h}h {m:02d}m {s:02d}s'
    if m:
        return f'{m}m {s:02d}s'
    return f'{s}s'


def _read_overview(path: Path) -> list[dict]:
    """Load the combo overview; tolerant of padded column names/values."""
    rows = []
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f'{path}: empty CSV')
        field_map = {name.strip(): name for name in reader.fieldnames}
        required = ['product', 'location', 'seed', 'run_dir', 'elapsed_sec']
        for col in required:
            if col not in field_map:
                raise ValueError(f'{path}: missing column {col!r} '
                                 f'(have {sorted(field_map)})')
        for raw in reader:
            product = str(raw[field_map['product']]).strip()
            location = str(raw[field_map['location']]).strip()
            seed_s = str(raw[field_map['seed']]).strip()
            run_dir = str(raw[field_map['run_dir']]).strip()
            if not product or not run_dir or run_dir.upper().startswith('ERROR'):
                continue
            try:
                seed = int(float(seed_s))
            except ValueError:
                continue
            try:
                elapsed = float(str(raw[field_map['elapsed_sec']]).strip() or 0)
            except ValueError:
                elapsed = 0.0

            def _get(col, default=''):
                src = field_map.get(col)
                if src is None:
                    return default
                return str(raw[src]).strip()

            rows.append({
                'product': product,
                'location': location,
                'seed': seed,
                'run_dir': run_dir,
                'elapsed_sec': elapsed,
                'total_cost': _get('total_cost'),
                'service_level': _get('service_level'),
                'total_ordered': _get('total_ordered'),
                'avg_inventory': _get('avg_inventory'),
                'best_timesteps': _get('best_timesteps'),
                'stopped_early': _get('stopped_early'),
                'kpis_are_held_out': _get('kpis_are_held_out'),
            })
    return rows


def _run_lead_time(run_dir: Path) -> int | None:
    cfg = run_dir / 'config.json'
    if not cfg.exists():
        return None
    try:
        return int(json.loads(cfg.read_text()).get('lead_time'))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def plan_jobs(overview_rows, lt_table, seeds, source_runs: Path):
    """Split overview rows into copy vs retrain vs skip."""
    seed_set = set(seeds) if seeds else None
    copy_jobs, retrain_jobs, skipped = [], [], []

    for row in overview_rows:
        if seed_set is not None and row['seed'] not in seed_set:
            continue
        src = Path(row['run_dir'])
        if not src.is_absolute():
            src = source_runs / src.name
        if not src.exists():
            skipped.append({**row, 'reason': f'missing source {src}'})
            continue

        key = (row['product'].strip(), row['location'].strip())
        if key not in lt_table:
            skipped.append({**row, 'reason': 'no Excel lead time for combo'})
            continue
        excel_lt = int(lt_table[key])

        trained_lt = _run_lead_time(src)
        if trained_lt is None:
            trained_lt = 2  # historical default when config is unreadable

        entry = {
            **row,
            'source_run_dir': str(src),
            'excel_lead_time': int(excel_lt),
            'trained_lead_time': int(trained_lt),
        }
        if int(trained_lt) == int(excel_lt):
            copy_jobs.append(entry)
        else:
            retrain_jobs.append(entry)

    return copy_jobs, retrain_jobs, skipped


def append_row_locked(out_csv: Path, row: list):
    is_new = not out_csv.exists()
    with open(out_csv, 'a', newline='') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        writer = csv.writer(f)
        if is_new:
            writer.writerow(CSV_COLUMNS)
        writer.writerow(row)
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def copy_one(job, out_runs: Path) -> dict:
    """Copy a matching run into out_runs; write a small provenance sidecar."""
    src = Path(job['source_run_dir'])
    dest = out_runs / src.name
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    provenance = {
        'action': 'copied',
        'reason': 'trained_lead_time_matches_excel',
        'excel_lead_time': job['excel_lead_time'],
        'trained_lead_time': job['trained_lead_time'],
        'source_run_dir': str(src),
        'copied_at': datetime.now().isoformat(timespec='seconds'),
    }
    (dest / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    return {
        **job,
        'action': 'copied',
        'run_dir': str(dest),
        'elapsed_sec': 0.0,
    }


def _run_one(job_tuple):
    """Worker: retrain one combo with Excel lead time into out_runs."""
    (product, location, seed, lead_time, timesteps, csv_path, out_runs) = job_tuple

    print(f'[start] {product} @ {location}  seed {seed}  LT={lead_time}', flush=True)

    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = '1'

    sys.path.insert(0, str(ROOT))
    import torch
    torch.set_num_threads(1)
    from inventory_ppo import TrainingConfig, product_slug, run_training_pipeline

    stamp = datetime.now().strftime('%Y-%m-%d_%H%M%S')
    run_dir = (Path(out_runs) /
               f'{stamp}_{product_slug(product)}__{product_slug(location)}__seed{seed}')

    t0 = time.time()
    cfg = TrainingConfig(
        csv_path=csv_path,
        product=product,
        location=location,
        seed=seed,
        lead_time=int(lead_time),
        timesteps=timesteps,
        verbose=0,
    )
    try:
        res = run_training_pipeline(cfg, run_dir=run_dir, verbose=False)
    except Exception as e:
        return {
            'product': product, 'location': location, 'seed': seed,
            'excel_lead_time': lead_time, 'action': 'retrain',
            'error': str(e), 'elapsed_sec': round(time.time() - t0, 1),
            'source_run_dir': '',
        }

    provenance = {
        'action': 'retrained',
        'reason': 'excel_lead_time_differs_from_source_run',
        'excel_lead_time': int(lead_time),
        'finished_at': datetime.now().isoformat(timespec='seconds'),
    }
    (Path(res.run_dir) / 'provenance.json').write_text(
        json.dumps(provenance, indent=2) + '\n'
    )

    return {
        'product': product, 'location': location, 'seed': seed,
        'run_dir': str(res.run_dir), 'excel_lead_time': lead_time,
        'action': 'retrained',
        'total_cost': res.total_cost, 'service_level': res.service_level,
        'total_ordered': res.total_ordered, 'avg_inventory': res.avg_inventory,
        'best_timesteps': res.best_timesteps, 'stopped_early': res.stopped_early,
        'elapsed_sec': round(time.time() - t0, 1),
        'kpis_are_held_out': res.split.get('kpis_are_held_out'),
        'source_run_dir': '',
    }


def _overview_row(job: dict) -> list:
    return [
        job.get('product', ''),
        job.get('location', ''),
        job.get('seed', ''),
        job.get('run_dir', ''),
        job.get('excel_lead_time', ''),
        job.get('action', ''),
        job.get('total_cost', ''),
        job.get('service_level', ''),
        job.get('total_ordered', ''),
        job.get('avg_inventory', ''),
        job.get('best_timesteps', ''),
        job.get('stopped_early', ''),
        job.get('elapsed_sec', ''),
        job.get('kpis_are_held_out', ''),
        job.get('source_run_dir', ''),
    ]


def print_plan(copy_jobs, retrain_jobs, skipped, workers: int):
    hist = [j['elapsed_sec'] for j in retrain_jobs if j.get('elapsed_sec')]
    mean_sec = (sum(hist) / len(hist)) if hist else 15 * 60
    # Prior wall times were under LT=2; keep as baseline ETA, note uncertainty for LT=7.
    serial = mean_sec * len(retrain_jobs)
    parallel = serial / max(workers, 1)

    print('=' * 72)
    print('Lead-time corrected run rebuild')
    print('=' * 72)
    print(f'  Copy (Excel LT matches trained LT): {len(copy_jobs)}')
    print(f'  Retrain (Excel LT differs):         {len(retrain_jobs)}')
    print(f'  Skipped:                            {len(skipped)}')
    if retrain_jobs:
        by_lt: dict[int, int] = {}
        for j in retrain_jobs:
            by_lt[j['excel_lead_time']] = by_lt.get(j['excel_lead_time'], 0) + 1
        print(f'  Retrain by Excel LT: {dict(sorted(by_lt.items()))}')
        print(f'  Historical mean job time (LT=2 era): {_fmt_duration(mean_sec)}')
        print(f'  Initial ETA ({workers} workers, ideal):  {_fmt_duration(parallel)}'
              f'  (serial {_fmt_duration(serial)})')
        print('  Note: LT=1/7 may finish faster or slower than the LT=2 history.')
    if skipped:
        print('  Skip reasons (first 5):')
        for s in skipped[:5]:
            print(f'    - {s["product"]} @ {s["location"]} seed {s["seed"]}: {s["reason"]}')
    print('=' * 72, flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument('--csv-path', default=DEFAULT_CSV_PATH)
    p.add_argument('--excel', default=DEFAULT_EXCEL,
                   help='Sample Data Excel with Lead Time sheet')
    p.add_argument('--source-overview', default=DEFAULT_SOURCE_OVERVIEW,
                   help='Existing combo overview (read-only)')
    p.add_argument('--source-runs', default=DEFAULT_SOURCE_RUNS,
                   help='Existing runs directory (read-only; never modified)')
    p.add_argument('--out-runs', default=DEFAULT_OUT_RUNS,
                   help='New directory for copied + retrained runs')
    p.add_argument('--out-overview', default=DEFAULT_OUT_OVERVIEW,
                   help='New overview CSV (does not overwrite the old one)')
    p.add_argument('--seeds', type=int, nargs='+', default=None,
                   help='Restrict to these seeds (default: all seeds in overview)')
    p.add_argument('--timesteps', type=int, default=5_000_000)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--dry-run', action='store_true',
                   help='Plan only — no copy, no train, no overview writes')
    p.add_argument('--copy-only', action='store_true',
                   help='Only copy matching runs; skip retraining')
    p.add_argument('--retrain-only', action='store_true',
                   help='Only retrain mismatched runs; skip copying')
    p.add_argument('--overwrite-overview', action='store_true',
                   help='Delete out-overview if it already exists before writing')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.copy_only and args.retrain_only:
        raise SystemExit('Use only one of --copy-only / --retrain-only')

    from inventory_ppo import load_lead_time_table

    source_overview = Path(args.source_overview)
    source_runs = Path(args.source_runs)
    out_runs = Path(args.out_runs)
    out_overview = Path(args.out_overview)

    if not source_overview.exists():
        raise SystemExit(f'Source overview not found: {source_overview}')

    lt_table = load_lead_time_table(args.excel)
    overview_rows = _read_overview(source_overview)
    copy_jobs, retrain_jobs, skipped = plan_jobs(
        overview_rows, lt_table, args.seeds, source_runs,
    )

    print_plan(copy_jobs, retrain_jobs, skipped, args.workers)
    print(f'Source runs (untouched): {source_runs.resolve()}')
    print(f'Output runs:             {out_runs.resolve()}')
    print(f'Output overview:         {out_overview.resolve()}', flush=True)

    if args.dry_run:
        print('\n[dry-run] No files written. Re-run without --dry-run to execute.')
        return 0

    out_runs.mkdir(parents=True, exist_ok=True)
    out_overview.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite_overview and out_overview.exists():
        out_overview.unlink()

    t_wall0 = time.time()
    n_errors = 0

    # ------------------------------------------------------------------
    # Phase 1: copy
    # ------------------------------------------------------------------
    if not args.retrain_only:
        print(f'\n--- Phase 1/2: copying {len(copy_jobs)} matching runs ---', flush=True)
        t_copy0 = time.time()
        for job in tqdm(copy_jobs, desc='Copy', unit='run', dynamic_ncols=True):
            result = copy_one(job, out_runs)
            # Preserve KPI fields from the source overview row.
            append_row_locked(out_overview, _overview_row({
                **job,
                **{k: job.get(k, '') for k in (
                    'total_cost', 'service_level', 'total_ordered', 'avg_inventory',
                    'best_timesteps', 'stopped_early', 'kpis_are_held_out',
                )},
                'action': 'copied',
                'run_dir': result['run_dir'],
                'elapsed_sec': 0.0,
            }))
        print(f'Copy done in {_fmt_duration(time.time() - t_copy0)}', flush=True)
    else:
        print('\n--- Phase 1/2: skipped (--retrain-only) ---', flush=True)

    # ------------------------------------------------------------------
    # Phase 2: retrain
    # ------------------------------------------------------------------
    if args.copy_only or not retrain_jobs:
        print('\n--- Phase 2/2: no retrains ---', flush=True)
        print(f'\n=== DONE in {_fmt_duration(time.time() - t_wall0)} '
              f'({n_errors} errors) ===', flush=True)
        return 0

    print(f'\n--- Phase 2/2: retraining {len(retrain_jobs)} combos '
          f'({args.workers} workers) ---', flush=True)
    hist = [j['elapsed_sec'] for j in retrain_jobs if j.get('elapsed_sec')]
    mean_prior = (sum(hist) / len(hist)) if hist else 15 * 60
    eta0 = mean_prior * len(retrain_jobs) / max(args.workers, 1)
    print(f'Initial retrain ETA ≈ {_fmt_duration(eta0)} '
          f'(based on prior LT=2 wall times)', flush=True)

    worker_jobs = [
        (j['product'], j['location'], j['seed'], j['excel_lead_time'],
         args.timesteps, args.csv_path, str(out_runs))
        for j in retrain_jobs
    ]

    completed_times: list[float] = []
    t_train0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run_one, job): job for job in worker_jobs}
        bar = tqdm(as_completed(futures), total=len(futures), desc='Retrain',
                   unit='run', dynamic_ncols=True)
        for fut in bar:
            product, location, seed, lead_time, *_ = futures[fut]
            row = fut.result()
            if 'error' in row:
                n_errors += 1
                tqdm.write(f'  FEHLER  {product} @ {location}  seed {seed}  '
                           f'LT={lead_time}: {row["error"]}')
                append_row_locked(out_overview, [
                    product, location, seed, '', lead_time, 'ERROR',
                    '', '', '', '', '', '', row['elapsed_sec'],
                    f'ERROR: {row["error"]}', '',
                ])
            else:
                completed_times.append(float(row['elapsed_sec']))
                tqdm.write(
                    f'  {product} @ {location}  seed {seed}  LT={lead_time}  '
                    f'fertig in {row["elapsed_sec"]/60:.1f} min | '
                    f'held-out {row["total_cost"]:,.0f} EUR | '
                    f'SL {row["service_level"]:.1f}% | '
                    f'kept @ {row["best_timesteps"]:,}'
                )
                append_row_locked(out_overview, _overview_row(row))

            done = len(completed_times) + (n_errors if 'error' in row else 0)
            # Recount properly from bar
            done = bar.n
            remaining = len(futures) - done
            if completed_times:
                mean_obs = sum(completed_times) / len(completed_times)
                # Parallel ETA: remaining work / workers, using observed mean
                eta = mean_obs * remaining / max(args.workers, 1)
                elapsed = time.time() - t_train0
                finish_at = datetime.now() + timedelta(seconds=eta)
                bar.set_postfix_str(
                    f'ETA {_fmt_duration(eta)} · fertig ~{finish_at.strftime("%H:%M")} · '
                    f'mean {_fmt_duration(mean_obs)}' +
                    (f' · Fehler {n_errors}' if n_errors else '')
                )
                # Periodic plain-text refresh (every 3 completions) so nohup logs
                # also show an updated ETA without depending on tqdm redraws.
                if done % 3 == 0 or remaining == 0:
                    tqdm.write(
                        f'  [progress] {done}/{len(futures)} fertig | '
                        f'elapsed {_fmt_duration(elapsed)} | '
                        f'remaining ETA {_fmt_duration(eta)} | '
                        f'≈ done {finish_at.strftime("%Y-%m-%d %H:%M")}'
                    )

    print(f'\n=== DONE in {_fmt_duration(time.time() - t_wall0)} '
          f'({n_errors} errors) ===', flush=True)
    print(f'New runs:     {out_runs}')
    print(f'New overview: {out_overview}')
    print('Old runs/overview untouched.', flush=True)
    return 0 if n_errors == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
