#!/usr/bin/env python3
"""Trains one run per (product, location, seed) across every combination in the scenario
CSV, so results can be inspected beyond the single Ice Cream Strawberry / Lissabon
combination everything else in this project has been validated on.

Runs in parallel (`--workers`, default 6) via ProcessPoolExecutor — the 36 combinations x
N seeds are fully independent, so this is CPU-bound throughput, not something a smarter
algorithm speeds up. Each worker pins itself to a single CPU thread (env vars set before
numpy/torch import + torch.set_num_threads(1)) so N workers roughly use N cores instead of
N processes each fighting over all cores via BLAS/OpenMP threading.

Each (product, location, seed) call goes through the normal `run_training_pipeline`, so
checkpoint selection and early stopping (`BestCostCallback`) apply exactly as they do for
any other run. Every job gets an explicit, job-unique `run_dir` (product + location + seed
encoded in the name) — the default auto-naming is second-granularity and would let two
seeds of the same product started in the same second silently share a directory once
several jobs run concurrently.

A tqdm progress bar tracks completions (bar itself, not this docstring's example, shows a
live ETA); each finished job also prints a one-line summary, and each worker prints the
moment it *starts* a job — with `--workers` less than the job count, most jobs sit queued
for a while, and without a start marker nothing appears on screen until the first batch
finishes, which reads as "stuck" even when it isn't.
`fitting_tests/by_combo_runs_overview.csv` is appended to immediately (file-locked, since
multiple workers write it concurrently), so partial results are usable even if the sweep is
interrupted.

Run standalone (still long — hours, not minutes; use nohup so it survives a closed
terminal):

    nohup .venv/bin/python diagnostics/sweep_all_combos.py > fitting_tests/by_combo_sweep.log 2>&1 &
    disown
    tail -f fitting_tests/by_combo_sweep.log

    python diagnostics/sweep_all_combos.py --workers 8     # more parallelism
    python diagnostics/sweep_all_combos.py --seeds 42 1 7  # more seeds per combo

One seed at a time over a chosen subset — lets you inspect the accumulated result after
each wave and decide whether the next one is still worth its runtime:

    python diagnostics/sweep_all_combos.py --combos-file fitting_tests/notable_combos.tsv --seeds 7
"""
import argparse
import csv
import fcntl
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_CSV_PATH = str(ROOT / 'demand_scenarios' / 'generated_demand_scenarios.csv')
CSV_COLUMNS = ['product', 'location', 'seed', 'run_dir', 'total_cost', 'service_level',
              'total_ordered', 'avg_inventory', 'best_timesteps', 'stopped_early',
              'elapsed_sec', 'kpis_are_held_out']


def load_combos(csv_path, combos_file=None):
    """All (product, location) pairs in the scenario CSV, or the subset named in a file.

    `combos_file` holds one tab-separated `product<TAB>location` per line; blank lines and
    `#` comments are skipped. Every entry is checked against the CSV and an unknown pair
    raises — a typo must fail loudly here rather than silently training a smaller set than
    the caller believes they asked for.
    """
    import pandas as pd
    df = pd.read_csv(csv_path, usecols=['Product', 'Location'])
    df['Product'] = df['Product'].str.strip()
    df['Location'] = df['Location'].str.strip()
    available = sorted(set(zip(df['Product'], df['Location'])))

    if not combos_file:
        return available

    wanted = []
    for lineno, raw in enumerate(Path(combos_file).read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        parts = [p.strip() for p in line.split('\t') if p.strip()]
        if len(parts) != 2:
            raise ValueError(f'{combos_file}:{lineno}: expected "product<TAB>location", '
                             f'got {raw!r}')
        wanted.append((parts[0], parts[1]))

    unknown = [c for c in wanted if c not in set(available)]
    if unknown:
        raise ValueError(f'{combos_file}: not present in {csv_path}: {unknown}')
    if not wanted:
        raise ValueError(f'{combos_file}: no combinations found')
    return sorted(set(wanted))


def append_row_locked(out_csv, row):
    """Append one CSV row, guarded by an OS file lock (fcntl.flock).

    Several worker processes write to the same overview file; without locking, two
    concurrent appends can interleave mid-line. Opening/closing per call costs nothing at
    72 calls total.
    """
    is_new = not out_csv.exists()
    with open(out_csv, 'a', newline='') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        writer = csv.writer(f)
        if is_new:
            writer.writerow(CSV_COLUMNS)
        writer.writerow(row)
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def _run_one(job):
    """Runs in a worker process. Heavy imports happen here, after the thread-count env
    vars are set, so each worker's BLAS/OpenMP pool is single-threaded regardless of what
    the parent process already imported."""
    product, location, seed, timesteps, csv_path = job

    # Printed the moment a worker actually picks up this job — not when it was submitted.
    # With --workers < total jobs, most jobs sit queued for a while; without this, nothing
    # appears on screen for however long the first batch takes to train, which reads as
    # "nothing is happening" even though it is. Raw print from a child process, so it can
    # land mid-redraw of the parent's progress bar — cosmetic only, the next bar tick fixes it.
    print(f'[start] {product} @ {location}  seed {seed}', flush=True)

    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
               'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = '1'

    sys.path.insert(0, str(ROOT))
    import torch
    torch.set_num_threads(1)
    from inventory_ppo import TrainingConfig, product_slug, run_training_pipeline

    stamp = datetime.now().strftime('%Y-%m-%d_%H%M%S')
    run_dir = (ROOT / 'runs' /
              f'{stamp}_{product_slug(product)}__{product_slug(location)}__seed{seed}')

    t0 = time.time()
    cfg = TrainingConfig(csv_path=csv_path, product=product, location=location, seed=seed,
                         timesteps=timesteps, verbose=0)
    try:
        res = run_training_pipeline(cfg, run_dir=run_dir, verbose=False)
    except Exception as e:
        return {'product': product, 'location': location, 'seed': seed,
                'error': str(e), 'elapsed_sec': round(time.time() - t0, 1)}

    return {
        'product': product, 'location': location, 'seed': seed,
        'run_dir': str(res.run_dir), 'total_cost': res.total_cost,
        'service_level': res.service_level, 'total_ordered': res.total_ordered,
        'avg_inventory': res.avg_inventory, 'best_timesteps': res.best_timesteps,
        'stopped_early': res.stopped_early, 'elapsed_sec': round(time.time() - t0, 1),
        'kpis_are_held_out': res.split.get('kpis_are_held_out'),
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--csv-path', default=DEFAULT_CSV_PATH)
    p.add_argument('--combos-file', default=None,
                   help='restrict to the product/location pairs listed in this file '
                        '(one "product<TAB>location" per line). Default: every combination '
                        'in the scenario CSV.')
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 1],
                   help='seeds trained per combination (default: %(default)s)')
    p.add_argument('--timesteps', type=int, default=5_000_000,
                   help='ceiling; BestCostCallback + early stopping usually cuts this '
                        'far short (default: %(default)s)')
    p.add_argument('--out-csv', default=str(ROOT / 'fitting_tests' / 'by_combo_runs_overview.csv'))
    p.add_argument('--workers', type=int, default=6,
                   help='parallel training jobs (default: %(default)s). Each worker is '
                        'pinned to 1 CPU thread. This machine has 10 cores (4P+6E) — 6 '
                        'leaves headroom for everything else running; push to 8-9 for max '
                        'throughput if the machine is otherwise idle.')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    combos = load_combos(args.csv_path, args.combos_file)
    jobs = [(p, l, s, args.timesteps, args.csv_path) for p, l in combos for s in args.seeds]
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    total = len(jobs)
    print(f'{len(combos)} combinations x {len(args.seeds)} seeds = {total} runs, '
          f'{args.workers} parallel workers', flush=True)
    if args.combos_file:
        print(f'combos restricted by: {args.combos_file}', flush=True)
    print(f'seeds: {args.seeds}   timesteps ceiling: {args.timesteps:,}\n'
          f'overview: {out_csv}', flush=True)

    n_errors = 0
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run_one, job): job for job in jobs}
        # tqdm.write (not print) for anything printed alongside the bar — plain print()
        # here would tear the bar's carriage-return redraw mid-line. The [start] lines from
        # worker processes bypass this (raw print, different process) and can still cause a
        # one-line flicker; the bar's own next tick repairs it, no data lost.
        bar = tqdm(as_completed(futures), total=total, desc='Sweep', unit='run',
                  dynamic_ncols=True)
        for fut in bar:
            product, location, seed, _, _ = futures[fut]
            row = fut.result()
            if 'error' in row:
                n_errors += 1
                tqdm.write(f'  FEHLER  {product} @ {location}  seed {seed}: {row["error"]}')
                bar.set_postfix_str(f'Fehler: {n_errors}')
                append_row_locked(out_csv, [product, location, seed, '', '', '', '', '',
                                           '', '', row['elapsed_sec'],
                                           f'ERROR: {row["error"]}'])
            else:
                tqdm.write(f'  {product} @ {location}  seed {seed}  '
                          f'fertig in {row["elapsed_sec"]/60:.1f} min | '
                          f'held-out {row["total_cost"]:,.0f} EUR | '
                          f'SL {row["service_level"]:.1f}% | ordered {row["total_ordered"]:,} | '
                          f'avg inv {row["avg_inventory"]:,.0f} | '
                          f'kept @ {row["best_timesteps"]:,} '
                          f'({"early stop" if row["stopped_early"] else "full budget"})')
                bar.set_postfix_str(f'zuletzt: {row["total_cost"]:,.0f} EUR '
                                    f'({product[:22]})' + (f' | Fehler: {n_errors}'
                                                            if n_errors else ''))
                append_row_locked(out_csv, [row['product'], row['location'], row['seed'],
                                           row['run_dir'], row['total_cost'],
                                           row['service_level'], row['total_ordered'],
                                           row['avg_inventory'], row['best_timesteps'],
                                           row['stopped_early'], row['elapsed_sec'],
                                           row['kpis_are_held_out']])

    print(f'\n=== ALLE {total} RUNS FERTIG in {(time.time() - t_start) / 60:.1f} min '
          f'({n_errors} Fehler) ===', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
