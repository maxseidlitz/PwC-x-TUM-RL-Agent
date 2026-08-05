#!/usr/bin/env bash
# setup_and_run.sh — Set up the environment and run the full FittingTest validation.
#
# Usage:   ./setup_and_run.sh
# Requires: repo cloned, this script placed in the repo root.

set -euo pipefail

# --- 0. Move to the repo root, regardless of where the script is called from -------------
cd "$(dirname "${BASH_SOURCE[0]}")"
echo "==> Working directory: $(pwd)"

# --- 1. Check Python ------------------------------------------------------------------------
if ! command -v python3 &>/dev/null; then
  echo "ERROR: python3 not found. Please install Python 3 (e.g. 'brew install python')." >&2
  exit 1
fi
echo "==> Found Python version: $(python3 --version)"

# --- 2. Create virtual environment (only if it doesn't exist yet) --------------------------
if [ ! -d ".venv" ]; then
  echo "==> Creating virtual environment in .venv/"
  python3 -m venv .venv
else
  echo "==> .venv already exists, reusing it"
fi

# --- 3. Install dependencies ------------------------------------------------------------------
echo "==> Installing/updating requirements (can take a few minutes, especially for torch)"
.venv/bin/pip install --upgrade pip --quiet
.venv/bin/pip install -r requirements.txt

# --- 4. Data check: is the demand CSV present? ------------------------------------------------
CSV_PATH="demand_scenarios/generated_demand_scenarios.csv"
if [ ! -s "$CSV_PATH" ]; then
  echo "ERROR: $CSV_PATH is missing or empty." >&2
  echo "       This file (~21 MB) is required by FittingTest.py." >&2
  echo "       Please make sure it was included when the repo was cloned/copied." >&2
  exit 1
fi
echo "==> Demand data found ($(du -h "$CSV_PATH" | cut -f1))"

# --- 5. Detect CPU cores and derive a thread budget -------------------------------------------
# Rule: 60% of logical cores, rounded down, minimum 1.
#   10 cores -> 6 threads   |   12 cores -> 7 threads
# This only caps the CPU threads PyTorch/NumPy use per training step — it does NOT run
# the 5 seeds in parallel. They still train one after another.
CORES="$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || python3 -c 'import os; print(os.cpu_count())')"
THREADS=$(( CORES * 60 / 100 ))
if [ "$THREADS" -lt 1 ]; then THREADS=1; fi

echo "==> Detected CPU cores: $CORES  ->  using $THREADS threads for training"

export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export VECLIB_MAXIMUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"

# --- 6. Run the validation test -----------------------------------------------------------------
# 5 seeds x up to 5,000,000 steps each, with early stopping — took ~34 minutes for us.
echo "==> Starting FittingTest.py (5 seeds, full default configuration)"
echo "    Expect roughly 20-40 minutes depending on your CPU."
.venv/bin/python FittingTest.py

echo "==> Done. Results are saved under fitting_tests/<timestamp>/"