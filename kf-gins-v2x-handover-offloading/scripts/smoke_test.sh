#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT/python_proxy"

python src/validate_manuscript_numbers.py \
  --summary results/official_csv/summary.csv \
  --speed 30 --sigma 12 \
  --out results/official_csv/manuscript_number_validation.csv
python src/check_reproducibility.py --mode cached --base results/official_csv

rm -rf results/_smoke
mkdir -p results/_smoke
python src/make_berlin_demo_trace.py \
  --rows 360 \
  --seed 7 \
  --out results/_smoke/berlin_trace_demo.csv
python src/run_berlin_experiment.py \
  --config configs/smoke_test.json \
  --trace results/_smoke/berlin_trace_demo.csv \
  --out results/_smoke/berlin_demo_csv
python src/check_reproducibility.py \
  --mode smoke \
  --smoke-out results/_smoke/berlin_demo_csv

echo "Smoke test passed. Demo outputs are under python_proxy/results/_smoke/."
