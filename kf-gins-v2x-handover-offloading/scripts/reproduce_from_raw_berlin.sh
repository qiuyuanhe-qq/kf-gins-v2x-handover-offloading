#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT/python_proxy"

RAW_CELLULAR="${1:-data/berlin_v2x/raw/cellular_dataframe.parquet}"
RAW_SIDELINK="${2:-}"
PROCESSED="data/berlin_v2x/processed/berlin_trace.csv"
OUT_DIR="results/berlin_csv"
FIG_DIR="results/berlin_figs"
MANUSCRIPT_FIG_DIR="results/manuscript_figs"

if [[ ! -f "$RAW_CELLULAR" ]]; then
  echo "Official Berlin V2X cellular parquet file not found: $RAW_CELLULAR" >&2
  echo "Download it from the official Berlin V2X release and pass the file path as argument 1." >&2
  exit 2
fi

mkdir -p "$(dirname "$PROCESSED")"
if [[ -n "$RAW_SIDELINK" && -f "$RAW_SIDELINK" ]]; then
  python src/berlin_v2x_adapter.py \
    --input "$RAW_CELLULAR" \
    --sidelink "$RAW_SIDELINK" \
    --output "$PROCESSED"
else
  python src/berlin_v2x_adapter.py \
    --input "$RAW_CELLULAR" \
    --output "$PROCESSED"
fi

python src/run_berlin_experiment.py \
  --config configs/sweep_berlin_v2x.json \
  --trace "$PROCESSED" \
  --out "$OUT_DIR"

python src/plot_results.py \
  --summary "$OUT_DIR/summary.csv" \
  --sensitivity "$OUT_DIR/sensitivity.csv" \
  --out "$FIG_DIR" \
  --sigma 12 --speed 30

python src/make_combined_figure.py \
  --summary "$OUT_DIR/summary.csv" \
  --sensitivity "$OUT_DIR/sensitivity.csv" \
  --out "$MANUSCRIPT_FIG_DIR" \
  --sigma 12 --speed 30

python src/validate_manuscript_numbers.py \
  --summary "$OUT_DIR/summary.csv" \
  --speed 30 --sigma 12 \
  --out "$OUT_DIR/manuscript_number_validation.csv"

python src/check_reproducibility.py --mode smoke --smoke-out "$OUT_DIR"

echo "Raw Berlin V2X reproduction finished. Results: python_proxy/$OUT_DIR"
