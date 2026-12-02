#!/bin/zsh
# Re-runs the analysis behind the report, in dependency order. Outputs go to results/.
# Needs the processed pannadata files in ~/.cache/pannadata/processed (see README, "Data").
set -e
cd "$(dirname "$0")"
PY=/opt/anaconda3/bin/python3
export OMP_NUM_THREADS=2
for s in concentration motivation_figures \
         defence_check style_fit k_selection style_fit_player transfer_crosscheck transfer_graph \
         chemistry minhash moneyball backtest; do
  echo "== $s"
  caffeinate -i $PY analysis/$s.py
done
