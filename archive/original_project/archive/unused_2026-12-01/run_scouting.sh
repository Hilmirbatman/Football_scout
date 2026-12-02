#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [ -n "${SCOUTING_PYTHON:-}" ]; then
  PY="$SCOUTING_PYTHON"
elif [ -x /opt/anaconda3/bin/python3 ]; then
  PY=/opt/anaconda3/bin/python3
else
  PY=python3
fi
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
"$PY" -m unittest discover -s tests -v
"$PY" analysis/scouting_pipeline.py
"$PY" analysis/course_extension.py
echo "Evaluation complete. See results/scouting/ and submission/scouting_report_draft.pdf."
