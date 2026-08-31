#!/usr/bin/env sh
# Rebuild every derived artefact from the cached landmarks. Idempotent.
# Assumes pull.py / pull_subset.py / pull_breadth.py and extract_landmarks.py have run.
set -e
PY=.venv/bin/python
echo "== 1/6 trace binaries for the browser =="
$PY export_traces.py
echo "== 2/6 plates =="
$PY render_all_plates.py
echo "== 3/6 forecasting windows =="
$PY prepare_bundles.py
echo "== 4/6 benchmark (Modal fan-out; set LOCAL=1 to run on this machine) =="
if [ "${LOCAL:-0}" = "1" ]; then
  $PY bench_forecast.py 0,1,2,3,4
else
  .venv/bin/modal run modal_bench.py --seeds "${SEEDS:-20}"
fi
echo "== 5/6 metrics (folds in the benchmark result) =="
$PY build_metrics.py
echo "== 6/6 validation: does the cheap audit predict the expensive outcome? =="
$PY analyze_validity.py
echo
echo "done. serve with:  $PY -m http.server 8899 --directory app"
