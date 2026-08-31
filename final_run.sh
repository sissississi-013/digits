#!/usr/bin/env sh
set -e
cd /Users/sissi/wc-forge
echo "waiting for landmark extraction to finish..."
while [ "$(ls derived/landmarks | wc -l | tr -d ' ')" -lt 98 ]; do sleep 20; done
echo "extraction complete: $(ls derived/landmarks | wc -l | tr -d ' ')/98"
PY=.venv/bin/python
echo "== traces ==";    $PY export_traces.py
echo "== bundles ==";   $PY prepare_bundles.py
echo "== benchmark =="; .venv/bin/modal run modal_bench.py --seeds 20
echo "== metrics ==";   $PY build_metrics.py
echo "== validity =="; $PY analyze_validity.py
echo "== plates ==";    $PY render_all_plates.py
echo "ALL DONE"
