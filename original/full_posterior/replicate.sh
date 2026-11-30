#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
if [ "${1:-retained}" = "recompute" ]; then
    if [ -n "${2:-}" ]; then
        work="$2"
        mkdir "$work"
    else
        work=$(mktemp -d "$PWD/recompute.XXXXXXXX")
    fi
    cp ./*.py ./*.cpp previous_uniform_speed.csv "$work/"
    cd "$work"
    python3 prepare_speed.py
    python3 geometry_tables.py
    python3 prepare_spatial.py
    g++ -O3 -std=c++17 full_history.cpp -o full_history
    g++ -O3 -std=c++17 measure_origins.cpp -o measure_origins
    g++ -O3 -std=c++17 -DDIAGNOSTIC_HOST measure_origins.cpp -o validation_origins
    python3 run_posterior.py --batches 128 --power 17
    python3 summarize.py
    python3 correct_quantiles.py prepare
    python3 correct_quantiles.py simulate
    python3 validate_run.py
fi
python3 correct_quantiles.py correct
python3 export_results.py
