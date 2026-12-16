#!/usr/bin/env bash
set -eu
caller_dir=$PWD
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
if [ "${1:-retained}" = "recompute" ]; then
    if [ -n "${2:-}" ]; then
        case "$2" in
            /*) work=$2 ;;
            *) work="$caller_dir/$2" ;;
        esac
        mkdir -p -- "$(dirname "$work")"
        mkdir -- "$work"
    else
        work=$(mktemp -d "$PWD/recompute.XXXXXXXX")
    fi
    # Compile in place so the drivers can include the shared model headers.
    source_dir="$PWD"
    cp ./*.py previous_uniform_speed.csv "$work/"
    cd "$work"
    python3 prepare_speed.py
    python3 geometry_tables.py
    python3 prepare_spatial.py
    "${CXX:-c++}" -O3 -ffp-contract=off -std=c++17 "$source_dir/full_history.cpp" -o full_history
    "${CXX:-c++}" -O3 -ffp-contract=off -std=c++17 "$source_dir/measure_origins.cpp" -o measure_origins
    "${CXX:-c++}" -O3 -ffp-contract=off -std=c++17 -DDIAGNOSTIC_HOST "$source_dir/measure_origins.cpp" -o validation_origins
    python3 run_posterior.py --batches 128 --power 17
    python3 summarize.py
    python3 correct_quantiles.py prepare
    python3 correct_quantiles.py simulate
    python3 validate_run.py
fi
python3 correct_quantiles.py correct
python3 export_results.py
