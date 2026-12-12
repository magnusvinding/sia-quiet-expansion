#!/usr/bin/env bash
# Render the videos in essay order, or select one by name.
set -euo pipefail
cd "$(dirname "$0")"

usage() {
    echo "Usage: $0 [emergence-rate|same-universe|signal-waits]" >&2
    exit 2
}

render_emergence_rate() {
    # Use the original sweep split. Both parts must succeed before joining.
    python3 emergence_rate.py sweep 0 760 s1 &
    local first=$!
    python3 emergence_rate.py sweep 760 99999 s2 &
    local second=$!
    local status=0
    wait "$first" || status=$?
    wait "$second" || status=$?
    if (( status != 0 )); then return "$status"; fi
    python3 emergence_rate.py intro
    python3 emergence_rate.py end
    python3 emergence_rate.py concat s1 s2
}

if (( $# > 1 )); then usage; fi
case "${1-all}" in
    all)
        render_emergence_rate
        python3 same_universe.py render
        python3 signal_waits.py
        ;;
    emergence-rate) render_emergence_rate ;;
    same-universe)  python3 same_universe.py render ;;
    signal-waits)   python3 signal_waits.py ;;
    *) usage ;;
esac
