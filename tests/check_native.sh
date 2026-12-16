#!/usr/bin/env bash
# Run from a Linux checkout with GCC or Clang, OpenMP and ASan/UBSan installed.
set -euo pipefail
cd "$(dirname "$0")/.."
export BASE_CXX="${CXX:-g++}"
warnings=(-Wall -Wextra -Wpedantic -Wshadow -Werror)
printf '#include "model/grid.hpp"\n#include "model/spatial.hpp"\n' |
    "$BASE_CXX" -std=c++17 "${warnings[@]}" -Wconversion -Wsign-conversion -x c++ -fsyntax-only -
"$BASE_CXX" -std=c++17 "${warnings[@]}" -Wconversion -Wsign-conversion -fsyntax-only model/*.cpp
while IFS= read -r -d '' source; do
    "$BASE_CXX" -std=c++17 "${warnings[@]}" -fopenmp -fsyntax-only "$source"
done < <(git ls-files -z '*.cpp' '*.cc')
while IFS= read -r -d '' source; do
    "${CC:-gcc}" -std=c99 -Wall -Wextra -Wpedantic -Wshadow -Werror -fsyntax-only "$source"
done < <(git ls-files -z '*.c')

# Keep the normal Python launchers and the inputs used by the Windows job.
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
# The supported baseline is C++17. Also exercise char8_t paths and keep
# boundary checks effective in release builds with standard assertions off.
"$BASE_CXX" "${warnings[@]}" -std=c++20 -DNDEBUG tests/grid_contract.cpp -o "$work/grid_contract"
(
    cd "$work"
    printf old > previous.bin
    ./grid_contract
    printf wrong-size > previous.bin
    if ./grid_contract 2> contract-error.txt; then
        echo "Grid contract accepted a damaged fixture" >&2
        exit 1
    fi
    grep -q 'Uncommitted write replaced a previous file' contract-error.txt
)
cat > "$work/cxx" <<'DRIVER'
#!/usr/bin/env bash
exec "$BASE_CXX" "$@" -O1 -g -fno-omit-frame-pointer -fno-pie -no-pie \
    -fsanitize=address,undefined -fno-sanitize-recover=all
DRIVER
chmod +x "$work/cxx"
export CXX="$work/cxx" ASAN_OPTIONS=halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
"$CXX" "${warnings[@]}" -std=c++20 -DNDEBUG tests/grid_contract.cpp -o "$work/grid_contract_sanitized"
(cd "$work"; printf old > previous.bin; ./grid_contract_sanitized)
python analysis/spatial.py --simulate --cache "$work/spatial" --shapes hanson --batches 2 --power 8 --workers 1
python original/ssa/run.py --shapes hanson --speeds uniform --batches 2 --power 9 --workers 2 \
    --output "$work/ssa.csv"
python original/mixed_prior/decision_weights.py --batches 3 --power 9 --workers 2 --out "$work/mixed"
python analysis/rebuild_full.py hanson --simulate --cache "$work/full" --batches 8 --power 11 \
    --direct-batches 2 --direct-power 2 --workers 2
python analysis/rebuild_full.py hanson --cache "$work/full" --out "$work/replay"
for table in hanson_full_outcomes.csv hanson_conditional_full.csv; do
    cmp "$work/full/hanson/$table" "$work/replay/$table"
done
