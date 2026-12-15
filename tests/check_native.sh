#!/usr/bin/env bash
# Run from a Linux checkout with GCC or Clang, OpenMP and ASan/UBSan installed.
set -euo pipefail
cd "$(dirname "$0")/.."
export BASE_CXX="${CXX:-g++}"
warnings=(-std=c++17 -Wall -Wextra -Wpedantic -Wshadow -Werror)
printf '#include "model/grid.hpp"\n#include "model/spatial.hpp"\n' |
    "$BASE_CXX" "${warnings[@]}" -Wconversion -Wsign-conversion -x c++ -fsyntax-only -
"$BASE_CXX" "${warnings[@]}" -Wconversion -Wsign-conversion -fsyntax-only model/*.cpp
while IFS= read -r -d '' source; do
    "$BASE_CXX" "${warnings[@]}" -fopenmp -fsyntax-only "$source"
done < <(git ls-files -z '*.cpp' '*.cc')
while IFS= read -r -d '' source; do
    "${CC:-gcc}" -std=gnu11 -Wall -Wextra -Wpedantic -Wshadow -Werror -fsyntax-only "$source"
done < <(git ls-files -z '*.c')

# Keep the normal Python launchers and the inputs used by the Windows job.
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cat > "$work/cxx" <<'DRIVER'
#!/usr/bin/env bash
exec "$BASE_CXX" "$@" -O1 -g -fno-omit-frame-pointer -fno-pie -no-pie \
    -fsanitize=address,undefined -fno-sanitize-recover=all
DRIVER
chmod +x "$work/cxx"
export CXX="$work/cxx" ASAN_OPTIONS=halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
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
