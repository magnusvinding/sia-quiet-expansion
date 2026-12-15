#!/usr/bin/env bash
# Package the binary inputs from the checked-out commit, retaining their paths.
set -euo pipefail
cd "$(dirname "$0")/.."
patterns=('*.npy' '*.npz' '*.zip')
git ls-files -z -- "${patterns[@]}" | xargs -0 sha256sum | diff -u SHA256SUMS -
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
git archive --format=zip -0 -o "$work/replication-data.zip" HEAD -- \
    "${patterns[@]}" SHA256SUMS LICENSE LICENSE-DATA-AND-DOCUMENTATION
unzip -q "$work/replication-data.zip" -d "$work/check"
cmp SHA256SUMS "$work/check/SHA256SUMS"
(cd "$work/check" && sha256sum --check --quiet SHA256SUMS)
(cd "$work" && sha256sum replication-data.zip > replication-data.zip.sha256)
mkdir -p dist
mv "$work/replication-data.zip" "$work/replication-data.zip.sha256" dist/
