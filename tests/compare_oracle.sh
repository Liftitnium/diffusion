#!/bin/sh
# Regression against the frozen stage 1 oracle (tag stage-1-pass): build it from
# git with the same compiler, run three one-group cases with both binaries, and
# compare k. PASS at 1e-12 relative; also says whether the bits are identical.
# The oracle gets -ffp-contract=off like the Makefile, so with the same compiler
# the bits should match (FMA contraction was the one known cause; see NOTES.md).
# Usage: compare_oracle.sh path/to/diff [compiler]
new=$1; cc=${2:-gcc}; tol=1e-12
dir=build/oracle
if [ ! -x "$dir/diff" ]; then
    mkdir -p "$dir" && git archive stage-1-pass src | tar -x -C "$dir" \
        && $cc -std=c11 -O2 -ffp-contract=off "$dir"/src/main.c "$dir"/src/grid.c "$dir"/src/solver.c \
               -o "$dir/diff" -lm \
        || { echo "FAIL oracle: could not build stage-1-pass"; exit 1; }
fi
fail=0
for args in "--n 16" "--n 64" "--nx 16 --ny 20 --nz 24 --lx 80 --ly 100 --lz 120"; do
    # shellcheck disable=SC2086
    ko=$("$dir/diff" $args --tol-k 1e-12 --tol-src 1e-10 | sed -n 's/^k_eff=//p')
    # shellcheck disable=SC2086
    kn=$("$new" $args --tol-k 1e-12 --tol-src 1e-10 | sed -n 's/.*k_eff=\([^ ]*\).*/\1/p')
    line=$(awk -v a="$ko" -v b="$kn" -v t="$tol" -v c="$args" 'BEGIN {
        d = (a > b ? a - b : b - a) / a;
        printf "%s oracle regression, %s: oracle=%s new=%s relerr=%.2e tol=%s bit-identical=%s",
               (d < t ? "PASS" : "FAIL"), c, a, b, d, t, (a == b ? "yes" : "no") }')
    case $line in FAIL*) fail=1 ;; esac
    echo "$line"
done
exit $fail
