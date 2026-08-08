#!/bin/bash
# Runs the hand-written GPU solver and Ginkgo's CB-GMRES on the same problems
# and prints them side by side. Run from anywhere; paths are resolved from this
# script's location.
#
#   ./compare.sh              the default set of configurations
#   ./compare.sh -n 1000 -m 100 -i 400 -r 1e-9     one configuration of your own
#
# Both binaries must already be built:
#   cmake --build ../Gpu/build -j && cmake --build build -j

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU="$ROOT/Gpu/build/gmres_bench"
GKO="$ROOT/Ginkgo/build/gmres_solver"

for exe in "$GPU" "$GKO"; do
    if [ ! -x "$exe" ]; then
        echo "error: $exe is missing -- build it first" >&2
        exit 1
    fi
done

if [ $# -gt 0 ]; then
    CONFIGS=("$*")
else
    CONFIGS=(
        "-n 40 -c 0 -m 20 -i 2000 -r 1e-10"
        "-n 40 -c 0.3 -m 20 -i 2000 -r 1e-10"
        "-n 20 -c 0.2 -m 1 -i 4000 -r 1e-8"
        "-n 30 -c 0.1 -m 15 -i 2000 -r 0 -a 1e-9"
        "-n 220 -c 0.15 -m 30 -i 4000 -r 1e-12"
        "-n 1000 -c 0.15 -m 15 -i 200 -r 1e-5 -a 1e-5"
        "-n 700 -c 0.15 -m 60 -i 400 -r 1e-9"
        "-n 1000 -c 0.15 -m 100 -i 400 -r 1e-9"
    )
fi

# CSV columns 5, 8 and 10 are iters, the independently recomputed relative
# residual, and the best time. Both programs emit the same layout.
field() { tail -1 | awk -F, '{printf "%s %s %s", $5, $8, $10}'; }
cell()  { awk '{printf "%4s it %10.3e %8.4fs", $1, $2, $3}'; }

hdr="%-42s | %-30s | %-30s | %-30s\n"
printf "$hdr" "" "hand-written GPU" "Ginkgo CB-GMRES keep" "Ginkgo CB-GMRES reduce1"
printf "$hdr" "config" "iters  true_resid    best" "iters  true_resid    best" "iters  true_resid    best"
printf '%.0s-' {1..140}; echo

for cfg in "${CONFIGS[@]}"; do
    g=$("$GPU" $cfg -k 3 --csv             | field | cell)
    k=$("$GKO" $cfg -k 3 -p keep    --csv  | field | cell)
    r=$("$GKO" $cfg -k 3 -p reduce1 --csv  | field | cell)
    printf "$hdr" "$cfg" "$g" "$k" "$r"
done
