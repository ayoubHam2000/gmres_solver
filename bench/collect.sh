#!/usr/bin/env bash
#
# Sweeps the hand-written CUDA solver and Ginkgo's CB-GMRES over a range of
# problem sizes and storage ("accessor") policies, and writes one normalized CSV
# that plot.py turns into graphs.
#
#   ./collect.sh                       the default sweep -> results.csv
#   ./collect.sh --grids "100 200 400" a sweep of your own
#   ./collect.sh --no-build            reuse whatever is already built
#
# ---------------------------------------------------------------------------
# What is being varied, and what is deliberately held fixed
# ---------------------------------------------------------------------------
#
# The Krylov basis is the O(n*m) array and the point of the comparison, so the
# sweep varies its precision on both sides and pairs the two implementations up
# where they are actually comparable:
#
#     GPU BasisST=double  <->  Ginkgo --storage keep
#     GPU BasisST=float   <->  Ginkgo --storage reduce1
#     GPU BasisST=f16     <->  Ginkgo --storage reduce2   (both half)
#     GPU BasisST=f20     <->  (no equivalent)
#
# f20 is the 3-byte format in ../Gpu/f20.hpp: 7 exponent bits against f16's 5,
# so it keeps the whole double range, at the cost of an unaligned access and a
# software decode. CB-GMRES has nothing like it, so that row stands alone --
# it is there to be read against GPU basis=f16, which is the same idea with an
# aligned 2-byte load.
#
# Everything else is held fixed at double -- vectors, arithmetic, and the
# right-hand side -- so that every variant is solving the identical problem and
# a difference in the residual column is a property of the basis storage rather
# than of a differently-rounded b. The GPU matrix stays float (MST) because
# Ginkgo rounds its own matrix values through float too; see the header comment
# in ../Ginkgo/main.cpp for why the memory traffic works out the same.
#
# Timing: the GPU binary uploads A, b and x inside every timed call, while
# Ginkgo does that once during setup and times the apply alone. The setup_s
# column carries Ginkgo's share so plot.py can add the two; it is 0 for the GPU
# rows because that cost is already inside best_s. Comparing best_s alone would
# flatter Ginkgo.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
BUILD="$HERE/build"

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
GRIDS="100 150 200 300 400 550 700 900"
RESTART=30
MAX_ITERS=1000
REL_TOL=1e-8
ABS_TOL=0
CONV=0.15
SHIFT=0.05
REPEAT=3
OUT="$HERE/results.csv"
DO_BUILD=1
TIMEOUT=600
JOBS="$(nproc 2>/dev/null || echo 4)"

usage() {
    cat <<EOF
usage: ${0##*/} [options]

  --grids "A B C"    grid dimensions to sweep; N = grid^2 unknowns
                     (default "$GRIDS")
  --restart M        Krylov subspace size before restart (default $RESTART)
  --max-iters K      cap on total Arnoldi steps (default $MAX_ITERS)
  --rel-tol T        relative residual tolerance (default $REL_TOL)
  --abs-tol T        absolute residual tolerance (default $ABS_TOL)
  --conv BETA        convection strength; 0 makes A symmetric (default $CONV)
  --shift SIGMA      added to the diagonal (default $SHIFT)
  --repeat R         timed repetitions per run; the best is kept (default $REPEAT)
  --timeout S        per-run wall-clock limit in seconds (default $TIMEOUT)
  -j, --jobs N       parallel compile jobs (default $JOBS)
  -o, --out FILE     output CSV (default $OUT)
  --no-build         skip the build phase and reuse $BUILD
  -h, --help         this message
EOF
    exit "${1:-0}"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --grids)     GRIDS="$2"; shift 2 ;;
        --restart)   RESTART="$2"; shift 2 ;;
        --max-iters) MAX_ITERS="$2"; shift 2 ;;
        --rel-tol)   REL_TOL="$2"; shift 2 ;;
        --abs-tol)   ABS_TOL="$2"; shift 2 ;;
        --conv)      CONV="$2"; shift 2 ;;
        --shift)     SHIFT="$2"; shift 2 ;;
        --repeat)    REPEAT="$2"; shift 2 ;;
        --timeout)   TIMEOUT="$2"; shift 2 ;;
        -j|--jobs)   JOBS="$2"; shift 2 ;;
        -o|--out)    OUT="$2"; shift 2 ;;
        --no-build)  DO_BUILD=0; shift ;;
        -h|--help)   usage 0 ;;
        *) echo "error: unknown option '$1'" >&2; usage 2 ;;
    esac
done

# ---------------------------------------------------------------------------
# The variants.
#
#   GPU     name : MST : BasisST : VST : AT
#   Ginkgo  name : --storage value
#
# `label` is what ends up in the plot legend; keeping the basis precision in it
# is what makes the GPU/Ginkgo pairing legible at a glance.
# ---------------------------------------------------------------------------
GPU_VARIANTS=(
    "basis-f64:float:double:double:double"
    "basis-f32:float:float:double:double"
    "basis-f20:float:f20:double:double"
    "basis-f16:float:f16:double:double"
)
GKO_VARIANTS=(
    "keep"
    "reduce1"
    "reduce2"
)

# f20 and f16 are the hand-written packed formats (../Gpu/f20.hpp, f16.hpp).
# CB-GMRES has no f20 counterpart -- reduce2 is half -- so basis=f20 is a GPU
# row with no Ginkgo pair, and the f16 pair is the one to read against reduce2.

# Basis precision as a short tag, for grouping in the plots.
gpu_label()   { echo "GPU ${1/basis-/basis=}"; }
gko_label()   { case "$1" in keep) echo "Ginkgo keep (f64)" ;; reduce1) echo "Ginkgo reduce1 (f32)" ;; reduce2) echo "Ginkgo reduce2 (f16)" ;; *) echo "Ginkgo $1" ;; esac; }
gko_basis()   { case "$1" in keep) echo "f64" ;; reduce1) echo "f32" ;; reduce2) echo "f16" ;; *) echo "?" ;; esac; }

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
if [ "$DO_BUILD" -eq 1 ]; then
    for spec in "${GPU_VARIANTS[@]}"; do
        IFS=: read -r name mst basis vst at <<<"$spec"
        echo "==> building GPU variant $name (MST=$mst BasisST=$basis VST=$vst AT=$at)"
        cmake -S "$ROOT/Gpu" -B "$BUILD/gpu-$name" \
              -DCMAKE_BUILD_TYPE=Release \
              -DGMRES_MST="$mst" -DGMRES_BASIS_ST="$basis" \
              -DGMRES_VST="$vst" -DGMRES_AT="$at" > /dev/null
        cmake --build "$BUILD/gpu-$name" -j"$JOBS" > /dev/null
    done

    echo "==> building Ginkgo solver"
    cmake -S "$ROOT/Ginkgo" -B "$BUILD/ginkgo" -DCMAKE_BUILD_TYPE=Release > /dev/null
    cmake --build "$BUILD/ginkgo" -j"$JOBS" > /dev/null
fi

for spec in "${GPU_VARIANTS[@]}"; do
    name="${spec%%:*}"
    [ -x "$BUILD/gpu-$name/gmres_bench" ] || { echo "error: $BUILD/gpu-$name/gmres_bench missing -- drop --no-build" >&2; exit 1; }
done
[ -x "$BUILD/ginkgo/gmres_solver" ] || { echo "error: $BUILD/ginkgo/gmres_solver missing -- drop --no-build" >&2; exit 1; }

# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------
printf 'impl,variant,label,basis_prec,grid,unknowns,nnz,restart,conv,shift,rel_tol,abs_tol,max_iters,repeat,iters,converged,residual_rel,true_residual_rel,max_err,best_s,mean_s,setup_s,status\n' > "$OUT"

# Pulls the data line out of a --csv run. Both binaries print a header line and
# then one row; columns 1..11 are identical, Ginkgo appends storage and setup_s.
# Emits "status" as the last field so a crash or a timeout stays in the file as
# a row rather than vanishing into a shorter CSV.
emit() {
    local impl="$1" variant="$2" label="$3" basis="$4" grid="$5" out="$6" rc="$7" setup_default="$8"
    local data status
    data="$(printf '%s\n' "$out" | grep -E '^[0-9]+,' | tail -1 || true)"

    case "$rc" in
        0) status=converged ;;
        1) status=not_converged ;;
        124) status=timeout ;;
        *) status="failed_rc$rc" ;;
    esac

    if [ -z "$data" ]; then
        # No CSV line at all: out of memory, a bad kernel image, a timeout.
        printf '%s,%s,%s,%s,%s,,,%s,%s,%s,%s,%s,%s,%s,,,,,,,,,%s\n' \
            "$impl" "$variant" "$label" "$basis" "$grid" \
            "$RESTART" "$CONV" "$SHIFT" "$REL_TOL" "$ABS_TOL" "$MAX_ITERS" "$REPEAT" "$status" >> "$OUT"
        echo "    !! no result ($status)"
        return
    fi

    # 1 grid, 2 unknowns, 3 nnz, 4 restart, 5 iters, 6 converged, 7 residual_rel,
    # 8 true_residual_rel, 9 max_err, 10 best_s, 11 mean_s, [13 setup_s]
    printf '%s\n' "$data" | awk -F, -v OFS=, \
        -v impl="$impl" -v variant="$variant" -v label="$label" -v basis="$basis" \
        -v conv="$CONV" -v shift="$SHIFT" -v rel="$REL_TOL" -v abs="$ABS_TOL" \
        -v mi="$MAX_ITERS" -v rep="$REPEAT" -v sd="$setup_default" -v status="$status" \
        '{ setup = (NF >= 13 ? $13 : sd);
           print impl, variant, label, basis, $1, $2, $3, $4, conv, shift, rel, abs, mi, rep,
                 $5, $6, $7, $8, $9, $10, $11, setup, status }' >> "$OUT"

    printf '%s\n' "$data" | awk -F, -v s="$status" \
        '{ printf "    %6s iters  true_resid %10.3e  best %8.4fs  (%s)\n", $5, $8, $10, s }'
}

run() { timeout "$TIMEOUT" "$@" 2>/dev/null || return $?; }

for grid in $GRIDS; do
    echo "== grid $grid  (N = $((grid * grid)) unknowns)"

    for spec in "${GPU_VARIANTS[@]}"; do
        IFS=: read -r name mst basis vst at <<<"$spec"
        label="$(gpu_label "$name")"
        # The variant name already carries the basis precision; the BasisST
        # column next to it is the spelling nvcc needs, not a tag.
        tag="${name#basis-}"
        echo "  -> $label"
        set +e
        out="$(run "$BUILD/gpu-$name/gmres_bench" \
                   -n "$grid" -m "$RESTART" -i "$MAX_ITERS" -r "$REL_TOL" -a "$ABS_TOL" \
                   -c "$CONV" -s "$SHIFT" -k "$REPEAT" --csv)"
        rc=$?
        set -e
        # The GPU binary pays its transfers inside every timed run, so it has no
        # separate setup cost to report.
        emit gpu "$name" "$label" "$tag" "$grid" "$out" "$rc" 0
    done

    for storage in "${GKO_VARIANTS[@]}"; do
        label="$(gko_label "$storage")"
        echo "  -> $label"
        set +e
        out="$(run "$BUILD/ginkgo/gmres_solver" \
                   -n "$grid" -m "$RESTART" -i "$MAX_ITERS" -r "$REL_TOL" -a "$ABS_TOL" \
                   -c "$CONV" -s "$SHIFT" -k "$REPEAT" -p "$storage" --csv)"
        rc=$?
        set -e
        emit ginkgo "$storage" "$label" "$(gko_basis "$storage")" "$grid" "$out" "$rc" ""
    done
done

echo
echo "wrote $OUT ($(($(wc -l < "$OUT") - 1)) rows)"
echo "now: python3 $HERE/plot.py --csv $OUT"
