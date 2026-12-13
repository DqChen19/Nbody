#!/bin/bash
# Nested sampling of TRAPPIST-1 transit times (Trappist_1_sampling.py) on Hyak.
#
#SBATCH --job-name=trappist1_ns
#SBATCH --account=astro 
#SBATCH --partition=cpu-g2        
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32            
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@600         
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=chendq@uw.edu

set -uo pipefail

MAX_RESUBMIT=${MAX_RESUBMIT:-5}       # automatic continuations after a timeout
RESUBMIT_COUNT=${RESUBMIT_COUNT:-0}
# Run output (checkpoints every 30 min, JAX cache) goes to scrubbed scratch: fast, no quota worries,
# but files untouched for ~3 weeks are purged -> the final results are copied back to RESULTS_DIR.
SCRATCH_DIR=${SCRATCH_DIR:-/gscratch/scrubbed/${USER:-chendq}/Nbody}
OUTDIR=${OUTDIR:-ns_trappist1}
[[ "$OUTDIR" = /* ]] || OUTDIR="$SCRATCH_DIR/$OUTDIR"   # a bare name like OUTDIR=ns_t1_s70 goes to scratch
RESULTS_DIR=${RESULTS_DIR:-$SLURM_SUBMIT_DIR/results}   # permanent copy (without checkpoint/)
EXTRA_ARGS=${EXTRA_ARGS:-}            # e.g. EXTRA_ARGS="--infl 4 --num-slices 70" sbatch ...

cd "$SLURM_SUBMIT_DIR"                # directory containing Trappist_1_sampling.py, src/, Examples/

# A fresh submission must not reuse a folder from another run: lm_fit.npz and checkpoint/ there
# would be silently resumed (with that run's t0 / settings). Continuations (RESUBMIT_COUNT>0) resume on purpose.
if [ "$RESUBMIT_COUNT" -eq 0 ] && { [ -f "$OUTDIR/results.pkl" ] || [ -d "$OUTDIR/checkpoint" ]; }; then
    echo "$OUTDIR already holds a run (results.pkl or checkpoint/). Use a new OUTDIR, or set RESUBMIT_COUNT=1 to resume it."
    exit 1
fi
mkdir -p "$OUTDIR"

# ---- software environment: Apptainer image built from nbody.def ----------------
# The repo is bind-mounted, so code edits need no rebuild. Host env vars (below) pass into
# the container. To use a conda env instead: RUN="" sbatch run_trappist1_ns.slurm
SIF=${SIF:-$SCRATCH_DIR/nbody.sif}
RUN=${RUN-apptainer exec --bind $SLURM_SUBMIT_DIR --bind $SCRATCH_DIR --pwd $SLURM_SUBMIT_DIR $SIF}
if [[ "$RUN" == apptainer* && ! -f "$SIF" ]]; then echo "container $SIF not found"; exit 1; fi

# ---- threading: one integration per thread, no BLAS/OpenMP oversubscription ---
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export JAX_PLATFORMS=cpu
export PYTHONUNBUFFERED=1             # logs appear immediately
export MPLBACKEND=Agg
export JAX_COMPILATION_CACHE_DIR="$SCRATCH_DIR/.jax_cache"
mkdir -p "$JAX_COMPILATION_CACHE_DIR"

echo "job $SLURM_JOB_ID on $(hostname), ${SLURM_CPUS_PER_TASK} cpus, start $(date)"
$RUN python -c "import jax, jaxns; print('jax', jax.__version__, '|', jax.devices())" || exit 1

# ---- on the wall-time warning: stop python and queue a continuation -----------
resubmit() {
    echo "$(date): wall time almost reached"
    if [ -n "${PID:-}" ]; then kill -INT "$PID" 2>/dev/null; sleep 120; kill -TERM "$PID" 2>/dev/null; fi
    if [ ! -f "$OUTDIR/results.pkl" ] && [ "$RESUBMIT_COUNT" -lt "$MAX_RESUBMIT" ]; then
        sbatch --export=ALL,RESUBMIT_COUNT=$((RESUBMIT_COUNT + 1)),OUTDIR="$OUTDIR",EXTRA_ARGS="$EXTRA_ARGS",SIF="$SIF" \
               "$SLURM_SUBMIT_DIR/run_trappist1_ns.slurm"
        echo "resubmitted (continuation $((RESUBMIT_COUNT + 1)))"
    fi
    exit 0
}
trap resubmit USR1

# Run in the background and `wait`, so the shell can react to USR1 immediately.
$RUN python -u Trappist_1_sampling.py --outdir "$OUTDIR" --workers "$SLURM_CPUS_PER_TASK" $EXTRA_ARGS &
PID=$!
wait "$PID"
STATUS=$?
echo "python exited with status $STATUS at $(date)"

# keep the finished run outside scrubbed scratch (results.pkl, posterior.npz, plots; checkpoint/ is not needed)
if [ -f "$OUTDIR/results.pkl" ]; then
    mkdir -p "$RESULTS_DIR"
    rsync -a --exclude checkpoint "$OUTDIR" "$RESULTS_DIR/" && echo "results copied to $RESULTS_DIR/$(basename "$OUTDIR")"
fi
exit $STATUS
