#!/bin/bash -l
# deep_vmd runs (deep_vmd/, mineral SAPO on DFlex) on Raven: one array task = up to 4 runs side by side on one
# A100 (a quarter node: 18 cores, 125 GB). A study is a list of variants; the runs are variants x seeds, in
# that order, and array task i takes runs 4i .. 4i+3.
#
# From the repo root on a Raven login node (~/workspace/mdpo), after cluster/sync.sh:
#   sbatch --array=0-0 cluster/deep_vmd.sbatch pilot
#   sbatch --array=0-3 cluster/deep_vmd.sbatch sapo          # 3 tasks x 5 seeds = 15 runs -> 4 array tasks
# Arguments: <study> [extra hydra overrides]. SEEDS overrides the seeds (default "1 2 3 4 5").
# Output: /ptmp/$USER/mdpo/deep_vmd/<study>/<variant>/s<seed>/ with mineral's logdir (tensorboard, ckpt/),
# stdout.log and DONE or FAILED. Finished runs are skipped on resubmission; unfinished ones are restarted.
#
#SBATCH -J deep_vmd
#SBATCH -D ./
#SBATCH -o cluster/slurm_logs/%x_%A_%a.out
#SBATCH -e cluster/slurm_logs/%x_%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=24:00:00
#SBATCH --mail-type=none

set -euo pipefail

STUDY="${1:?usage: sbatch --array=... cluster/deep_vmd.sbatch <study> [overrides]}"
shift
EXTRA="$*"
SIF="${SIF:-$HOME/containers/deep_vmd.sif}"
SEEDS="${SEEDS:-1 2 3 4 5}"
PER_GPU=4

COMMON="task=DFlex wandb.mode=disabled run=train agent.shac.max_epochs=2000 agent.shac.max_agent_steps=4.1e6"
case "$STUDY" in
  # stock SAPO on ant and on ant_arena: the extra observations must not change the task (parity check)
  pilot) SEEDS="${SEEDS_PILOT:-1}"; VARIANTS=(
    "sapo_ant agent=DFlexAntSAPO task.env.env_name=ant"
    "sapo_forward agent=DFlexAntSAPO task.env.env_name=ant_arena"
  ) ;;
  # baseline: SAPO on the three arena tasks
  sapo) VARIANTS=(
    "sapo_forward agent=DFlexAntSAPO task.env.env_name=ant_arena"
    "sapo_goal agent=DFlexAntSAPO task.env.env_name=ant_arena_goal"
    "sapo_deceptive agent=DFlexAntSAPO task.env.env_name=ant_arena_deceptive"
  ) ;;
  *) echo "unknown study $STUDY"; exit 1 ;;
esac

RUNS=()
for v in "${VARIANTS[@]}"; do for s in $SEEDS; do RUNS+=("$s $v"); done; done
FIRST=$(( SLURM_ARRAY_TASK_ID * PER_GPU ))
if (( FIRST >= ${#RUNS[@]} )); then echo "array task $SLURM_ARRAY_TASK_ID: no runs (${#RUNS[@]} in $STUDY)"; exit 0; fi

ROOT="/ptmp/$USER/mdpo/deep_vmd"
KDIR="$ROOT/.kernels/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$KDIR/tmp" cluster/slurm_logs
module purge
module load apptainer
echo "job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} node=$(hostname) study=$STUDY runs $FIRST..$(( FIRST + PER_GPU - 1 )) of ${#RUNS[@]}"

APPT=(apptainer exec --nv --containall --bind "${PWD}:/workspace:ro" --bind "$KDIR:/kernels"
      --env DFLEX_KERNEL_DIR=/kernels,TMPDIR=/kernels/tmp,PYTHONPATH=/workspace/deep_vmd,OMP_NUM_THREADS=4)
# TMPDIR: nvcc writes its intermediate files there; the container's own /tmp (--containall) is too small

# compile the DFlex kernels once, before the runs share them
"${APPT[@]}" --pwd /kernels "$SIF" python -c "import dflex" > "$KDIR/compile.log" 2>&1 \
  || { echo "kernel compile failed, see $KDIR/compile.log"; exit 1; }

pids=()
for (( i = FIRST; i < FIRST + PER_GPU && i < ${#RUNS[@]}; i++ )); do
  read -r SEED NAME ARGS <<< "${RUNS[$i]}"
  OUT="$ROOT/$STUDY/$NAME/s$SEED"
  if [[ -e "$OUT/DONE" ]]; then echo "$OUT is done, skipping"; continue; fi
  rm -rf "$OUT"; mkdir -p "$OUT"
  echo "run $NAME s$SEED: $COMMON $ARGS $EXTRA"
  (
    t0=$(date +%s)
    set +e
    "${APPT[@]}" --bind "$OUT:/out" --pwd /out "$SIF" \
      python -X faulthandler -m mineral.scripts.run $COMMON $ARGS $EXTRA seed="$SEED" logdir=/out \
      > "$OUT/stdout.log" 2>&1
    rc=$?
    status=$([[ $rc -eq 0 ]] && echo DONE || echo FAILED)
    echo "rc=$rc seconds=$(( $(date +%s) - t0 ))" > "$OUT/$status"
    echo "$NAME s$SEED: $status rc=$rc"
  ) &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
