#!/bin/bash -l
# deep_vmd runs (deep_vmd/, mineral SAPO on DFlex) on Raven: one array task = up to 4 runs side by side on one
# A100 (a quarter node: 18 cores, 125 GB). A study is a list of variants; the runs are variants x seeds, in
# that order, and array task i takes runs 4i .. 4i+3.
#
# From the repo root on a Raven login node (~/workspace/mdpo), after cluster/sync.sh:
#   sbatch --array=0-0 cluster/deep_vmd.sbatch pilot
#   sbatch --array=0-3 cluster/deep_vmd.sbatch sapo          # 3 tasks x 5 seeds = 15 runs -> 4 array tasks
#   sbatch --array=0-0 cluster/deep_vmd.sbatch vmd_pilot     # 4 runs; then wsweep (0-2), main (0-7), ablation (0-4)
#   sbatch --array=0-0 cluster/deep_vmd.sbatch humanoid_pilot          # then humanoid (0-11); W=0.1 sbatch ... to change w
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
W="${W:-0.03}"  # state-entropy weight of Direct and VMD in the mechanism and humanoid studies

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
  # Direct and VMD (both with the dual reward floor), one seed on the goal and deceptive tasks: calibrates the KL
  # target of VMD (vmd/kl, vmd/L) and checks the floor (vmd/eta_bar, vmd/early_rate) before the sweeps
  vmd_pilot) SEEDS="${SEEDS_PILOT:-1}"; VARIANTS=(
    "direct_goal agent=DFlexAntArenaDirect task.env.env_name=ant_arena_goal"
    "vmd_goal agent=DFlexAntArenaVMD task.env.env_name=ant_arena_goal"
    "direct_deceptive agent=DFlexAntArenaDirect task.env.env_name=ant_arena_deceptive"
    "vmd_deceptive agent=DFlexAntArenaVMD task.env.env_name=ant_arena_deceptive"
  ) ;;
  # weight of the state entropy, the same values for Direct and VMD, on the goal task, 2 seeds (12 runs)
  wsweep) SEEDS="${SEEDS_SWEEP:-1 2}"; VARIANTS=()
    for w in 0.03 0.1 0.3; do for m in direct vmd; do
      A=$([[ $m == direct ]] && echo DFlexAntArenaDirect || echo DFlexAntArenaVMD)
      VARIANTS+=("${m}_goal_w${w} agent=$A task.env.env_name=ant_arena_goal agent.shac.vmd.w=$w")
    done; done ;;
  # main comparison with SAPO (study sapo): Direct and VMD on the three tasks, 5 seeds (30 runs); set w (and the
  # floor target) as extra overrides, e.g. sbatch ... main agent.shac.vmd.w=0.1
  main) VARIANTS=()
    for t in forward goal deceptive; do
      E=$([[ $t == forward ]] && echo ant_arena || echo ant_arena_$t)
      VARIANTS+=("direct_$t agent=DFlexAntArenaDirect task.env.env_name=$E")
      VARIANTS+=("vmd_$t agent=DFlexAntArenaVMD task.env.env_name=$E")
    done ;;
  # VMD ablation on the deceptive task: KL target x period, 3 seeds (18 runs). 0.01 keeps the trust region binding late
  # in training (in the pilot, 0.05 bound only during the first ~100 iterations)
  ablation) SEEDS="${SEEDS_ABL:-1 2 3}"; VARIANTS=()
    for eps in 0.01 0.05 0.2; do for k in 5 20; do
      VARIANTS+=("vmd_deceptive_kl${eps}_p${k} agent=DFlexAntArenaVMD task.env.env_name=ant_arena_deceptive agent.shac.vmd.kl_target=$eps agent.shac.vmd.period=$k")
    done; done ;;
  # what VMD's gain comes from, on the goal task at the w of main, 5 seeds (10 runs -> array 0-2), compared with
  # direct_goal and vmd_goal of main: frozen = mu_k and the induced reward frozen for `period` iterations but no mirror
  # term (L = 0, not adapted); bindL = VMD with the mirror term at a fixed L = 1 (bound in vmd_pilot), not adapted
  mechanism) VARIANTS=(
    "vmd_goal_frozen agent=DFlexAntArenaVMD task.env.env_name=ant_arena_goal agent.shac.vmd.w=$W agent.shac.vmd.L=0.0 agent.shac.vmd.kl_target=null"
    "vmd_goal_bindL agent=DFlexAntArenaVMD task.env.env_name=ant_arena_goal agent.shac.vmd.w=$W agent.shac.vmd.L=1.0 agent.shac.vmd.kl_target=null"
  ) ;;
  # VMD with the mirror term in the actor's return only (SAC/MDPO style, vmd.mirror_in=actor) instead of the reward
  # the critic learns: the critic's loss blew up with L in humanoid_pilot/vmd_goal. Goal task, 2 seeds on each body
  mirror_actor) SEEDS="${SEEDS_SWEEP:-1 2}"; VARIANTS=(
    "humanoid_vmd_goal agent=DFlexHumanoidArenaVMD task.env.env_name=humanoid_arena_goal agent.shac.vmd.w=$W agent.shac.vmd.mirror_in=actor"
    "ant_vmd_goal agent=DFlexAntArenaVMD task.env.env_name=ant_arena_goal agent.shac.vmd.w=$W agent.shac.vmd.mirror_in=actor"
  ) ;;
  # VMD with fixed L = 1 (the default since humanoid_pilot) on Humanoid, before the full humanoid study: 2 seeds on goal
  # and deceptive. The Ant counterpart is mechanism/vmd_goal_bindL.
  humanoid_fixedL) SEEDS="${SEEDS_SWEEP:-1 2}"; VARIANTS=(
    "vmd_goal agent=DFlexHumanoidArenaVMD task.env.env_name=humanoid_arena_goal agent.shac.vmd.w=$W"
    "vmd_deceptive agent=DFlexHumanoidArenaVMD task.env.env_name=humanoid_arena_deceptive agent.shac.vmd.w=$W"
  ) ;;
  # Humanoid (arena wrapper of mineral/envs/dflex_arena.py, 3x the simulation cost of ant): one seed of SAPO on
  # forward and of SAPO, Direct, VMD on goal, to check that the Ant settings carry over before the full study
  humanoid_pilot) SEEDS="${SEEDS_PILOT:-1}"; VARIANTS=(
    "sapo_forward agent=DFlexHumanoidSAPO task.env.env_name=humanoid_arena"
    "sapo_goal agent=DFlexHumanoidSAPO task.env.env_name=humanoid_arena_goal"
    "direct_goal agent=DFlexHumanoidArenaDirect task.env.env_name=humanoid_arena_goal agent.shac.vmd.w=$W"
    "vmd_goal agent=DFlexHumanoidArenaVMD task.env.env_name=humanoid_arena_goal agent.shac.vmd.w=$W"
  ) ;;
  # Humanoid study: SAPO, Direct, VMD on the three tasks, 5 seeds (45 runs -> array 0-11). The SAPO runs have no
  # vmd config, so w comes from W (default 0.03, the best value of wsweep on ant) and not from an extra override
  humanoid) VARIANTS=()
    for t in forward goal deceptive; do
      E=$([[ $t == forward ]] && echo humanoid_arena || echo humanoid_arena_$t)
      VARIANTS+=("sapo_$t agent=DFlexHumanoidSAPO task.env.env_name=$E")
      VARIANTS+=("direct_$t agent=DFlexHumanoidArenaDirect task.env.env_name=$E agent.shac.vmd.w=$W")
      VARIANTS+=("vmd_$t agent=DFlexHumanoidArenaVMD task.env.env_name=$E agent.shac.vmd.w=$W")
    done ;;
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
