#!/bin/bash -l
# r2dreamer runs (dreamer/) on Raven GPU nodes: one array task = one run on one A100 (a quarter node:
# 18 cores, 125 GB). The variants are listed below; the array index picks one.
#
# From the repo root on a Raven login node (~/workspace/mdpo), after cluster/sync.sh:
#   sbatch --array=0-3 cluster/dreamer.sbatch probe_pendulum_pilot 1
# Arguments: <study> <seed>. Output: /ptmp/$USER/mdpo/dreamer/<study>/<variant>/s<seed>/ with the run's
# logs (console.log, metrics.jsonl, TensorBoard events), stdout.log and DONE or FAILED.
# Finished runs are skipped on resubmission; unfinished ones are wiped and restarted.
#
#SBATCH -J dreamer
#SBATCH -D ./
#SBATCH -o cluster/slurm_logs/%x_%A_%a.out
#SBATCH -e cluster/slurm_logs/%x_%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
# 300k Masked Pendulum steps take ~1.75 h (48 env steps/s on an A100, compiled)
#SBATCH --time=04:00:00
#SBATCH --mail-type=none

set -euo pipefail

STUDY="${1:?usage: sbatch --array=... cluster/dreamer.sbatch <study> <seed>}"
SEED="${2:?usage: sbatch --array=... cluster/dreamer.sbatch <study> <seed>}"
EXTRA="${3:-}"  # further overrides, e.g. of env.steps for a short test
SIF="${SIF:-$HOME/containers/dreamer.sif}"

# Masked Pendulum. 0-3, reward-free pretraining (step 1): no intrinsic reward, kNN on the latent, kNN on
# the deterministic state, and kNN on the latent of a world model with a decoder. 4-6, sanity checks of
# reward maximization without intrinsic reward (envs/probe.py): dense pendulum reward with full and with
# masked observations, and the sparse Balance task; with evaluation episodes (eval_score). 7, reward-free
# pretraining with the kNN reward of the replay posteriors, learned by a head and maximized in imagination.
# 8-12, the sparse Balance task from scratch with a centered kNN reward of weight beta (0.1 unless named).
# 13, variant 5 with the training posteriors written back to the buffer, so that replayed windows start
# from latents of the current model rather than of the collecting one.
# 14-18, variants 5, 1, 3, 9 and 12 with the MPO actor update instead of REINFORCE.
# 19-21, variant 17 with the kNN neighbors from the target policy's occupancy in the model, with a slow model
# refit, and with both.
# 22-32 and 33-39, tuning of variant 21 and variant 17 (one setting at a time; the others stay at the values of those
# variants, beta 0.03, eps_eta 0.1, target_update 100, refit 1600/400 after 4000): study probe_pendulum_tune.
# 40-45, the same study: beta 0 and 0.003 for variants 21 and 17, and beta 0.01 and 0.003 for variant 9.
# 46-48, calibration of a harder sparse task (study probe_pendulum_hard): variant 9 at beta 0.003 with the torque
# capped at 0.6, 0.55 and 0.5 instead of 0.75.
# 49-62, the same study at torque 0.5: beta 0, 0.001, 0.01, 0.03 for variant 9 (0.003 is variant 48), and beta 0,
# 0.001, 0.003, 0.01, 0.03 for variants 17 and 21.
# 63-65, Masked Ant's Escape task (ENV=probe_ant, study probe_ant): variant 9 at beta 0, 0.003 and 0.03.
# 66-75, Masked Ant's Jump task (the same, with the extra argument env.ant_task=jump; study probe_ant_jump): variant 9
# at beta 0.001 and 0.01, and variants 17 and 21 at beta 0, 0.001, 0.003 and 0.01. Variant 21's target-occupancy
# rollouts cover the 1000-step episode, as the 200-step rollouts do on the Pendulum.
# 76-78, the same study: variant 17 at beta 0.001 with an action-entropy term in the M-step (model.mpo.act_entropy
# 0.01, 0.03, 0.1), on seed 3, where MPO never finds the jump.
# ENV picks the env config; Masked Ant needs the image with MuJoCo:
#   sbatch --export=ALL,ENV=probe_ant,SIF=$HOME/containers/dreamer_mujoco.sif --time=12:00:00 ...
COMMON="env=${ENV:-probe_pendulum} model=size1M"
REWARD="model.intrinsic.type=none env.eval_episode_num=10"
REG="env.reward=sparse env.eval_episode_num=10 model.intrinsic.type=knn model.intrinsic.task_scale=1 model.intrinsic.center=True"
MPO="model.actor_update=mpo"
KEYS="model.intrinsic.reference=target"
REFIT="model.refit.every=1600 model.refit.updates=400 model.refit.warmup=4000"
TUNE="$MPO $REG model.intrinsic.space=deter"
B003="model.intrinsic.scale=0.03"
HARD="env.max_torque=0.5"
ANTKEYS="$KEYS model.intrinsic.key_rollouts=64 model.intrinsic.key_horizon=1000"
VARIANTS=(
    "random model.intrinsic.type=none"
    "knn_feat model.intrinsic.type=knn"
    "knn_deter model.intrinsic.type=knn model.intrinsic.space=deter"
    "knn_feat_recon model.intrinsic.type=knn model.rep_loss=dreamer"
    "reward_dense_full $REWARD env.reward=dense env.masked=False"
    "reward_dense $REWARD env.reward=dense"
    "reward_sparse $REWARD env.reward=sparse"
    "knn_deter_head model.intrinsic.type=knn model.intrinsic.space=deter model.intrinsic.source=head"
    "reg_knn_deter $REG model.intrinsic.space=deter model.intrinsic.scale=0.1"
    "reg_knn_deter_b003 $REG model.intrinsic.space=deter model.intrinsic.scale=0.03"
    "reg_knn_deter_b03 $REG model.intrinsic.space=deter model.intrinsic.scale=0.3"
    "reg_knn_deter_head $REG model.intrinsic.space=deter model.intrinsic.scale=0.1 model.intrinsic.source=head"
    "reg_knn_feat_recon $REG model.rep_loss=dreamer model.intrinsic.scale=0.1"
    "reward_dense_ul $REWARD env.reward=dense buffer.update_latents=True"
    "mpo_reward_dense $MPO $REWARD env.reward=dense"
    "mpo_knn_feat $MPO model.intrinsic.type=knn"
    "mpo_knn_feat_recon $MPO model.intrinsic.type=knn model.rep_loss=dreamer"
    "mpo_reg_knn_deter_b003 $MPO $REG model.intrinsic.space=deter model.intrinsic.scale=0.03"
    "mpo_reg_knn_feat_recon $MPO $REG model.rep_loss=dreamer model.intrinsic.scale=0.1"
    "mpo_keys_b003 $MPO $REG model.intrinsic.space=deter model.intrinsic.scale=0.03 $KEYS"
    "mpo_refit_b003 $MPO $REG model.intrinsic.space=deter model.intrinsic.scale=0.03 $REFIT"
    "mpo_theory_b003 $MPO $REG model.intrinsic.space=deter model.intrinsic.scale=0.03 $KEYS $REFIT"
    "theory_b001 $TUNE $KEYS $REFIT model.intrinsic.scale=0.01"
    "theory_b01 $TUNE $KEYS $REFIT model.intrinsic.scale=0.1"
    "theory_b03 $TUNE $KEYS $REFIT model.intrinsic.scale=0.3"
    "theory_eps003 $TUNE $KEYS $REFIT $B003 model.mpo.eps_eta=0.03"
    "theory_eps03 $TUNE $KEYS $REFIT $B003 model.mpo.eps_eta=0.3"
    "theory_tu25 $TUNE $KEYS $REFIT $B003 model.mpo.target_update=25"
    "theory_tu400 $TUNE $KEYS $REFIT $B003 model.mpo.target_update=400"
    "theory_r800_200 $TUNE $KEYS $B003 model.refit.every=800 model.refit.updates=200 model.refit.warmup=4000"
    "theory_r3200_800 $TUNE $KEYS $B003 model.refit.every=3200 model.refit.updates=800 model.refit.warmup=4000"
    "theory_r1600_800 $TUNE $KEYS $B003 model.refit.every=1600 model.refit.updates=800 model.refit.warmup=4000"
    "theory_warm20k $TUNE $KEYS $B003 model.refit.every=1600 model.refit.updates=400 model.refit.warmup=20000"
    "mpo_b001 $TUNE model.intrinsic.scale=0.01"
    "mpo_b01 $TUNE model.intrinsic.scale=0.1"
    "mpo_b03 $TUNE model.intrinsic.scale=0.3"
    "mpo_eps003 $TUNE $B003 model.mpo.eps_eta=0.03"
    "mpo_eps03 $TUNE $B003 model.mpo.eps_eta=0.3"
    "mpo_tu25 $TUNE $B003 model.mpo.target_update=25"
    "mpo_tu400 $TUNE $B003 model.mpo.target_update=400"
    "theory_b0 $TUNE $KEYS $REFIT model.intrinsic.scale=0"
    "theory_b0003 $TUNE $KEYS $REFIT model.intrinsic.scale=0.003"
    "mpo_b0 $TUNE model.intrinsic.scale=0"
    "mpo_b0003 $TUNE model.intrinsic.scale=0.003"
    "reinforce_b001 $REG model.intrinsic.space=deter model.intrinsic.scale=0.01"
    "reinforce_b0003 $REG model.intrinsic.space=deter model.intrinsic.scale=0.003"
    "reinforce_b0003_t060 $REG model.intrinsic.space=deter model.intrinsic.scale=0.003 env.max_torque=0.6"
    "reinforce_b0003_t055 $REG model.intrinsic.space=deter model.intrinsic.scale=0.003 env.max_torque=0.55"
    "reinforce_b0003_t050 $REG model.intrinsic.space=deter model.intrinsic.scale=0.003 env.max_torque=0.5"
    "hard_reinforce_b0 $REG model.intrinsic.space=deter $HARD model.intrinsic.scale=0"
    "hard_reinforce_b0001 $REG model.intrinsic.space=deter $HARD model.intrinsic.scale=0.001"
    "hard_reinforce_b001 $REG model.intrinsic.space=deter $HARD model.intrinsic.scale=0.01"
    "hard_reinforce_b003 $REG model.intrinsic.space=deter $HARD model.intrinsic.scale=0.03"
    "hard_mpo_b0 $TUNE $HARD model.intrinsic.scale=0"
    "hard_mpo_b0001 $TUNE $HARD model.intrinsic.scale=0.001"
    "hard_mpo_b0003 $TUNE $HARD model.intrinsic.scale=0.003"
    "hard_mpo_b001 $TUNE $HARD model.intrinsic.scale=0.01"
    "hard_mpo_b003 $TUNE $HARD model.intrinsic.scale=0.03"
    "hard_theory_b0 $TUNE $KEYS $REFIT $HARD model.intrinsic.scale=0"
    "hard_theory_b0001 $TUNE $KEYS $REFIT $HARD model.intrinsic.scale=0.001"
    "hard_theory_b0003 $TUNE $KEYS $REFIT $HARD model.intrinsic.scale=0.003"
    "hard_theory_b001 $TUNE $KEYS $REFIT $HARD model.intrinsic.scale=0.01"
    "hard_theory_b003 $TUNE $KEYS $REFIT $HARD model.intrinsic.scale=0.03"
    "ant_reinforce_b0 $REG model.intrinsic.space=deter model.intrinsic.scale=0"
    "ant_reinforce_b0003 $REG model.intrinsic.space=deter model.intrinsic.scale=0.003"
    "ant_reinforce_b003 $REG model.intrinsic.space=deter model.intrinsic.scale=0.03"
    "ant_reinforce_b0001 $REG model.intrinsic.space=deter model.intrinsic.scale=0.001"
    "ant_reinforce_b001 $REG model.intrinsic.space=deter model.intrinsic.scale=0.01"
    "ant_mpo_b0 $TUNE model.intrinsic.scale=0"
    "ant_mpo_b0001 $TUNE model.intrinsic.scale=0.001"
    "ant_mpo_b0003 $TUNE model.intrinsic.scale=0.003"
    "ant_mpo_b001 $TUNE model.intrinsic.scale=0.01"
    "ant_theory_b0 $TUNE $ANTKEYS $REFIT model.intrinsic.scale=0"
    "ant_theory_b0001 $TUNE $ANTKEYS $REFIT model.intrinsic.scale=0.001"
    "ant_theory_b0003 $TUNE $ANTKEYS $REFIT model.intrinsic.scale=0.003"
    "ant_theory_b001 $TUNE $ANTKEYS $REFIT model.intrinsic.scale=0.01"
    "ant_mpo_b0001_ent001 $TUNE model.intrinsic.scale=0.001 model.mpo.act_entropy=0.01"
    "ant_mpo_b0001_ent003 $TUNE model.intrinsic.scale=0.001 model.mpo.act_entropy=0.03"
    "ant_mpo_b0001_ent01 $TUNE model.intrinsic.scale=0.001 model.mpo.act_entropy=0.1"
)
read -r NAME ARGS <<< "${VARIANTS[$SLURM_ARRAY_TASK_ID]}"

OUT="/ptmp/$USER/mdpo/dreamer/${STUDY}/${NAME}/s${SEED}"
if [[ -e "$OUT/DONE" ]]; then
    echo "$OUT is done, skipping"; exit 0
fi
rm -rf "$OUT"; mkdir -p "$OUT" cluster/slurm_logs

module purge
module load apptainer
echo "job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} node=$(hostname) run=${STUDY}/${NAME}/s${SEED}"
echo "args: $COMMON $ARGS seed=$SEED"

t0=$(date +%s)
set +e
# Compile caches go to the run directory: with --containall the container has no writable $HOME.
srun apptainer exec --nv --containall \
    --bind "${PWD}:/workspace:ro" \
    --bind "${OUT}:/out" \
    --pwd /out \
    --env TRITON_CACHE_DIR=/out/.cache/triton,TORCHINDUCTOR_CACHE_DIR=/out/.cache/inductor \
    "${SIF}" \
    python -X faulthandler /workspace/dreamer/train.py $COMMON $ARGS $EXTRA seed="$SEED" logdir=/out \
    > "$OUT/stdout.log" 2>&1
rc=$?
set -e
status=$([[ $rc -eq 0 ]] && echo DONE || echo FAILED)
echo "rc=$rc seconds=$(( $(date +%s) - t0 ))" | tee "$OUT/$status"
exit $rc
