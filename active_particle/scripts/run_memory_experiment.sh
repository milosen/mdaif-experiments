#!/usr/bin/env bash
# Memoryless (PPO/MLP) vs recurrent (RecurrentPPO/LSTM) on the TIME-VARYING
# experimental flow -- the test of THEORY.md §4 (a memoryless policy should lose
# ground once the flow varies as fast as control). Runs both trainings and
# evaluations, then writes a side-by-side success-rate comparison.
set -e
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

COMMON="--flow experimental --flow-ratio 1.5 --time-varying --frames-per-step 2.0 \
  --timesteps 300000 --n-envs 8 --seed 0 --eval-freq 30000 --n-eval-episodes 10"

echo "### [1/4] Train memoryless PPO (MLP) on time-varying flow"
uv run python scripts/train_ppo.py --algo ppo $COMMON --logdir outputs/tv_mlp

echo "### [2/4] Train recurrent PPO (LSTM) on time-varying flow"
uv run python scripts/train_ppo.py --algo recurrent_ppo $COMMON --logdir outputs/tv_rec

echo "### [3/4] Evaluate both (40 episodes each)"
uv run python scripts/evaluate.py --model outputs/tv_mlp/best_model/best_model.zip \
  --episodes 40 --fig outputs/rollouts_tv_mlp.png --video outputs/rollout_tv_mlp.mp4
uv run python scripts/evaluate.py --model outputs/tv_rec/best_model/best_model.zip \
  --episodes 40 --fig outputs/rollouts_tv_rec.png --video outputs/rollout_tv_rec.mp4

echo "### [4/4] Build comparison figure"
uv run python scripts/plot_compare.py \
  --runs outputs/tv_mlp:memoryless\ PPO outputs/tv_rec:recurrent\ PPO \
  --out outputs/memory_comparison.png \
  --title "Time-varying flow (frames/step=2): memory vs no memory"

echo "### DONE"
