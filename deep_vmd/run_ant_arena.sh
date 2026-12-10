#!/bin/bash
# deep_vmd on the DFlex Ant arena: SAPO baseline, Direct (gradient of J = return + w * state entropy) and VMD
# (mirror steps on J), all on the SAPO solver.
#   bash run_ant_arena.sh <sapo|direct|vmd> <seed> [extra hydra overrides]
# e.g. bash run_ant_arena.sh vmd 1 agent.shac.vmd.L=3.0 agent.shac.vmd.period=20
set -euo pipefail
MODE="${1:?mode: sapo | direct | vmd}"
SEED="${2:?seed}"
shift 2
case "$MODE" in
  sapo) AGENT=DFlexAntSAPO ;;
  direct) AGENT=DFlexAntArenaDirect ;;
  vmd) AGENT=DFlexAntArenaVMD ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
python -m mineral.scripts.run \
  task=DFlex agent=$AGENT task.env.env_name=ant_arena \
  logdir="workdir/AntArena-${MODE}/s${SEED}-$(date +%Y%m%d-%H%M%S)" \
  agent.shac.max_epochs=2000 agent.shac.max_agent_steps=4.1e6 \
  wandb.mode=offline \
  run=train seed=$SEED "$@"
