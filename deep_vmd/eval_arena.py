"""Evaluate trained deep_vmd / SAPO policies on the Ant arena, on fresh rollouts.

    python eval_arena.py <run_dir> [<run_dir> ...] [--angles 0 15 30 45 90] [--envs 64] [--device cuda:0]

<run_dir> is a mineral logdir (resolved_config.yaml, ckpt/final.pth). Every env runs one full episode from
the start (the first episode of each env; later ones are ignored), once with the mean action tanh(loc) and
once with sampled actions. Per setting it reports

    return       the task reward summed over the episode (no bonus), mean over envs
    length       episode length (early termination when the torso falls)
    entropy      plug-in differential entropy of the torso positions of all envs (0.5 m cells)
    coverage     number of 0.5 m cells visited by any env
    success      goal tasks: share of envs that came within goal_radius of the goal
    first_hit    goal tasks: mean step of the first hit, over the envs that hit

For goal tasks each setting is repeated with the goal (and decoy) rotated by every angle in --angles, with
the policy unchanged: the goal-shift robustness curve. Results go to <run_dir>/eval_arena.json.
"""

import argparse
import json
import math
import os
import sys
import tempfile

import torch
import yaml
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mineral.agents.diffrl import vmd  # noqa: E402
from mineral.envs.dflex_arena import FEATURE_SLICE  # noqa: E402

GRID = dict(low=-16.0, high=16.0, bins=64)  # 0.5 m cells


def build(run_dir, num_envs, device):
    from mineral import agents
    from mineral.envs.dflex import make_envs
    from mineral.scripts import utils  # noqa: F401  (registers the config resolvers)

    cfg = OmegaConf.create(yaml.safe_load(open(os.path.join(run_dir, 'resolved_config.yaml'))))
    cfg.task.env.numEnvs = num_envs
    cfg.task.env.no_grad = True
    cfg.sim_device = cfg.rl_device = device
    cfg.agent.shac.num_actors = num_envs
    cfg.ckpt = ''
    env = make_envs(cfg)
    agent = getattr(agents, cfg.agent.algo)(cfg, logdir=tempfile.mkdtemp(), accelerator=None, datasets=None, env=env)
    agent.load(os.path.join(run_dir, 'ckpt', 'final.pth'))
    agent.set_eval()
    return cfg, env, agent


@torch.no_grad()
def rollout(env, agent, sample):
    """One episode per env from the start. Returns per-env return, length, and positions (T, B, 2) with
    a mask of the recorded steps of the first episode."""
    obs = agent._convert_obs(env.reset(force_reset=True))
    B, T = env.num_envs, env.episode_length
    alive = torch.ones(B, dtype=torch.bool, device=agent.device)
    ret = torch.zeros(B, device=agent.device)
    length = torch.zeros(B, device=agent.device)
    pos = torch.zeros(T + 1, B, 2, device=agent.device)
    mask = torch.zeros(T + 1, B, dtype=torch.bool, device=agent.device)
    pos[0], mask[0] = obs['obs'][:, FEATURE_SLICE], True
    for t in range(T):
        nobs = {k: agent.obs_rms[k].normalize(v) for k, v in obs.items()} if agent.obs_rms is not None else obs
        _, _, distr = agent.actor(agent.actor_encoder(nobs))
        actions = distr.sample() if sample else distr.mean
        obs, rew, done, _ = env.step(actions)
        obs = agent._convert_obs(obs)
        done = done.bool()
        ret += rew * alive
        length += alive.float()
        # with no_grad the env does not return the observation before an autoreset, so the terminal step
        # of an episode is not recorded (its position would be the reset position)
        pos[t + 1] = obs['obs'][:, FEATURE_SLICE]
        mask[t + 1] = alive & ~done
        alive = alive & ~done
        if not alive.any():
            break
    return ret, length, pos, mask


def set_goal(env, angle_deg, base):
    a = math.radians(base + angle_deg)
    direction = torch.tensor([math.cos(a), math.sin(a)], device=env.goal.device)
    env.goal = env.goal.norm() * direction
    env.decoy = -env.decoy.norm() * direction


def evaluate(run_dir, angles, num_envs, device):
    cfg, env, agent = build(run_dir, num_envs, device)
    assert hasattr(env, 'arena_task'), f'{run_dir}: not an ant_arena run'
    goal_task = env.arena_task != 'forward'
    base = float(cfg.task.env.get('goal_angle', 0.0))
    results = []
    for shift in angles if goal_task else [0.0]:
        if goal_task:
            set_goal(env, shift, base)
        for sample in (False, True):
            ret, length, pos, mask = rollout(env, agent, sample)
            visited = pos[mask]
            entropy, coverage, outside = vmd.histogram_entropy(visited, **GRID)
            row = dict(shift=shift, sample=sample, ret=ret.mean().item(), length=length.mean().item(),
                       entropy=entropy, coverage=coverage, outside=outside)
            if goal_task:
                dist = (pos - env.goal).norm(dim=-1).masked_fill(~mask, float('inf'))  # (T+1, B)
                hit = dist < env.goal_radius
                success = hit.any(0)
                first = hit.float().argmax(0).float()
                row.update(success=success.float().mean().item(),
                           first_hit=first[success].mean().item() if success.any() else None)
            results.append(row)
            print(run_dir, json.dumps(row))
    out = dict(run_dir=run_dir, task=cfg.task.env.env_name, agent=cfg.agent.algo, envs=num_envs, results=results)
    json.dump(out, open(os.path.join(run_dir, 'eval_arena.json'), 'w'), indent=2)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run_dirs', nargs='+')
    p.add_argument('--angles', type=float, nargs='+', default=[0.0, 15.0, 30.0, 45.0, 90.0])
    p.add_argument('--envs', type=int, default=64)
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    for d in a.run_dirs:
        evaluate(d, a.angles, a.envs, a.device)


if __name__ == '__main__':
    main()
