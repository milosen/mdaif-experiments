"""DFlex Ant and Humanoid in an arena: the observation also carries the torso position and the episode phase.

The free energy of deep_vmd is a function of the distribution of the torso position in the ground
plane. The stock observations leave the position out, so a Markov policy could not depend on it.
The arena envs append three entries to the stock observation (37 for AntEnv, 76 for HumanoidEnv):

    obs[:, -3:-1]  torso position in the ground plane (x, z) relative to the start, differentiable
                   through the simulator, the feature phi(s) of the free energy
    obs[:, -1]     the phase t / episode_length, so that a stationary policy of the arena is a
                   time-dependent policy of the episode (the clock chain of the thesis)

Dynamics and termination are those of the base env. The reward depends on `arena_task`:

    forward    the stock reward (progress along x, heading, upright, height)
    goal       sparse goal: the posture terms of the stock reward (upright, height; for Humanoid also its
               action penalty) plus goal_weight * exp(-|p - g|^2 / (2 goal_radius^2)), with g at
               goal_distance in direction goal_angle (degrees, in the (x, z) plane). Far from g the bump and
               its gradient vanish (exp(-32) at 4 m for a 0.5 m radius), so the goal must be found by exploration.
    deceptive  goal, plus a smaller, wider decoy bump at decoy_distance in the opposite direction, close
               enough to the start that its gradient is felt there: a local optimum.

The goal is fixed and not observed (the heading entry still measures the heading against the stock +x
target), so a goal moved at evaluation time (goal_angle) tests the robustness of a fixed policy to a
shifted reward. deep_vmd adds its state-entropy bonus to this reward in shac.py.

Posture per step: Ant 0.1 * up + (height - 0.27), about 0.4-0.8; Humanoid 0.1 * up + 10 * clip(height - 0.84)
(quadratic penalty below) + action penalty, at most 1.1. The Humanoid bump weights default to 1.5x Ant's.
"""

import math

import numpy as np
import torch

FEATURE_SLICE = slice(-3, -1)


# stock observation indices of the reward terms that the goal tasks drop (progress along x, heading to +x)
PROGRESS_HEADING = {'AntEnv': (5, 28), 'HumanoidEnv': (5, 54)}


def make_arena_ant_cls():
    return make_arena_cls('AntEnv')


def make_arena_cls(base='AntEnv'):
    import dflex.envs as DFlexEnvs
    from gym import spaces

    assert base in PROGRESS_HEADING, base
    progress_idx, heading_idx = PROGRESS_HEADING[base]

    class ArenaEnv(getattr(DFlexEnvs, base)):
        def __init__(
            self,
            *args,
            arena_task='forward',
            goal_distance=4.0,
            goal_angle=0.0,
            goal_radius=0.5,
            goal_weight=2.0,
            decoy_distance=1.5,
            decoy_radius=1.0,
            decoy_weight=0.5,
            **kwargs,
        ):
            assert arena_task in ('forward', 'goal', 'deceptive'), arena_task
            self.arena_task = arena_task
            self.goal_radius, self.goal_weight = float(goal_radius), float(goal_weight)
            self.decoy_radius, self.decoy_weight = float(decoy_radius), float(decoy_weight)
            super().__init__(*args, **kwargs)
            angle = math.radians(goal_angle)
            direction = torch.tensor([math.cos(angle), math.sin(angle)], device=self.device)
            self.goal = goal_distance * direction  # (x, z) relative to the start
            self.decoy = -decoy_distance * direction
            self.num_observations = self.num_observations + 3
            self.obs_space = spaces.Box(np.ones(self.num_observations) * -np.inf, np.ones(self.num_observations) * np.inf)
            self.obs_buf = torch.zeros((self.num_envs, self.num_observations), device=self.device, dtype=torch.float)

        def calculateObservations(self):
            super().calculateObservations()  # sets self.obs_buf to the stock entries
            torso_pos = self.state.joint_q.view(self.num_envs, -1)[:, 0:3]
            plane = torso_pos[:, [0, 2]] - self.start_pos[:, [0, 2]]  # y is up in dflex
            phase = (self.progress_buf.float() / self.episode_length).unsqueeze(-1)
            self.obs_buf = torch.cat([self.obs_buf, plane, phase], dim=-1)

        def calculateReward(self):
            super().calculateReward()  # stock reward and termination
            if self.arena_task == 'forward':
                return
            if base == 'AntEnv':
                posture = 0.1 * self.obs_buf[:, 27] + (self.obs_buf[:, 0] - self.termination_height)
            else:  # the stock reward without progress and heading
                posture = self.rew_buf - self.obs_buf[:, progress_idx] - self.obs_buf[:, heading_idx]
            plane = self.obs_buf[:, FEATURE_SLICE]
            rew = posture + self.goal_weight * bump(plane, self.goal, self.goal_radius)
            if self.arena_task == 'deceptive':
                rew = rew + self.decoy_weight * bump(plane, self.decoy, self.decoy_radius)
            self.rew_buf = rew

    ArenaEnv.__name__ = ArenaEnv.__qualname__ = 'Arena' + base
    return ArenaEnv


def bump(x, centre, radius):
    """exp(-|x - centre|^2 / (2 radius^2)), differentiable in x."""
    return torch.exp(-((x - centre) ** 2).sum(-1) / (2 * radius**2))

