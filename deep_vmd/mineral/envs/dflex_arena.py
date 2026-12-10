"""DFlex Ant in an arena: the observation also carries the torso position and the episode phase.

The free energy of deep_vmd is a function of the distribution of the torso position in the ground
plane. The stock AntEnv observation leaves the position out, so a Markov policy could not depend on
it. ArenaAntEnv appends three entries to the 37 of AntEnv:

    obs[:, -3:-1]  torso position in the ground plane (x, z) relative to the start, differentiable
                   through the simulator, the feature phi(s) of the free energy
    obs[:, -1]     the phase t / episode_length, so that a stationary policy of the arena is a
                   time-dependent policy of the episode (the clock chain of the thesis)

Dynamics, termination and the stock reward are those of AntEnv; the reward is replaced in shac.py.
"""

import numpy as np
import torch

FEATURE_SLICE = slice(-3, -1)


def make_arena_ant_cls():
    import dflex.envs as DFlexEnvs
    from gym import spaces

    class ArenaAntEnv(DFlexEnvs.AntEnv):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.num_observations = self.num_observations + 3
            self.obs_space = spaces.Box(np.ones(self.num_observations) * -np.inf, np.ones(self.num_observations) * np.inf)
            self.obs_buf = torch.zeros((self.num_envs, self.num_observations), device=self.device, dtype=torch.float)

        def calculateObservations(self):
            super().calculateObservations()  # sets self.obs_buf to the 37 stock entries
            torso_pos = self.state.joint_q.view(self.num_envs, -1)[:, 0:3]
            plane = torso_pos[:, [0, 2]] - self.start_pos[:, [0, 2]]  # y is up in dflex
            phase = (self.progress_buf.float() / self.episode_length).unsqueeze(-1)
            self.obs_buf = torch.cat([self.obs_buf, plane, phase], dim=-1)

    return ArenaAntEnv
