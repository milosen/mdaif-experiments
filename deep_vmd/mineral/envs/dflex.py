import os
import sys

from omegaconf import OmegaConf

DEFAULT_DFLEXENVS_KWARGS = {
    'ant': dict(env_name='AntEnv', episode_length=1000, MM_caching_frequency=16),
    # deep_vmd: AntEnv with torso position and phase observed; goal parameters via +task.env.<name>=...
    'ant_arena': dict(env_name='ArenaAntEnv', episode_length=1000, MM_caching_frequency=16),
    'ant_arena_goal': dict(env_name='ArenaAntEnv', episode_length=1000, MM_caching_frequency=16, arena_task='goal'),
    'ant_arena_deceptive': dict(env_name='ArenaAntEnv', episode_length=1000, MM_caching_frequency=16, arena_task='deceptive'),
    # deep_vmd: HumanoidEnv likewise; the bumps scaled to its posture reward (at most 1.1 per step against about 0.6 for ant)
    'humanoid_arena': dict(env_name='ArenaHumanoidEnv', episode_length=1000, MM_caching_frequency=48),
    'humanoid_arena_goal': dict(
        env_name='ArenaHumanoidEnv', episode_length=1000, MM_caching_frequency=48, arena_task='goal',
        goal_weight=3.0, decoy_weight=0.75,
    ),
    'humanoid_arena_deceptive': dict(
        env_name='ArenaHumanoidEnv', episode_length=1000, MM_caching_frequency=48, arena_task='deceptive',
        goal_weight=3.0, decoy_weight=0.75,
    ),
    'cartpoleswingup': dict(env_name='CartPoleSwingUpEnv', episode_length=240, MM_caching_frequency=4),
    'cheetah': dict(env_name='CheetahEnv', episode_length=1000, MM_caching_frequency=16),
    'hopper': dict(env_name='HopperEnv', episode_length=1000, MM_caching_frequency=16),
    'humanoid': dict(env_name='HumanoidEnv', episode_length=1000, MM_caching_frequency=48),
    'snu_humanoid': dict(env_name='SNUHumanoidEnv', episode_length=1000, MM_caching_frequency=8),
}


def make_envs(config):
    env = config.task.env
    env_kwargs = OmegaConf.to_container(env, resolve=True)
    env_name, num_envs = env_kwargs.pop('env_name'), env_kwargs.pop('numEnvs')

    env_kwargs = {
        **DEFAULT_DFLEXENVS_KWARGS[env_name],
        **env_kwargs,
    }
    env_name = env_kwargs.pop('env_name')

    # DIFFRL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../third_party/DiffRL'))
    # sys.path.append(DIFFRL_PATH)
    # import envs as DFlexEnvs

    import dflex.envs as DFlexEnvs

    if env_name in ('ArenaAntEnv', 'ArenaHumanoidEnv'):  # deep_vmd
        from .dflex_arena import make_arena_cls

        env_fn = make_arena_cls(env_name[len('Arena'):])
    else:
        env_fn = getattr(DFlexEnvs, env_name)
    env = env_fn(
        num_envs=num_envs,
        device=config.sim_device,
        seed=config.seed,
        **env_kwargs,
    )

    return env
