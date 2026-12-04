"""Active-particle flow-field navigation as a Gymnasium environment.

A stochastic, over-damped active Brownian particle is steered through a
background fluid flow to reach a target, inspired by the "embodied" micro-swimmer
navigation of Paul, Cichos et al., *Science Advances* (2026),
doi:10.1126/sciadv.aec0783.

Public API
----------
* :class:`~active_particle_rl.env.ActiveParticleEnv` -- the Gymnasium env.
* :class:`~active_particle_rl.env.EnvConfig`         -- its configuration.
* :func:`~active_particle_rl.env.make_env`           -- convenience factory.
* :mod:`~active_particle_rl.flow_fields`             -- analytic flow fields.
* :mod:`~active_particle_rl.rendering`               -- paper-style rendering.

Importing this package also registers the Gymnasium id ``"ActiveParticle-v0"``.
"""

from .env import ActiveParticleEnv, EnvConfig, make_env  # noqa: F401
from .flow_fields import make_flow, FLOW_FIELDS  # noqa: F401

__all__ = [
    "ActiveParticleEnv",
    "EnvConfig",
    "make_env",
    "make_flow",
    "FLOW_FIELDS",
]

__version__ = "0.1.0"
