"""Render a static, paper-style figure of a flow field.

Example
-------
    uv run python scripts/plot_flow.py --flow taylor_green --ratio 2.0 \
        --out outputs/flow_taylor_green.png
"""

from __future__ import annotations

import argparse

from active_particle_rl.env import EnvConfig, ActiveParticleEnv
from active_particle_rl.rendering import plot_flow_field


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--flow", default="taylor_green",
                   help="flow field name (taylor_green|double_gyre|rankine_vortex)")
    p.add_argument("--ratio", type=float, default=2.0,
                   help="peak flow speed as a multiple of the propulsion speed v0")
    p.add_argument("--out", default="outputs/flow_field.png")
    args = p.parse_args()

    # Build via the env so the flow strength/target match the training setup.
    cfg = EnvConfig(flow_name=args.flow, flow_ratio=args.ratio)
    env = ActiveParticleEnv(cfg)
    plot_flow_field(
        env.flow,
        target=env._default_target(),
        target_radius=cfg.target_radius,
        v0=cfg.v0,
        path=args.out,
    )
    print(f"Saved flow-field figure to {args.out}")
    print(f"  peak flow speed = {env.flow.max_speed():.4f}  "
          f"(= {env.flow.max_speed() / cfg.v0:.2f} x v0)")


if __name__ == "__main__":
    main()
