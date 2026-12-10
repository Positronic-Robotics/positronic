"""``PickCube`` with stand-in calls that move nothing, served with no flags. With no operator, a run gives up at the
check. Replace ``locate``, ``move_to``, ``grasp``, ``check`` and ``codec`` with your own code. ``grasp`` has at most
20 s: replace its ``Still`` and keep the limit.
"""

import logging
import os

import configuronic as cfn
from platform_client.policy_container import AUTH_TOKEN_ENV
from positronic_policy import geom
from positronic_policy.base import Obs, Policy, PolicyEnd, PolicyRun, Runtime, Step
from positronic_policy.codecs import SelectObservationFields
from positronic_policy.routines import WithTimeout
from positronic_policy.sequential import Sequential

from .serve import pick_cube, serve


def locate(obs: Obs) -> geom.Transform3D:
    """Find the cube: here, a fixed pose."""
    return geom.Transform3D(translation=[0.5, 0.0, 0.0])


class Still(Policy):
    """Send one step with no commands, then complete. It stands in for ``move_to``, which gets a goal, and ``grasp``."""

    def run(self, runtime: Runtime, goal: geom.Transform3D | None = None) -> PolicyRun:
        yield
        yield Step({}, runtime.time_ns)
        return PolicyEnd.COMPLETE


stand_in = pick_cube.override(
    locate=locate,
    move_to=cfn.Config(Still),
    grasp=cfn.Config(Sequential, cfn.Config(WithTimeout, seconds=20.0), cfn.Config(Still)),
)
# The platform sets the token in the container. The config reads it when the server starts.
example = serve.override(
    policy=stand_in,
    codec=cfn.Config(SelectObservationFields, mapping={}),
    auth_token=cfn.Config(os.environ.get, AUTH_TOKEN_ENV),
)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    cfn.cli(example)


if __name__ == '__main__':
    main()
