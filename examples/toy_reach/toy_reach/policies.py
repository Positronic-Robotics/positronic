"""A scripted policy for the toy rig. Run it with ``--policy=@toy_reach.policies.go_to_marker``."""

import configuronic as cfn

from positronic.policy import Policy, PolicyRun, Runtime, Step
from toy_reach import keys


class GoToMarker(Policy):
    """Commands the marker position as the target, every ``period_s``."""

    WIRE_NAME = 'toy_reach.go_to_marker'

    def __init__(self, period_s: float):
        self._period_ns = int(period_s * 1e9)

    def run(self, runtime: Runtime) -> PolicyRun:
        obs = yield
        while True:
            commands = {keys.TARGET: obs[keys.MARKER]} if keys.MARKER in obs else {}
            obs = yield Step(commands, runtime.time_ns + self._period_ns)


go_to_marker = cfn.Config(GoToMarker, period_s=0.1)
