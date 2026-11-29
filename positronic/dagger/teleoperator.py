"""The teleoperator at the rig, the helper of a run: a policy that runs the console of the person. Each element of the
console carries the commands and the press fields (``positronic.dagger.takeover``)::

    {'robot_command': CartesianPosition(...), 'take_over': 1_200_000_000, 'hand_back': None}

The teleop service (``positronic.teleop``) is such a console in a takeover session::

    address = UnixSocketAddress(socket, SESSION_PATH, session_query(takeover=True, arms='BIMANUAL'))
    Teleoperator(RemotePolicy('websocket_unix', address), license='internal')
"""

from typing import Any

from positronic.dagger.keys import TELEOPERATOR
from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.models import ee_frames_entry
from positronic.policy.base import Policy, PolicyRun, Runtime
from positronic.policy.keys import LICENSE, TYPE


class Teleoperator(Policy):
    """The teleoperator at the rig: it runs ``console``, and states ``license``, the license of the commands of the
    person. It states the frames that ``console`` states."""

    def __init__(self, console: Policy, license: str):
        self._console = console
        self._license = license

    def meta(self) -> dict[str, Any]:
        frames = ee_frames(self._console.meta())
        return {TYPE: TELEOPERATOR, LICENSE: self._license, **(ee_frames_entry(frames) if frames else {})}

    @property
    def real_time(self) -> bool:
        return True

    def run(self, runtime: Runtime) -> PolicyRun:
        return (yield from self._console.run(runtime))
