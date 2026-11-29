"""Fake devices for the DAgger tests of the Collect step: arms that stand still and take each command."""

from collections.abc import Mapping, Sequence

import pimm
from positronic import keys
from positronic.dataset.serializers import Serializers
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame, ee_frames_entry
from positronic.drivers.roboarm.tests.fakes import make_robot_state
from positronic.eval import Command, Embodiment, Observation
from positronic.eval import keys as eval_keys


class FakeArm(pimm.ControlSystem):
    """An arm that stands at ``translation``, with an open grip, and takes each command."""

    def __init__(self, translation: Sequence[float]):
        self._translation = list(translation)
        self.state = pimm.ControlSystemEmitter(self)
        self.grip = pimm.ControlSystemEmitter(self)
        self.commands = pimm.ControlSystemReceiver(self)
        self.target_grip = pimm.ControlSystemReceiver(self)

    def run(self, should_stop, clock):
        while not should_stop.value:
            self.state.emit(make_robot_state(self._translation, [0.0] * 6))
            self.grip.emit(0.0)
            yield pimm.Sleep(0.01)


def fake_embodiment(arms: Mapping[str | None, Sequence[float]], *, simulated: bool) -> Embodiment:
    """A ``FakeArm`` at each translation of ``arms``, by arm name, with the signals and the frames of
    ``cfg.embodiment.yam_bimanual``. An arm of ``None`` has channels with no arm name."""
    devices = {arm: FakeArm(translation) for arm, translation in arms.items()}
    pose_signals = [
        *(f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.EE_POSE_SUFFIX}' for arm in devices),
        *(f'{keys.arm_channel(keys.ROBOT_COMMAND, arm)}{keys.POSE_SUFFIX}' for arm in devices),
    ]
    return Embodiment(
        descriptor='fake_arms',
        observations={
            **{
                keys.arm_channel(keys.ROBOT_STATE, a): Observation(d.state, Serializers.robot_state)
                for a, d in devices.items()
            },
            **{keys.arm_channel(keys.GRIP, a): Observation(d.grip, None) for a, d in devices.items()},
        },
        commands={
            **{
                keys.arm_channel(keys.ROBOT_COMMAND, a): Command(d.commands, Serializers.robot_command)
                for a, d in devices.items()
            },
            **{keys.arm_channel(keys.TARGET_GRIP, a): Command(d.target_grip, None) for a, d in devices.items()},
        },
        prepare_handlers={},
        static_meta={
            eval_keys.POSE_SIGNALS: pose_signals,
            **ee_frames_entry({signal: EEFrame(site=GRIPPER_SITE) for signal in pose_signals}),
        },
        meta_source=None,
        control_systems=tuple(devices.values()),
        simulated=simulated,
    )
