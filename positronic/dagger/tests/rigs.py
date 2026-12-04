"""Fake devices for the DAgger tests of the Collect step: arms that stand still and take each command."""

import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import pimm
from positronic import keys
from positronic.dataset.serializers import Serializers
from positronic.drivers.faults import DeviceFault, FaultKind
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame, ee_frames_entry
from positronic.drivers.roboarm.tests.fakes import make_robot_state
from positronic.eval import Command, Embodiment, Observation
from positronic.eval import keys as eval_keys

# The commands that an arm with an e-stop gets before its e-stop
E_STOP_AT_COMMAND = 50


class FakeArm(pimm.ControlSystem):
    """An arm that stands at ``translation``, with an open grip, and takes each command. With ``e_stop``, the e-stop
    of the arm stops it at its ``E_STOP_AT_COMMAND``-th command: its state carries a ``FaultKind.E_STOP`` fault. It
    then writes to the file ``e_stop`` a line for each later command, with its time in seconds after the e-stop. The
    file is the record of an arm that runs in a process of its own."""

    def __init__(self, translation: Sequence[float], e_stop: Path | None = None):
        self._translation = list(translation)
        self._e_stop = e_stop
        self.state = pimm.ControlSystemEmitter(self)
        self.grip = pimm.ControlSystemEmitter(self)
        self.commands = pimm.ControlSystemReceiver(self)
        self.target_grip = pimm.ControlSystemReceiver(self)

    def run(self, should_stop, clock):
        commands = 0
        stopped_at: float | None = None
        while not should_stop.value:
            if pimm.read_updated(self.commands) is not None:
                commands += 1
                if stopped_at is not None and self._e_stop is not None:
                    with self._e_stop.open('a') as record:
                        record.write(f'{time.monotonic() - stopped_at}\n')
            if stopped_at is None and self._e_stop is not None and commands >= E_STOP_AT_COMMAND:
                stopped_at = time.monotonic()
                self._e_stop.touch()
            if stopped_at is None:
                self.state.emit(make_robot_state(self._translation, [0.0] * 6))
            else:
                self.state.emit(DeviceFault('The e-stop of the fake arm is pressed', FaultKind.E_STOP))
            self.grip.emit(0.0)
            yield pimm.Sleep(0.01)


def fake_embodiment(
    arms: Mapping[str | None, Sequence[float]], *, simulated: bool, e_stops: Mapping[str | None, Path] | None = None
) -> Embodiment:
    """A ``FakeArm`` at each translation of ``arms``, by arm name, with the signals and the frames of
    ``cfg.embodiment.yam_bimanual``. An arm of ``None`` has channels with no arm name. ``e_stops`` gives the e-stop file
    of each arm with an e-stop."""
    devices = {arm: FakeArm(translation, (e_stops or {}).get(arm)) for arm, translation in arms.items()}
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
