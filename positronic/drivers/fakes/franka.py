from collections.abc import Iterator
from typing import Any

import pimm
from positronic.drivers.gripper.aperture import GripperMove
from positronic.drivers.roboarm import State, command
from positronic.drivers.utils import MoveStatus


class FakeFranka(pimm.ControlSystem):
    """The ports an embodiment reads off a Franka arm, with no device behind them. It emits nothing."""

    def __init__(self) -> None:
        self.commands = pimm.ControlSystemReceiver[command.CommandType](self)
        self.gripper_move = pimm.ControlSystemReceiver[GripperMove](self)
        self.sync_move = pimm.calls.ControlSystemHandler[command.CommandType, MoveStatus](self)
        self.ready = pimm.calls.ControlSystemHandler[None, None](self)
        self.state = pimm.ControlSystemEmitter[State](self)
        self.robot_meta = pimm.ControlSystemEmitter(self)
        self.arm_meta = pimm.ControlSystemEmitter[dict[str, Any]](self)

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Sleep]:
        while not should_stop.value:
            yield pimm.Sleep(0.1)
