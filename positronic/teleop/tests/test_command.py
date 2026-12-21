from pathlib import Path
from typing import Any

import pytest
from positronic_model_server.websocket_wire import ServedUnixSocket

from positronic import keys
from positronic.drivers.pedal import Pedal, PedalKey, PedalPosition
from positronic.teleop import command
from positronic.teleop.controls import Control

PATH = Path('/dev/input/teleop-pedal')
PEDAL = Pedal(
    PATH,
    (PedalKey('KEY_A', Control.CLUTCH, PedalPosition.LEFT), PedalKey('KEY_B', Control.CONFIRM, PedalPosition.RIGHT)),
)
# A pedal with a clutch and no Ready
CLUTCH_ONLY = Pedal(PATH, (PedalKey('KEY_A', Control.CLUTCH, PedalPosition.CENTRE),))


@pytest.mark.parametrize(
    ('inputs', 'refusal'),
    [
        ({'webxr': None}, 'one of a headset and a pedal'),
        ({'webxr': None, 'pedal': PEDAL}, 'needs leader arms'),
        ({'webxr': None, 'pedal': CLUTCH_ONLY, 'leaders': {keys.LEFT_ARM: object()}}, 'a pedal for confirm'),
    ],
    ids=['no_input', 'pedal_without_leaders', 'pedal_without_ready'],
)
def test_the_service_refuses_inputs_that_cannot_drive_it(tmp_path: Path, inputs: dict[str, Any], refusal: str):
    with pytest.raises(ValueError, match=refusal):
        command.serve(
            served_address=ServedUnixSocket(tmp_path / 'teleop.sock'),
            ready_limit=1.0,
            window_port=0,
            notice=None,
            open_window=False,
            **inputs,
        )
