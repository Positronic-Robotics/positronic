from pathlib import Path
from typing import Any

import pytest
from positronic_model_server.websocket_wire import ServedUnixSocket

from positronic import keys
from positronic.drivers.pedal import Pedal, PedalKey, PedalPosition
from positronic.drivers.webxr import SessionMode, WebXR
from positronic.teleop import command
from positronic.teleop.controls import Control
from positronic.teleop.service import HEADSET_CONTROL_NAMES, WINDOW_CONTROL_NAMES

PATH = Path('/dev/input/teleop-pedal')
PEDAL = Pedal(
    PATH,
    (PedalKey('KEY_A', Control.CLUTCH, PedalPosition.LEFT), PedalKey('KEY_B', Control.CONFIRM, PedalPosition.RIGHT)),
)
# A headset and leader arms that the choice of the controls does not open
HEADSET = WebXR(port=0)
LEADERS: dict[str | None, Any] = {keys.LEFT_ARM: object()}
# A pedal with a clutch and no Ready
CLUTCH_ONLY = Pedal(PATH, (PedalKey('KEY_A', Control.CLUTCH, PedalPosition.CENTRE),))


@pytest.mark.parametrize(
    ('inputs', 'refusal'),
    [
        ({'webxr': None}, 'needs leader arms'),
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


@pytest.mark.parametrize(
    ('pedal', 'leaders', 'input_per_session'),
    [(None, None, False), (PEDAL, LEADERS, True)],
    ids=['headset_only', 'input_per_session'],
)
def test_the_vr_view_names_the_buttons_on_both_supported_headsets(
    pedal: Pedal | None, leaders: dict[str | None, Any] | None, input_per_session: bool
):
    vr = WebXR(port=0, session_mode=SessionMode.VR)
    names = command.operator_controls(vr, pedal, leaders, input_per_session).names
    assert names[Control.CLUTCH] == 'A/Cross'
    assert names[Control.CONFIRM] == 'B/Circle'


def test_leader_arms_with_no_headset_and_no_pedal_take_the_controls_from_the_window_keys():
    assert command.operator_controls(None, None, LEADERS) == command.OperatorControls(
        WINDOW_CONTROL_NAMES, window_keys=True
    )


def test_the_headset_gives_its_buttons_and_a_pedal_its_pedals():
    assert command.operator_controls(HEADSET, None, None) == command.OperatorControls(HEADSET_CONTROL_NAMES)
    assert command.operator_controls(None, PEDAL, LEADERS).names == {
        Control.CLUTCH: PedalPosition.LEFT,
        Control.CONFIRM: PedalPosition.RIGHT,
    }


def test_a_headset_and_a_pedal_together_are_refused():
    with pytest.raises(ValueError, match='one of a headset and a pedal'):
        command.operator_controls(HEADSET, PEDAL, LEADERS)


def test_an_input_for_each_session_gives_the_headset_its_buttons_and_the_leaders_the_pedal_or_the_window_keys():
    with_pedal = command.operator_controls(HEADSET, PEDAL, LEADERS, input_per_session=True)
    assert with_pedal.names == HEADSET_CONTROL_NAMES and not with_pedal.window_keys
    assert with_pedal.leader_names == {Control.CLUTCH: PedalPosition.LEFT, Control.CONFIRM: PedalPosition.RIGHT}
    assert command.operator_controls(HEADSET, None, LEADERS, input_per_session=True) == command.OperatorControls(
        HEADSET_CONTROL_NAMES, window_keys=True, leader_names=WINDOW_CONTROL_NAMES
    )


@pytest.mark.parametrize(('webxr', 'leaders'), [(None, LEADERS), (HEADSET, None)], ids=['no_headset', 'no_leaders'])
def test_an_input_for_each_session_needs_a_headset_and_leader_arms(webxr: Any, leaders: Any):
    with pytest.raises(ValueError, match='needs a headset and leader arms'):
        command.operator_controls(webxr, None, leaders, input_per_session=True)
