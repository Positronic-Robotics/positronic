from pathlib import Path

import configuronic as cfn

from positronic.teleop.controls import Control


@cfn.config(path='/dev/input/teleop-pedal')
def triple(path: str):
    """A foot pedal with three pedals that send `KEY_A`, `KEY_B` and `KEY_C`. The left pedal is cancel (Give up), the
    centre pedal is the clutch, and the right pedal is confirm (Ready, Complete)."""
    from positronic.drivers.pedal import Pedal, PedalKey

    pedals = (
        PedalKey('KEY_A', Control.CANCEL, 'the left pedal'),
        PedalKey('KEY_B', Control.CLUTCH, 'the centre pedal'),
        PedalKey('KEY_C', Control.CONFIRM, 'the right pedal'),
    )
    return Pedal(Path(path), pedals)
