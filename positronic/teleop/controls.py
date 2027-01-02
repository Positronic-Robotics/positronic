"""The controls of the operator: what an input asks of the teleop service, whatever device gives it.

The headset gives them with the buttons of its controllers (`HeadsetControls`), and a foot pedal with its pedals.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum


class Control(StrEnum):
    # Control of the arms on or off. With leader arms, a deadman: the arms follow only while it is down.
    CLUTCH = 'clutch'
    # A press is Ready or Yes, a short tap hands back on release, and a hold is Complete.
    CONFIRM = 'confirm'
    # A press is Cancel or No, and a hold is Give up.
    CANCEL = 'cancel'
    # A dedicated button releases control instead of a short tap on Confirm.
    RELEASE = 'release'


def hand_back_tap_sec(hold_sec: float) -> float:
    """The longest tap for a handback. A shortfall on a hold must not start the model."""
    return min(0.3, hold_sec / 2)


@dataclass(frozen=True)
class ControlSample:
    """One sample of the controls of a device: the controls that are down, and the press count of each control. With
    ``restarted``, the device counts from 0 again, so the counts of this sample are the counts to count from.
    Include only the controls the device provides. A dedicated Release control replaces handback by Confirm.
    A handback tap needs a nonzero confirm count on both edges. A device that cancels a tap, for example on
    focus loss or stale input, sends zero. A scripted pulse keeps the Ready count to avoid answering Yes."""

    down: frozenset[Control]
    presses: Mapping[Control, int]
    restarted: bool = False
    # The displayed prompt at each press, retained on release. A missing device display (pedal) uses the
    # station window. An absent or null entry means the press saw no prompt. Touch uses the displayed image.
    press_views: Mapping[Control, int | None] | None = None
    # While down, the shortest confirmed hold at the device. On release, the longest possible press.
    # A gap between samples must neither complete a short press nor turn a hold into a handback.
    held_ms: Mapping[Control, int] = field(default_factory=dict)
