"""Holds the joints of an arm while its gripper closes slower than in the training data.

The edit works on chunks in the checkpoint's layout (per arm 6 joints, then the gripper width, 1 = open) and keeps the
state of one session. The README tells how a hold joins the last command and the committed prefix.
"""

import logging
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from positronic import keys
from positronic.drivers.roboarm import models

logger = logging.getLogger(__name__)

ARM_SIZE = models.YAM_JOINTS + 1
GRIP_INDEX = models.YAM_JOINTS
# A close is done when the measured width is this near its command. ABC-130k closes come this near in 0.07 s (median).
REACHED_WIDTH = 0.1
# A grip on an object stops short of its command. The rig gripper at rest moves less than 0.01 in 0.5 s (p99), and a
# capped close moves about 0.5 in 0.5 s, so a smaller move over this time is a stop.
STILL_AFTER_SEC = 0.4
STILL_WIDTH = 0.05
# The rig closes with the 20 N cap end in 2.2 s (p99), so a hold this long only cuts a gripper that is still creeping.
MAX_HOLD_SEC = 3.0


class HoldEnd(StrEnum):
    REACHED = 'reached'
    STILL = 'still'
    TIMED_OUT = 'timed_out'


@dataclass
class _ArmWait:
    """The hold of one arm: when it started and the measured widths at its calls."""

    started_sec: float | None = None
    widths: list[tuple[float, float]] = field(default_factory=list)
    # A hold ended short of the command. No new hold starts until the gripper reaches its command, as at an open.
    gave_up: bool = False


class GripperWait:
    """Holds the joints of each arm at the start of a close until its measured gripper reaches the command, stops,
    or `max_hold_sec` passes.

    A chunk that closes a gripper past its held command keeps the joints of that arm at the first closing action for
    the rest of the chunk. A call whose measured width is still more open than the held command holds that arm's
    joints at the held command for the whole chunk. The gripper commands of the chunk stay as the model returns them.
    """

    def __init__(
        self,
        reached_width: float = REACHED_WIDTH,
        still_after_sec: float = STILL_AFTER_SEC,
        still_width: float = STILL_WIDTH,
        max_hold_sec: float = MAX_HOLD_SEC,
    ):
        self._reached_width = reached_width
        self._still_after_sec = still_after_sec
        self._still_width = still_width
        self._max_hold_sec = max_hold_sec
        self._arms = [_ArmWait() for _ in keys.BIMANUAL_ARMS]

    def edit(self, chunk: np.ndarray, held: np.ndarray, measured: np.ndarray, now_sec: float) -> np.ndarray:
        """`chunk` with the joints of each waiting arm held. `held` is the last command, `measured` the state, both
        in the layout of one action; `now_sec` is the time of the call on any steady clock."""
        chunk = np.array(chunk, copy=True)
        for arm, name in enumerate(keys.BIMANUAL_ARMS):
            columns = slice(arm * ARM_SIZE, (arm + 1) * ARM_SIZE)
            held_arm, rows = held[columns], chunk[:, columns]
            if self._holds(arm, name, held_arm[GRIP_INDEX], measured[columns][GRIP_INDEX], now_sec):
                rows[:, :GRIP_INDEX] = held_arm[:GRIP_INDEX]
                continue
            closing = np.flatnonzero(rows[:, GRIP_INDEX] < held_arm[GRIP_INDEX] - self._reached_width)
            if closing.size:
                rows[closing[0] :, :GRIP_INDEX] = rows[closing[0], :GRIP_INDEX]
        return chunk

    def _holds(self, arm: int, name: str, command: float, measured: float, now_sec: float) -> bool:
        wait = self._arms[arm]
        if measured - command <= self._reached_width:
            self._end(arm, name, HoldEnd.REACHED, now_sec)
            return False
        if wait.gave_up:
            return False
        if wait.started_sec is None:
            wait.started_sec = now_sec
            logger.info('The %s gripper is at width %.2f of the command %.2f; the arm holds', name, measured, command)
        old = [width for time, width in wait.widths if now_sec - time >= self._still_after_sec]
        wait.widths.append((now_sec, measured))
        if old and abs(measured - old[-1]) < self._still_width:
            self._end(arm, name, HoldEnd.STILL, now_sec, gave_up=True)
            return False
        if now_sec - wait.started_sec >= self._max_hold_sec:
            self._end(arm, name, HoldEnd.TIMED_OUT, now_sec, gave_up=True)
            return False
        return True

    def _end(self, arm: int, name: str, end: HoldEnd, now_sec: float, gave_up: bool = False) -> None:
        wait = self._arms[arm]
        if wait.started_sec is not None:
            logger.info('The %s arm hold ends after %.2f s: %s', name, now_sec - wait.started_sec, end.value)
        self._arms[arm] = _ArmWait(gave_up=gave_up)
