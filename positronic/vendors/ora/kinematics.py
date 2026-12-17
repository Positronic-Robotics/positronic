"""The client of `backend.py`: Ora's YAM kinematics, in Ora's interpreter on this machine.

Each frame is a MsgPack array of an operation and its arguments. The reply is `OK` and the result, or another status
and the error. `backend.py` spells the same names; a test keeps the two sides the same.
"""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath

import msgpack
import numpy as np
from websockets.sync.client import ClientConnection, connect

BACKEND_SCRIPT = Path(__file__).with_name('backend.py')


class Operation(StrEnum):
    """The operations of `backend.py`."""

    OPEN = 'open'
    ENCODE = 'encode'
    PLAN = 'plan'
    RESET = 'reset'


OK = 'ok'

# The joints of one arm in the 14 joints of both arms: 6 joints, then the gripper.
ARM_JOINTS = (slice(0, 6), slice(7, 13))
# How long one operation may take. The first open builds Ora's compiled inverse kinematics.
REPLY_TIMEOUT_S = 120.0


@dataclass(frozen=True)
class RigKinematics:
    """The kinematics of one Ora rig: the station model of its 20-D state, the height of the arm bases, and the
    continuity cost of its inverse kinematics.

    `station_mjcf` is a path in Ora's `serving/sglang/omni_yam` package. The cost is per 30 Hz step.
    """

    station_mjcf: PurePosixPath
    mount_height_m: float
    continuity: float


@dataclass(frozen=True)
class Plan:
    """The joint targets of one chunk, one row of 14 per action, and whether each arm stands still in it."""

    rows: np.ndarray
    stationary: tuple[bool, bool]


class Kinematics:
    """One connection to `backend.py`: Ora's kinematics of one rig, and the motion history of its inverse kinematics.

    The joints are those of both arms, left first: per arm 6 joints, then the gripper (1 = closed).
    """

    def __init__(self, port: int, rig: RigKinematics):
        self._socket: ClientConnection = connect(f'ws://127.0.0.1:{port}', max_size=None, compression=None)
        try:
            self._call(Operation.OPEN, str(rig.station_mjcf), rig.mount_height_m, rig.continuity)
        except BaseException:
            self._socket.close()
            raise

    def _call(self, operation: Operation, *arguments):
        self._socket.send(msgpack.packb([operation.value, *arguments]))
        status, result = msgpack.unpackb(self._socket.recv(timeout=REPLY_TIMEOUT_S))
        if status != OK:
            raise RuntimeError(f'Ora kinematics failed to {operation.value}: {result}')
        return result

    def encode(self, joints: np.ndarray) -> np.ndarray:
        """Ora's 20-D state of the joints, in float32 as Ora sends it."""
        return np.asarray(self._call(Operation.ENCODE, np.asarray(joints, dtype=np.float64).tolist()), dtype=np.float32)

    def plan(self, actions: np.ndarray, anchor: np.ndarray, seed: np.ndarray, previous: np.ndarray | None) -> Plan:
        """The joint targets of `actions`, relative to the state `anchor`, from the joints `seed`.

        `previous` is the joint target before `seed`, or `None` when the plan starts from rest.
        """
        rows, stationary = self._call(
            Operation.PLAN,
            np.asarray(actions, dtype=np.float64).tolist(),
            np.asarray(anchor, dtype=np.float64).tolist(),
            np.asarray(seed, dtype=np.float64).tolist(),
            None if previous is None else np.asarray(previous, dtype=np.float64).tolist(),
        )
        left, right = stationary
        return Plan(np.asarray(rows, dtype=np.float64), (bool(left), bool(right)))

    def reset(self) -> None:
        """Clear the motion history of the inverse kinematics."""
        self._call(Operation.RESET)

    def close(self) -> None:
        self._socket.close()
