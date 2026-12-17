"""Ora's YAM kinematics for `server.py` on this machine: the 20-D state of the joints, and the joint targets of an
action chunk, as Ora's real station computes them.

It runs in Ora's interpreter, with Ora's checkout and its `serving/sglang` on `PYTHONPATH`, so it imports nothing
from positronic. It serves on loopback only, and asks for no token. Each connection is one session with kinematics of
its own. Each frame is a MsgPack array of an operation and its arguments, and the first one opens the kinematics of a
rig. The reply is `ok` and the result, or `err` and the error, after which the connection closes.

Usage
  PYTHONPATH=<ora>:<ora>/serving/sglang python -P backend.py --port=<port>
"""

import argparse
import logging
import os
import traceback
from enum import StrEnum

import msgpack
import numpy as np
from omni_yam.kinematics import ARM_MJCF, IK_FRAME_ORIGINS, YamKinematics, package_root
from ora.robot.controllers import VirtualLeaderEefController
from ora.robot.yamctl import EefStateEncoder, FastIK
from websockets.sync.server import ServerConnection, serve

HOST = '127.0.0.1'
OK = 'ok'
ERROR = 'err'
# The control period of Ora's stations.
CONTROL_DT = 1.0 / 30.0


def kinematics(station_mjcf: str, mount_height_m: float, continuity: float) -> YamKinematics:
    """The kinematics of one rig, as `make_kinematics` of Ora's `ora/playground/stations/yam_real.py` builds them.

    The arm bases stand at `mount_height_m`, and `continuity` is the continuity cost per 30 Hz step.
    """
    kin = YamKinematics(control_dt=CONTROL_DT)
    kin.encoder = EefStateEncoder(str(package_root() / station_mjcf))
    kin.controller = VirtualLeaderEefController(
        model=str(package_root() / ARM_MJCF),
        arm_joint_names=[f'joint{index}' for index in range(1, 7)] * 2,
        eef_site_names=['grasp_site', 'grasp_site'],
        ik_frame_origins=tuple((x, y, mount_height_m) for x, y, _ in IK_FRAME_ORIGINS),
        continuity_cost=continuity / (30.0 * CONTROL_DT),
        acceleration_cost=0.0,
    )
    if kin._fast is not None:
        kin._fast = FastIK(kin.controller)
    elif os.environ.get('OMNI_FAST_IK', '1') != '0':
        # Ora's station refuses to fall back to the slower solver in silence, and so does this one.
        raise RuntimeError("Ora's compiled inverse kinematics is unavailable; OMNI_FAST_IK=0 selects mink")
    return kin


class Operation(StrEnum):
    """The operations of a session."""

    OPEN = 'open'
    ENCODE = 'encode'
    PLAN = 'plan'
    RESET = 'reset'


def _apply(kin: YamKinematics, operation: Operation, arguments: list) -> object:
    match operation:
        case Operation.ENCODE:
            (joints,) = arguments
            return np.asarray(kin.encode(np.asarray(joints, dtype=np.float64)), dtype=np.float64).tolist()
        case Operation.PLAN:
            actions, anchor, seed, previous = (None if value is None else np.asarray(value) for value in arguments)
            rows, stationary = kin.plan(actions, anchor, seed, previous)
            return [np.asarray(rows, dtype=np.float64).tolist(), [bool(still) for still in stationary]]
        case Operation.RESET:
            kin.reset()
            return None
    raise ValueError(f'An open session takes no {operation.value!r}')


def handle(connection: ServerConnection) -> None:
    kin = None
    for frame in connection:
        name, *arguments = msgpack.unpackb(frame)
        # A failure goes back to the session that asked; then this session ends.
        try:
            operation = Operation(name)
            if operation is Operation.OPEN:
                kin = kinematics(*arguments)
                result = None
            elif kin is None:
                raise ValueError(f'The first operation of a session opens it, not {operation.value!r}')
            else:
                result = _apply(kin, operation, arguments)
        except Exception as error:
            connection.send(msgpack.packb([ERROR, ''.join(traceback.format_exception(error))]))
            return
        connection.send(msgpack.packb([OK, result]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--port', type=int, required=True)
    port = parser.parse_args().port
    logging.basicConfig(level=logging.WARNING)
    with serve(handle, HOST, port, compression=None, max_size=None) as server:
        server.serve_forever()


if __name__ == '__main__':
    main()
