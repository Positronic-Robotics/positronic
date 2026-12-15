"""Write the kinematic and collision model of a CRON controller to a file. It takes no control and moves nothing.

The tool connects to the controller, syncs the model of the robot and reads the DH table, the gravity, the
names of the vendor client and each ``model_get_*`` value that needs no argument. Then it reads the flange pose, the
flange Jacobian and the collision check of the model at random joint sets. It sends no command to the arm:

    uv run --locked --with <rctlstd wheel> python -m positronic.drivers.roboarm.cron.dump_model \\
        --ip <controller> --out cron_model.npz
"""

import argparse
import time
from pathlib import Path

import numpy as np

from positronic.drivers.roboarm.cron import controller
from positronic.drivers.roboarm.cron.controller import COLL, ERR, JOINTS, LIM, MIN_DIST, POSE

rctl = controller.rctl

_CONNECT_TIMEOUT_S = 5.0
_POLL_S = 0.05
_DH_KEYS = ('a', 'd', 'alpha', 'theta')
_GETTER_PREFIX = 'model_get_'


def _wait(done, what: str) -> None:
    deadline = time.monotonic() + _CONNECT_TIMEOUT_S
    while not done():
        if time.monotonic() > deadline:
            raise TimeoutError(f'no {what} after {_CONNECT_TIMEOUT_S} s')
        # blocking-sleep-ok: a one-shot tool with no control loop
        time.sleep(_POLL_S)


def _getters(names: list[str]) -> list[str]:
    """``name: value`` of each ``model_get_*`` call of the client that needs no argument, or the error of the call."""
    found = []
    for name in names:
        if not name.startswith(_GETTER_PREFIX) or name == 'model_get_dh':
            continue
        try:
            found.append(f'{name}: {getattr(rctl, name)()!r}')
        # rules-allow: swallowed-error — the error text is the record: a getter can need arguments
        except Exception as e:
            found.append(f'{name}: error {type(e).__name__}: {e}')
    return found


def _sample(q: np.ndarray) -> dict[str, object]:
    fk = rctl.compute_fk(q)
    pose = np.full(6, np.nan) if fk[ERR] else np.asarray(fk[POSE], dtype=np.float64)
    checked = rctl.model_is_collision(list(q))
    return {
        'fk_ok': not fk[ERR],
        'position': pose[:3],
        'euler': pose[3:],
        'quat_xyzw': np.full(4, np.nan) if fk[ERR] else np.asarray(rctl.rpy2quat(list(pose[3:])), dtype=np.float64),
        'jacobian': np.asarray(rctl.jacob(list(q), False), dtype=np.float64).reshape(6, JOINTS),
        'collision': bool(checked[COLL]),
        'past_limit': bool(checked[LIM]),
        'min_distance': float(checked[MIN_DIST]),
    }


def dump(ip: str, out: Path, samples: int, seed: int) -> None:
    """Write the model of the controller at ``ip`` and ``samples`` joint sets in [-pi, pi] to the ``.npz`` ``out``."""
    rctl.connect(ip)
    try:
        _wait(lambda: rctl.get_cycle_count() > 0, 'data from the controller')
        rctl.sync_robot_model()
        _wait(rctl.is_model_valid, 'valid model of the robot')
        # With a tool set, compute_fk gives the tool pose, and jacob still gives the flange
        tool = np.asarray(rctl.get_tool(), dtype=np.float64)
        if np.any(tool != 0):
            raise RuntimeError(f'the controller has the tool {tool}: set it to zero for flange samples')
        names = sorted(dir(rctl))
        q = np.random.default_rng(seed).uniform(-np.pi, np.pi, (samples, JOINTS))
        rows = [_sample(joints) for joints in q]
        np.savez(
            out,
            dh=np.array([[row[key] for key in _DH_KEYS] for row in rctl.model_get_dh()], dtype=np.float64),
            gravity=np.asarray(rctl.get_gravity(), dtype=np.float64),
            names=np.array(names),
            getters=np.array(_getters(names)),
            q=q,
            **{key: np.array([row[key] for row in rows]) for key in rows[0]},  # pyright: ignore[reportArgumentType] -- numpy's savez **kwds stub
        )
    finally:
        rctl.disconnect()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ip', required=True, help='the address of the controller')
    parser.add_argument('--out', type=Path, required=True, help='the .npz file to write')
    parser.add_argument('--samples', type=int, default=2000, help='the count of random joint sets')
    parser.add_argument('--seed', type=int, default=0, help='the seed of the random joint sets')
    args = parser.parse_args()
    dump(args.ip, args.out, args.samples, args.seed)


if __name__ == '__main__':
    main()
