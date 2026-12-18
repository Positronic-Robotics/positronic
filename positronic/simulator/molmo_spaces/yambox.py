"""Replay recorded yambox episodes in the MolmoSpaces bottles-in-bin twin (``yambox_twin``), and count the bottles.

``rig_fields`` copies the rig values of ``yam_spec`` into the fields of ``yam_rig.RigYamRobotConfig``. The layouts in
``positronic/assets/yambox_layouts`` are copies of the bottles-in-bin layouts of lab-in-sim ``e920171``
(``robolab/yambox_tasks/layouts``). An episode dir holds the parquet signals of one rig episode, as a positronic
dataset stores them.

Usage: ``python -m positronic.simulator.molmo_spaces.yambox <episode dir> <layout> --seeds 0 1 2 --drives rig``
"""

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum
from pathlib import Path
from typing import Any

from eval_vocabulary.episode import SIGNAL_FILE_SUFFIX, TIMESTAMP_COLUMN_PREFIX, VALUE_COLUMN
from eval_vocabulary.timeline import EMITTED_WORLD

from positronic import keys
from positronic.simulator.molmo_spaces import launcher
from positronic.simulator.robolab import yam_spec

LAYOUTS_DIR = Path(__file__).resolve().parents[2] / 'assets' / 'yambox_layouts'
_REPLAY = Path(__file__).with_name('yambox_replay.py')
# The stand reaches the floor of the layouts.
STAND_HEIGHT = 0.75
# A jitter as in the yamgrasp10-12 sessions of lab-in-sim: each object moves 1 mm in plan and turns by 1-2 deg of yaw.
JITTER_MOVE_M = 0.001
JITTER_YAW_DEG = (1.0, 2.0)
RAMP_S = 3.0


class JointSource(StrEnum):
    COMMAND = 'command'
    STATE = 'state'


class DriveMode(StrEnum):
    UPSTREAM = 'upstream'
    RIG = 'rig'


# The fields of ``yambox_twin.Drives`` for the RoboLab YAM: the i2rt arm gains and the assumed finger drive of
# ``yam_spec``.
RIG_DRIVES = {
    'arm_stiffness': yam_spec.ARM_STIFFNESS,
    'arm_damping': yam_spec.ARM_DAMPING,
    'arm_effort': yam_spec.ARM_EFFORT,
    'finger_stiffness': yam_spec.YAMBOX_FINGERS.stiffness,
    'finger_damping': yam_spec.YAMBOX_FINGERS.damping,
    'finger_effort': yam_spec.YAMBOX_FINGERS.effort,
}
# None keeps the drives of the upstream MolmoSpaces arm model.
DRIVES = {DriveMode.UPSTREAM: None, DriveMode.RIG: RIG_DRIVES}


def _joint2_above_base_frame() -> float:
    pos, _, _ = yam_spec.UrdfChain(ET.parse(yam_spec.I2RT_URDF).getroot(), 'link2').kinematics([0.0, 0.0])
    return float(pos[2])


def rig_fields(stand_height: float) -> dict[str, Any]:
    """The rig fields of ``RigYamRobotConfig``, with the plate bottom ``stand_height`` above the floor."""
    return {
        'mount_y': yam_spec.MOUNT_Y,
        'plate_size': yam_spec.PLATE_SIZE,
        'plate_thickness': yam_spec.PLATE_THICKNESS,
        'plate_center_x': yam_spec.PLATE_CENTER_X,
        'joint2_above_plate_top': _joint2_above_base_frame() - yam_spec.BASE_UNDER_PLATE_TOP,
        'stand_x': yam_spec.STAND_X,
        'stand_y': yam_spec.STAND_Y,
        'stand_height': stand_height,
        'finger_boxes': yam_spec.FINGER_BOXES,
    }


def replay(episode: Path, layout: Path, source: JointSource, drives: DriveMode, seed: int | None) -> dict[str, Any]:
    """The result of one replay; ``seed`` None plays the layout without a jitter."""

    def files(signal: str) -> dict[str, str]:
        return {side: keys.arm_signal(signal, side) + SIGNAL_FILE_SUFFIX for side in keys.BIMANUAL_ARMS}

    joint_signal = {JointSource.STATE: keys.JOINTS, JointSource.COMMAND: keys.TARGET_JOINTS}[source]
    run = {
        'layout': str(layout),
        'episode': str(episode),
        'rig': rig_fields(STAND_HEIGHT),
        'drives': DRIVES[drives],
        'columns': [TIMESTAMP_COLUMN_PREFIX + EMITTED_WORLD, VALUE_COLUMN],
        'commands': files(keys.TARGET_JOINTS),
        'joints': files(joint_signal),
        'grips': files(keys.TARGET_GRIP),
        'real_grips': files(keys.GRIP),
        'seed': seed,
        'jitter_move_m': JITTER_MOVE_M,
        'jitter_yaw_deg': JITTER_YAW_DEG,
        'ramp_s': RAMP_S,
        'home_joints': yam_spec.HOME_JOINTS,
        'finger_open': yam_spec.FINGER_OPEN,
    }
    result = subprocess.run(
        [str(launcher.ensure_molmo_venv()), str(_REPLAY), json.dumps(run)],
        env=launcher.molmo_subprocess_env(),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f'the replay of {episode} failed:\n{result.stderr[-4000:]}')
    # MuJoCo prints a warning about the keyframes of upstream's arm model to stdout before the JSON line.
    out = json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith('{')))
    return {**out, 'source': source, 'drives': drives}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('episode', type=Path)
    parser.add_argument('layout', type=Path)
    parser.add_argument('--source', type=JointSource, choices=list(JointSource), default=JointSource.STATE)
    parser.add_argument('--drives', type=DriveMode, choices=list(DriveMode), default=DriveMode.RIG)
    parser.add_argument('--seeds', type=int, nargs='*', default=[], help='jitter seeds; none plays the layout as fit')
    parser.add_argument('--out', type=Path, help='a JSON lines file for the results')
    args = parser.parse_args()
    seeds = args.seeds or [None]
    launcher.ensure_molmo_venv()
    with ThreadPoolExecutor(len(seeds)) as pool:
        results = list(pool.map(lambda s: replay(args.episode, args.layout, args.source, args.drives, s), seeds))
    for result in results:
        print(result['layout'], result['drives'], result['source'], 'seed', result['seed'], 'items', result['items'])
    if args.out is not None:
        with args.out.open('a') as f:
            f.writelines(json.dumps(result) + '\n' for result in results)


if __name__ == '__main__':
    main()
