"""
Internal PhAIL datasets with model-specific observation/action encodings.

These datasets remain on the private s3://raw/ bucket and include:
- Raw datasets from internal data collection
- Transformed variants (cubes_sim, pnp_sim with signal transforms)
- OpenPI-encoded variants (*_openpi_ft)
- GR00T-encoded variants (*_groot_ft)
- Full combined datasets for multi-task training
"""

import xml.etree.ElementTree as ET
from collections.abc import Sequence
from functools import partial
from typing import Any

import configuronic as cfn
import numpy as np
import pos3

from pimm.logging import init_logging
from positronic import keys
from positronic.cfg.eval.real.tasks import BATTERIES_TASK, SCISSORS_TASK, SPOONS_TASK, TOWELS_TASK
from positronic.dataset.dataset import ConcatDataset, FilterDataset
from positronic.dataset.local_dataset import load_all_datasets
from positronic.dataset.transforms import Elementwise, TransformedDataset, agg_fraction_true, agg_max, agg_percentile
from positronic.dataset.transforms.episode import Concat, Derive, FromValue, Get, Group, Identity, Rename
from positronic.dataset.transforms.quality import cmd_lag, cmd_velocity, idle_mask, jerk
from positronic.dataset.vector import RECORDED_TIME
from positronic.dataset_viewer.rerun_replay import DURATION_COLUMN, INDEX_COLUMN
from positronic.dataset_viewer.web_app import ColumnConfig as C
from positronic.dataset_viewer.web_app import main as server_main
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.ik import MoveToSite
from positronic.drivers.roboarm.models import (
    EE_LINK,
    FLANGE_LINK,
    GRIPPER_2F85_XYZ,
    GRIPPER_SITE,
    YAM_BASE_IN_EARLIER_BASE,
    EEFrame,
    attach_frame,
    bundled_franka_model,
    bundled_panda_model,
    bundled_yam_model,
    ee_frames_entry,
    parse_ee_frames,
)
from positronic.eval import keys as eval_keys
from positronic.eval import mount_pose, mount_vector
from positronic.geom import Transform3D

from . import concat_ds, local, transform

# Dropped from the transform output. `robot_commands.pose` is the legacy plural name older
# recordings used for the arm command; `_RENAME_ROBOT_COMMAND` re-surfaces it as the canonical
# `robot_command.pose`, so the plural itself should not reach consumers.
_REMOVE_SIGNALS = ['controller_positions.right', 'robot_commands.pose']

# Signal-name pointers the 3D viewer reads. They must name the signals as they exist after the
# transform, so the transform always supplies them — overriding any stale value a recording baked
# into static (pre-rename recordings carry `robot_commands.pose` in their `pose_signals`).
_POSE_SIGNALS = [keys.EE_POSE, keys.TARGET_EE_POSE]
_POINTER_VALUES: dict[str, Any] = {
    eval_keys.JOINT_SIGNALS: FromValue([keys.JOINTS]),
    eval_keys.POSE_SIGNALS: FromValue(_POSE_SIGNALS),
}
ROBOT_SIGNAL_POINTERS = Derive(**_POINTER_VALUES)

# The bundled model (URDF + collision meshes + joint names + gripper) for the real arm, the MuJoCo sim and the YAM.
_REAL_MODEL = Derive(meta=None, **{key: FromValue(value) for key, value in bundled_franka_model().items()})
_SIM_MODEL = Derive(meta=None, **{key: FromValue(value) for key, value in bundled_panda_model().items()})
_YAM_MODEL = Derive(meta=None, **{key: FromValue(value) for key, value in bundled_yam_model().items()})

# The keys of the site and the codec offset of an older recording, the site that a recording with no site states,
# and the YAM MJCF site that the first YAM recordings name.
_LEGACY_CONTROL_FRAME = 'control_frame'
_LEGACY_EE_FRAME = 'ee_frame'
_LEGACY_DEFAULT_SITE = 'default'
_LEGACY_YAM_GRASP_SITE = 'grasp_site'
# The wrist link of the earlier bundled YAM URDF, and ``GRIPPER_SITE`` in it: the site a recording on that model lacks.
_LEGACY_YAM_WRIST_LINK, _LEGACY_GRIPPER_YAM_XYZ = 'link_6', '0 -0.0408 0.138'


def _legacy_ee_frames(episode, site: str, pose_signals: Sequence[str] = _POSE_SIGNALS) -> dict[str, Any]:
    offset = episode[_LEGACY_EE_FRAME] if _LEGACY_EE_FRAME in episode else Transform3D.identity
    frame = EEFrame(site=site, offset=offset)
    return ee_frames_entry(dict.fromkeys(pose_signals, frame))[roboarm_keys.EE_FRAMES]


def _recorded_site(episode) -> str:
    return episode[_LEGACY_CONTROL_FRAME] if _LEGACY_CONTROL_FRAME in episode else _LEGACY_DEFAULT_SITE


def _real_legacy_ee_frames(episode) -> dict[str, Any]:
    return _legacy_ee_frames(episode, _recorded_site(episode))


def _yam_legacy_ee_frames(episode) -> dict[str, Any]:
    return _legacy_ee_frames(episode, _recorded_site(episode), episode[eval_keys.POSE_SIGNALS])


# Each relabels only a recording that states no ``ee_frames`` of its own: the Identity before it wins the key.
# The sim's comes from its bundled model, which always replaces the recorded one, so its site is that model's.
# A YAM recording keeps its own ``pose_signals``: a bimanual one names a pose signal per arm.
_REAL_EE_FRAMES = Derive(meta=None, **{roboarm_keys.EE_FRAMES: _real_legacy_ee_frames})
_SIM_EE_FRAMES = Derive(meta=None, **{roboarm_keys.EE_FRAMES: partial(_legacy_ee_frames, site=_LEGACY_DEFAULT_SITE)})
_YAM_EE_FRAMES = Derive(meta=None, **{roboarm_keys.EE_FRAMES: _yam_legacy_ee_frames})
_LEGACY_FRAME_KEYS = [_LEGACY_CONTROL_FRAME, _LEGACY_EE_FRAME]

# The sites a recording older than ``GRIPPER_SITE`` names: ``default``, and ``grasp_site`` of the first YAM
# recordings. Every model put them at the point it names ``EE_LINK`` now.
_LEGACY_SITES = frozenset({_LEGACY_DEFAULT_SITE, _LEGACY_YAM_GRASP_SITE})


def _with_legacy_sites(episode, gripper_parent: str, gripper_xyz: str) -> str:
    """The episode's URDF with the sites an older model lacks: ``GRIPPER_SITE`` at ``gripper_xyz`` in
    ``gripper_parent``, and each legacy site a frame names at ``EE_LINK``."""
    root = ET.fromstring(episode[roboarm_keys.URDF])
    links = {link.get('name') for link in root.findall('link')}
    sites = {frame.site for frame in parse_ee_frames(episode[roboarm_keys.EE_FRAMES]).values()}
    if GRIPPER_SITE not in links:
        attach_frame(root, GRIPPER_SITE, gripper_parent, gripper_xyz)
    for site in sorted((sites & _LEGACY_SITES) - links):
        attach_frame(root, site, EE_LINK)
    return ET.tostring(root, encoding='unicode')


def _at_the_gripper(gripper_parent: str, gripper_xyz: str):
    """Re-express every pose at ``GRIPPER_SITE`` of the model a recording carries, with the sites it lacks."""
    urdf = partial(_with_legacy_sites, gripper_parent=gripper_parent, gripper_xyz=gripper_xyz)
    return Group(Derive(meta=None, **{roboarm_keys.URDF: urdf}), Identity()) | MoveToSite(GRIPPER_SITE)


_AT_THE_FRANKA_GRIPPER = _at_the_gripper(FLANGE_LINK, GRIPPER_2F85_XYZ)


# Backfill the canonical `robot_command.pose` from the plural name older recordings stored on
# disk. Recordings already using the canonical name pass through the Identity, which wins on the
# key clash (Group prefers the earlier transform), so this alias is a no-op for them.
_RENAME_ROBOT_COMMAND = Derive(**{keys.TARGET_EE_POSE: Get('robot_commands.pose', None)})

# Signal pointers always come from the transform (first in each Group, so they win). Real recordings
# carry the arm's own driver-emitted model, so the bundled one only backfills it (Identity before
# `_REAL_MODEL`). The sim's model always comes from the transform — older sim recordings store raw
# MuJoCo XML under `urdf` — so the bundled panda overwrites (`_SIM_MODEL` before Identity).
REAL_ROBOT_TRANSFORM = (
    Group(
        ROBOT_SIGNAL_POINTERS,
        Identity(remove=_REMOVE_SIGNALS + _LEGACY_FRAME_KEYS),
        _REAL_MODEL,
        _RENAME_ROBOT_COMMAND,
        _REAL_EE_FRAMES,
    )
    | _AT_THE_FRANKA_GRIPPER
)
SIM_ROBOT_TRANSFORM = (
    Group(
        ROBOT_SIGNAL_POINTERS,
        _SIM_MODEL,
        Identity(remove=_REMOVE_SIGNALS + _LEGACY_FRAME_KEYS),
        _RENAME_ROBOT_COMMAND,
        _SIM_EE_FRAMES,
    )
    | _AT_THE_FRANKA_GRIPPER
)


def _yam_mounts(episode) -> dict[str, list[float]]:
    """The mount of each arm, for the model the read draws. A recording with no model was made on the earlier YAM
    model, so each of its mounts moves to the base frame of the bundled model."""
    mounts = episode[eval_keys.MOUNTS] if eval_keys.MOUNTS in episode else {}
    if roboarm_keys.URDF in episode:
        return mounts
    signals = set(mounts) | set(episode[eval_keys.JOINT_SIGNALS] if eval_keys.JOINT_SIGNALS in episode else [])
    earlier = {signal: mount_pose(mounts.get(signal, [0.0, 0.0, 0.0])) for signal in signals}
    return {signal: mount_vector(mount * YAM_BASE_IN_EARLIER_BASE) for signal, mount in earlier.items()}


# A YAM recording carries the model its driver emitted; the bundled YAM model backfills one that carries none.
YAM_ROBOT_TRANSFORM = Group(
    Derive(meta=None, **{eval_keys.MOUNTS: _yam_mounts}),
    Identity(remove=_LEGACY_FRAME_KEYS),
    _YAM_MODEL,
    _YAM_EE_FRAMES,
) | _at_the_gripper(_LEGACY_YAM_WRIST_LINK, _LEGACY_GRIPPER_YAM_XYZ)

RECOVERY_TASK = 'Recovery cases.'


ALL_TASKS = [TOWELS_TASK, SPOONS_TASK, SCISSORS_TASK, BATTERIES_TASK]


def _recovery_transforms(task: str):
    """Create transforms for recovery episodes with given task label."""
    return Group(Derive(task=FromValue(task), recovery=FromValue(True)), Identity())


@cfn.config(path='s3://raw/droid/', recovery_all=False, recovery_towels=False, duplicate_recovery=False)
def droid(path, recovery_all, recovery_towels, duplicate_recovery):
    """Internal DROID dataset with task label transforms.

    Args:
        path: S3 path to droid dataset
        recovery_all: Include general recovery episodes
        recovery_towels: Include towels-specific recovery episodes
        duplicate_recovery: If True, duplicate recovery episodes for each task (training strategy).
            If False, use single RECOVERY_TASK label (for public dataset).
    """
    root = pos3.download(path)

    datasets = [
        TransformedDataset(load_all_datasets(root / 'towels'), Group(Derive(task=FromValue(TOWELS_TASK)), Identity())),
        TransformedDataset(load_all_datasets(root / 'spoons'), Group(Derive(task=FromValue(SPOONS_TASK)), Identity())),
        TransformedDataset(
            # TODO: This is typo, it was done when the we started collecting the dataset, and now we are not fixing it.
            load_all_datasets(root / 'scisors'),
            Group(Derive(task=FromValue(SCISSORS_TASK)), Identity()),
        ),
        TransformedDataset(
            load_all_datasets(root / 'batteries'), Group(Derive(task=FromValue(BATTERIES_TASK)), Identity())
        ),
    ]
    if recovery_towels:
        datasets.append(
            TransformedDataset(load_all_datasets(root / 'recovery_towels/'), _recovery_transforms(TOWELS_TASK))
        )
    if recovery_all:
        recovery_ds = load_all_datasets(root / 'recovery/')
        if duplicate_recovery:
            for task in ALL_TASKS:
                datasets.append(TransformedDataset(recovery_ds, _recovery_transforms(task)))
        else:
            datasets.append(TransformedDataset(recovery_ds, _recovery_transforms(RECOVERY_TASK)))
    return TransformedDataset(ConcatDataset(*datasets), REAL_ROBOT_TRANSFORM)


def _flip_grip(key: str):
    """Legacy sim recordings store grip as 1 = open; flip to the canonical 1 = closed."""
    return lambda episode: Elementwise(episode[key], lambda v: 1.0 - np.asarray(v))


# Signal transformations for sim datasets
old_to_new = Group(
    Derive(**{
        keys.TARGET_EE_POSE: Concat(
            'target_robot_position_translation', 'target_robot_position_quaternion', timelines=(RECORDED_TIME,)
        ),
        keys.EE_POSE: Concat('robot_position_translation', 'robot_position_quaternion', timelines=(RECORDED_TIME,)),
        keys.TASK: FromValue('Pick up the green cube and place it on the red cube.'),
        keys.GRIP: _flip_grip(keys.GRIP),
        keys.TARGET_GRIP: _flip_grip(keys.TARGET_GRIP),
    }),
    Rename(**{
        keys.JOINTS: 'robot_joints',
        keys.JOINT_VEL: 'robot_joints_velocity',
        keys.WRIST_IMAGE: 'image.handcam_left',
        keys.EXTERIOR_IMAGE: 'image.back_view',
    }),
    Identity(select=['mjSTATE_FULLPHYSICS', 'mjSTATE_INTEGRATION', 'mjSTATE_WARMSTART']),
)

sim_stack = transform.override(
    base=local.override(path='s3://raw/sim-cubes/luzan/'), transforms=[old_to_new, SIM_ROBOT_TRANSFORM]
)

sim_pnp = transform.override(
    base=local.override(path='s3://raw/sim_pnp/'),
    transforms=[
        Group(
            Derive(
                task=FromValue('Pick up objects from the red tote and place them in the green tote.'),
                grip=_flip_grip(keys.GRIP),
                target_grip=_flip_grip(keys.TARGET_GRIP),
            ),
            Rename(**{keys.EXTERIOR_IMAGE: 'image.back_view'}),
            Identity(),
        ),
        SIM_ROBOT_TRANSFORM,
    ],
)


# Episodes excluded from training: broken recordings and VR tracking glitches (cmd_vel_max > 5 m/s).
# TODO: Episodes with moderate tracking glitches (3-5 m/s) are kept for now. Future work: trim the
# glitch segments instead of removing entire episodes.
_DROID_EXCLUDE_PATHS = {
    'towels/151025/000000000000/000000000001',  # broken camera
    'spoons/161025/000000000000/000000000002',  # tracking glitch (14.9 m/s)
    'spoons/161025/000000000000/000000000022',  # tracking glitch (5.3 m/s)
    'spoons/250126/000000000000/000000000003',  # tracking glitch (7.5 m/s)
    'scisors/000000000000/000000000013',  # tracking glitch (22.8 m/s)
    'scisors/000000000000/000000000041',  # tracking glitch (6.4 m/s)
    'scisors/000000000000/000000000069',  # broken (0.8s, zero motion)
    'scisors/000000000000/000000000087',  # tracking glitch (7.2 m/s)
    'scisors/000000000000/000000000096',  # tracking glitch (5.6 m/s)
    'scisors/000000000000/000000000103',  # tracking glitch (8.9 m/s)
    'scisors/000000000000/000000000104',  # tracking glitch (5.4 m/s)
    'batteries/250126/000000000000/000000000000',  # tracking glitch (9.1 m/s)
    'batteries/250126/000000000000/000000000006',  # tracking glitch (16.9 m/s)
    'batteries/250126/000000000000/000000000007',  # tracking glitch (12.3 m/s)
    'batteries/250126/000000000000/000000000014',  # tracking glitch (11.8 m/s)
}


def _is_excluded(ep):
    path = ep.meta.get('path', '')
    return not any(path.endswith(suffix) for suffix in _DROID_EXCLUDE_PATHS)


@cfn.config()
def droid_clean(dataset):
    """DROID dataset with broken and glitched episodes removed."""
    return FilterDataset(dataset, _is_excluded)


droid_clean = droid_clean.override(dataset=droid)


# Spoons-only subset of droid_clean. Used as the base for data-size ablation experiments
# (combined with --share/--seed in the LeRobot conversion to produce 100% / 50% / 25% variants).
@cfn.config(dataset=droid_clean)
def droid_spoons(dataset):
    return FilterDataset(dataset, lambda ep: ep.static.get(keys.TASK) == SPOONS_TASK)


droid_recovery = droid_clean.override(
    dataset=droid.override(recovery_all=True, recovery_towels=True, duplicate_recovery=False)
)
sim = concat_ds.override(datasets=[sim_stack, sim_pnp])
full_recovery = concat_ds.override(datasets=[droid_recovery, sim])
full = concat_ds.override(datasets=[droid, sim])


# =============================================================================
# Quality signal debugging server for internal DROID dataset
# =============================================================================

# Per-frame quality signals (visible as time-series in Rerun viewer)
_quality_signals = Derive(
    quality_idle=lambda ep: idle_mask(ep, timelines=(RECORDED_TIME,)),
    quality_jerk=lambda ep: jerk(ep, timelines=(RECORDED_TIME,)),
    quality_cmd_lag=lambda ep: cmd_lag(ep, timelines=(RECORDED_TIME,)),
    quality_cmd_vel=lambda ep: cmd_velocity(ep, timelines=(RECORDED_TIME,)),
)

# Scalar metrics (visible as columns in episode table).
# Chained after _quality_signals so lambdas can reference the quality signals.
_quality_scalars = Derive(
    idle_frac=lambda ep: agg_fraction_true(ep.signals['quality_idle']) * 100,
    cmd_lag_max=lambda ep: agg_max(ep.signals['quality_cmd_lag']),
    cmd_lag_p95=lambda ep: agg_percentile(ep.signals['quality_cmd_lag'], 95),
    jerk_p95=lambda ep: agg_percentile(ep.signals['quality_jerk'], 95),
    cmd_vel_max=lambda ep: agg_max(ep.signals['quality_cmd_vel']),
)


_droid_debug_table = {
    INDEX_COLUMN: C(label='#', format='%d'),
    DURATION_COLUMN: C(label='Duration', format='%.0f sec'),
    'task': C(label='Task', filter=True),
    'idle_frac': C(label='Idle %', format='%.1f%%'),
    'cmd_lag_max': C(label='Lag Max', format='%.3f m'),
    'cmd_lag_p95': C(label='Lag p95', format='%.3f m'),
    'jerk_p95': C(label='Jerk p95', format='%.1f'),
    'cmd_vel_max': C(label='Cmd Vel Max', format='%.2f m/s'),
}

# Chain: add quality signals → compute scalar metrics
_quality_transform = Group(_quality_signals, Identity()) | Group(_quality_scalars, Identity())

droid_debug = server_main.override(
    dataset=transform.override(base=droid, transforms=[_quality_transform]), ep_table_cfg=_droid_debug_table
)


if __name__ == '__main__':
    init_logging()
    with pos3.mirror():
        cfn.cli(droid_debug)
