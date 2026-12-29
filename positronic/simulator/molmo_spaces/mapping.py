"""Shared benchmark selection and wire conversions for the client and MolmoSpaces server."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

MOLMO_ARM_GROUP = 'arm'
MOLMO_GRIPPER_GROUP = 'gripper'

# The end-effector site; scene models prefix it with the robot namespace (e.g. robot_0/).
MOLMO_GRASP_SITE = 'gripper/grasp_site'

ASSETS_DIR_ENV = 'MLSPACES_ASSETS_DIR'
ASSETS_BENCHMARKS_DIR = 'benchmarks'
ASSETS_GRASPS_DIR = 'grasps'
# The lock file that the MolmoSpaces resource manager takes in the assets directory.
ASSETS_LOCK_FILE = '.lock'
# Scene sets that MolmoSpaces does not package. MolmoSpaces installs every scene under its own `scenes` directory
# from an archive, so a scene set there fails to load.
ASSETS_USER_SCENES_DIR = 'user_scenes'

# The scene dataset of an episode whose scene set is under `ASSETS_USER_SCENES_DIR`.
MOLMO_USER_SCENE_DATASET = 'user'
# MolmoSpaces maps each user scene to this one variant.
MOLMO_USER_SCENE_VARIANT = 'base'

MOLMO_BENCHMARK_MANIFEST = 'benchmark.json'  # JSON list of episode specs.


class BenchmarkPath(NamedTuple):
    """Benchmark directory components below ``MLSPACES_ASSETS_DIR/benchmarks``, in path order."""

    suite: str
    scene_dataset: str
    task_config: str
    benchmark: str

    @classmethod
    def parse(cls, relative: str) -> 'BenchmarkPath':
        parts = Path(relative).parts
        if len(parts) != len(cls._fields):
            raise ValueError(f'a benchmark path is {"/".join(cls._fields)}, not {relative!r}')
        return cls(*parts)

    @property
    def relative(self) -> Path:
        return Path(*self)

    def under(self, assets_dir: Path) -> Path:
        return assets_dir / ASSETS_BENCHMARKS_DIR / self.relative


def discover_benchmarks(assets_dir: Path) -> list[BenchmarkPath]:
    """Benchmarks with an episode manifest under the asset directory.

    The walk follows symlinked directories, and skips a link back into one of the directory's own ancestors.
    """
    root = assets_dir / ASSETS_BENCHMARKS_DIR
    found = []
    ancestors = {root: {root.resolve()}}

    def unreadable(error: OSError) -> None:
        raise error

    # `os.walk` rather than `Path.walk`, which needs Python 3.12.
    for dirpath, dirnames, filenames in os.walk(root, onerror=unreadable, followlinks=True):
        here = Path(dirpath)
        above = ancestors.pop(here)
        if MOLMO_BENCHMARK_MANIFEST in filenames:
            found.append(BenchmarkPath.parse(str(here.relative_to(root))))
        descend = []
        for name in dirnames:
            real = (here / name).resolve()
            if real not in above:
                descend.append(name)
                ancestors[here / name] = above | {real}
        dirnames[:] = descend
    return sorted(found)


def user_scene_xml_paths(assets_dir: Path, scene_set: str, split: str) -> list[Path]:
    """The ceiling scene of each house in ``user_scenes/<scene_set>-<split>``, at the list index of its house index.

    The list stops at the first house index with no ``<split>_<index>_ceiling.xml``.
    """
    scenes = assets_dir / ASSETS_USER_SCENES_DIR / f'{scene_set}-{split}'
    paths = []
    while (path := scenes / f'{split}_{len(paths)}_ceiling.xml').is_file():
        paths.append(path)
    if not paths:
        raise ValueError(f'{scenes} holds no {split}_0_ceiling.xml')
    return paths


def select_benchmarks(found: list[BenchmarkPath], spec: dict[str, Any]) -> list[BenchmarkPath]:
    """The benchmarks ``spec`` selects: each dimension is one name, a list of them, or absent (any)."""

    def admits(dimension: str, value: str) -> bool:
        pinned = spec.get(dimension)
        return pinned is None or value == pinned or (not isinstance(pinned, str) and value in pinned)

    selected = [b for b in found if all(admits(d, v) for d, v in zip(BenchmarkPath._fields, b, strict=True))]
    if not selected:
        pinned = {d: spec[d] for d in BenchmarkPath._fields if d in spec}
        available = ', '.join(str(b.relative) for b in found) or 'none'
        raise ValueError(f'no benchmark matches {pinned}; available under {ASSETS_BENCHMARKS_DIR}/: {available}')
    return selected


# In an episode record and a reset draw: the index of the episode in its benchmark.
DRAW_EPISODE_INDEX = 'episode_index'
# In a reset draw: the seed of the trial, or None for the seed of the episode.
DRAW_SEED = 'seed'
# In a reset token: the horizon in seconds that replaces the horizon of the benchmark. Absent when none replaces it.
TOKEN_HORIZON_SEC = 'horizon_sec'

SELECT_EPISODES = 'episodes'
# The horizon in seconds that replaces the horizon of each selected benchmark.
SELECT_HORIZON_SEC = 'horizon_sec'
# In a selection and a reset token: whether the server adds the right shoulder camera.
WITH_RIGHT_SHOULDER = 'with_right_shoulder'
# In a reset token: whether the server keeps the object image points sensor of MolmoSpaces. The sensor renders a
# segmentation mask for each camera at each step, and no positronic observation reads it. A token without the key
# keeps it.
WITH_OBJECT_IMAGE_POINTS = 'with_object_image_points'
MOLMO_OBJECT_IMAGE_POINTS_SENSOR = 'object_image_points'
# In a reset token: the ``success_profile.SuccessProfile`` value that judges the episode. A token without the key
# judges it by ``molmo_native``.
TOKEN_SUCCESS_PROFILE = 'success_profile'
TASK_NAME = 'name'
TASK_HORIZON_SEC = 'task_horizon_sec'
# The horizon override of a task in seconds, or None when the benchmark sets the horizon.
TASK_HORIZON_OVERRIDE_SEC = 'task_horizon_override_sec'
# The hook file that the server runs, as ``<file name>@sha256:<digest of the bytes it ran>``, or None without one.
TASK_ENV_HOOK = 'env_hook'


class HookFile(NamedTuple):
    """In a selection and a reset token: a hook file on the server's box, and the SHA-256 digest it must have.

    A selection or a token without these keys gets the default hook, which changes nothing.
    """

    env_hook: Path
    env_hook_sha256: str

    @classmethod
    def read(cls, path: Path) -> 'HookFile':
        """The hook file at ``path``, with the digest of its bytes."""
        return cls(path, hashlib.sha256(path.read_bytes()).hexdigest())

    @classmethod
    def of(cls, request: dict[str, Any]) -> 'HookFile | None':
        if cls._fields[0] not in request:
            return None
        path, sha256 = (request[field] for field in cls._fields)
        return cls(Path(path), sha256)

    def request(self) -> dict[str, str]:
        """The keys of the hook file in a selection or a reset token, which carries the path as a string."""
        return {field: str(value) for field, value in self._asdict().items()}

    @property
    def record(self) -> str:
        """The ``TASK_ENV_HOOK`` value of the hook file."""
        return f'{self.env_hook.name}@sha256:{self.env_hook_sha256}'


META_TASK = 'task'
META_HOUSE_INDEX = 'house_index'
# The ``TASK_ENV_HOOK`` value of the hook that the server ran at the reset. A server that predates it states none.
META_ENV_HOOK = 'env_hook'
# The ``success_profile.SuccessProfile`` value that judges the episode. A server that predates profiles states none.
META_SUCCESS_PROFILE = 'success_profile'

MOLMO_OBS_QPOS = 'qpos'  # MolmoSpaces joint positions, grouped by robot move group.

OBS_SIM_STATE = 'sim_state'  # MuJoCo mjSTATE_INTEGRATION vector.
# The task's metrics at this step, keyed by recording suffix: its reward, and the entries of its info.
OBS_TASK_METRICS = 'task_metrics'
# The metric that holds the task's reward.
TASK_METRIC_REWARD = 'reward'
TASK_METRIC_TERMINATED = 'terminated'
TASK_METRIC_TRUNCATED = 'truncated'

# The left shoulder camera under its benchmark names, in Pi-policy preference order.
LEFT_SHOULDER_CAMERAS = ('droid_shoulder_light_randomization', 'exo_camera_1')
# The robot's right shoulder camera. No benchmark records it, so the name is positronic's own.
RIGHT_SHOULDER_CAMERA = 'right_shoulder_camera'

# Closed finger joint position used by MolmoSpaces' pi_policy.py to normalize gripper observations.
GRIPPER_QPOS_CLOSED = 0.824033

# Closed actuator command from MolmoSpaces' franka_droid_view.py; 0 is fully open.
ROBOTIQ_CLOSED = 255.0


def is_rgb_frame(value: Any) -> bool:
    """Whether a value is an HWC uint8 RGB image."""
    return isinstance(value, np.ndarray) and value.ndim == 3 and value.shape[2] == 3 and value.dtype == np.uint8


def normalize_grip_qpos(gripper_qpos: Any) -> float:
    """Gripper closure in [0, 1], from the first Robotiq finger's joint position."""
    return float(np.clip(np.asarray(gripper_qpos).reshape(-1)[0] / GRIPPER_QPOS_CLOSED, 0.0, 1.0))


def grip_command_to_actuator(grip: float) -> float:
    """Robotiq actuator command in [0, 255] for a closure in [0, 1]; larger values close the gripper."""
    return float(np.clip(grip, 0.0, 1.0)) * ROBOTIQ_CLOSED


def resolve_episode_seed(episode: Any, episode_index: int, override_seed: int | None = None) -> int:
    """The episode seed, following MolmoSpaces' ``JsonEvalRunner.get_episode_seed`` convention."""
    if override_seed is not None:
        return int(override_seed)
    spec_seed = getattr(episode, 'seed', None)
    return int(spec_seed) if spec_seed is not None else int(episode_index)


def horizon_steps(horizon_sec: float | None, policy_dt_ms: float) -> int | None:
    """``horizon_sec`` in policy steps, as MolmoSpaces converts its own ``--task_horizon_sec``, or None. Raise for a
    horizon shorter than one step."""
    if horizon_sec is None:
        return None
    steps = round(horizon_sec * 1000.0 / policy_dt_ms)
    if steps < 1:
        raise ValueError(f'horizon_sec {horizon_sec} is shorter than one policy step of {policy_dt_ms} ms')
    return steps


# A reflection across the robot base's XZ plane, and a flip of the camera's own x axis. A camera looks along -Z with +Y
# up, so its view and up directions reflect, and its x axis turns to keep the frame right-handed.
_REFLECT_Y = np.diag([1.0, -1.0, 1.0])
_FLIP_CAMERA_X = np.diag([-1.0, 1.0, 1.0])


def mirror_camera_pose(offset: Any, quat: Any) -> tuple[np.ndarray, np.ndarray]:
    """A robot-mounted camera pose reflected to the other side of the robot base; ``quat`` is wxyz."""
    rotation = Rotation.from_quat(np.asarray(quat, dtype=np.float64), scalar_first=True).as_matrix()
    mirrored = Rotation.from_matrix(_REFLECT_Y @ rotation @ _FLIP_CAMERA_X)
    return _REFLECT_Y @ np.asarray(offset, dtype=np.float64), mirrored.as_quat(scalar_first=True)


def jitter_camera_pose(
    offset: Any,
    quat: Any,
    pos_noise_range: tuple[float, float] | None,
    orientation_noise_degrees: float | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """A robot-mounted camera pose randomized as MolmoSpaces' ``CameraManager`` does it, with draws from ``rng``."""
    offset = np.asarray(offset, dtype=np.float64)
    rotation = Rotation.from_quat(np.asarray(quat, dtype=np.float64), scalar_first=True)
    if pos_noise_range is not None:
        offset = offset + rng.uniform(pos_noise_range[0], pos_noise_range[1], size=3)
    if orientation_noise_degrees is not None:
        euler = rng.uniform(-orientation_noise_degrees, orientation_noise_degrees, size=3)
        rotation = Rotation.from_euler('xyz', euler, degrees=True) * rotation
    return offset, rotation.as_quat(scalar_first=True)


def episode_rng(bench: BenchmarkPath, episode_index: int) -> np.random.Generator:
    """A generator keyed by the episode's place in the asset packs alone; no run or trial seed changes its draws."""
    digest = hashlib.sha256(f'{bench.relative.as_posix()}#{episode_index}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))


# `positronic_evals.molmo_spaces` holds the list, and the sim server's interpreter cannot import that package.
def load_right_view_blocked(path: Path) -> dict[BenchmarkPath, frozenset[int]]:
    """The blocked episodes of every swept benchmark, from the right-view blocked list at ``path``."""
    return {BenchmarkPath.parse(rel): frozenset(indices) for rel, indices in json.loads(path.read_text()).items()}


def select_episodes(bench: BenchmarkPath, count: int, pinned: list[int] | None, blocked: frozenset[int]) -> list[int]:
    """Every episode outside ``blocked`` when ``pinned`` is None, else ``pinned``, which must avoid ``blocked``."""
    if pinned is None:
        return [i for i in range(count) if i not in blocked]
    out_of_range = [i for i in pinned if not 0 <= i < count]
    if out_of_range:
        raise ValueError(f'episodes {out_of_range} out of range for the {count} episodes of {bench.relative}')
    hidden = sorted(set(pinned) & blocked)
    if hidden:
        raise ValueError(
            f'episodes {hidden} of {bench.relative} hide the start grasp site from the right shoulder camera; '
            'select others (the right-view blocked list names them)'
        )
    return list(pinned)
