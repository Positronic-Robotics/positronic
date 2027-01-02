"""RoboLab behind the env-server protocol, in RoboLab's own interpreter: ``RobolabEnv``, the base of each robot that an
env server puts in the task scenes. ``serve.py`` runs the server, as ``launcher.py`` spawns it.

It imports only robolab, isaaclab and the modules beside it, never positronic, and importing it launches the Isaac
app. A robot module (``droid_env``, ``yam_env``) subclasses ``RobolabEnv``. It imports this module before any isaaclab
or robolab module, and imports only env_server, robolab, isaaclab and the modules beside it. One server serves one
robot (``--robot``, as ``module:Class``) and every camera set of that robot, and steps at most ``--max-envs`` scene
clones, one per slot.

The wire contract:

- The robot module states the action that the env steps from the wire commands, and the arm fields of an observation.
- The reset token names the RoboLab env, the instruction variant and the camera set. A reset reads no draw, because
  RoboLab's eval path has no seed hook. A reset rebuilds the scene only when its ``scene_key`` changes.
- A success ends its episode ``success_tail.TAIL_SEC`` later, or earlier at the time limit or at a fault of its arm
  state, so that the video shows the result. The clone runs on under its client's commands until then, and the
  success stays.
- A clone that terminates freezes, with a zero action, on its verdict until the slowest clone of the batch ends, or
  until its slot resets alone into the batch (``reset_slot``), with the batch's task.
- A subtask condition or final success condition that holds at the first surviving step of an episode counts only
  after it fails once (``reset_credit``).
- ``gt_state`` (``keys.GT_STATE``) holds per slot, for each contact object but the table, its pose (position in the
  frame of ``_ENV_IN_WORLD``; rotation in the world frame) and whether the contact sensor of the robot's gripper label
  (``_gripper``) touches it; and RoboLab's progress through each condition chain of the current subtask.
- ``--task-lib`` adds a task library (``task_catalog``) to the server: its tasks run by name beside the
  benchmark. The robot module states whether the camera sets of the library's ``cameras.py`` join its own.
"""

import argparse
import math
import sys
import tempfile
from abc import abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

import arm_fault
import cv2  # noqa: F401 -- robolab requires cv2 imported before isaaclab
import drawn_scene
import keys
import link_pose
import numpy as np
import protocol  # pyright: ignore[reportMissingImports]
import reset_credit
import success_tail
import telemetry
import torch
from isaaclab.app import AppLauncher
from scene_key import scene_key
from server import DEFAULT_JOIN_DEADLINE, EnvProtocol
from task_catalog import TaskCatalog

# Before the Isaac launch, so that a run of this file costs nothing.
if __name__ == '__main__':
    sys.exit('env.py serves no robot: run serve.py')

# Isaac's rigid bring-up order: parse CLI args, launch the app, and only then import anything that touches the
# omni/isaaclab runtime — which forces the second import block below and the module-level parse. ``validate.py``
# imports this module without ``--port`` and ``--robot``, so ``serve.py`` checks them instead of argparse.
parser = argparse.ArgumentParser(description='Serve RoboLab over the env-server protocol.')
parser.add_argument('--host', default='localhost')
parser.add_argument('--port', type=int)
parser.add_argument('--robot', help='the RobolabEnv subclass of the served robot, as module:Class')
parser.add_argument('--max-envs', type=int, default=1, help='the most scene clones this server steps at once')
parser.add_argument(
    '--join-deadline',
    type=float,
    default=DEFAULT_JOIN_DEADLINE,
    help='seconds the first reset of a batch waits for the clones whose clients have not asked for it',
)
parser.add_argument('--task-lib', type=Path, action='append', default=[], help='a task library directory; repeatable')
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.enable_cameras = True  # not a CLI flag: every robolab runner forces it (the image obs need rendering)
simulation_app = AppLauncher(args).app

import omni.kit.app  # noqa: E402
import omni.timeline  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402  # pyright: ignore[reportMissingImports]
from isaaclab.sim import spawn_from_usd  # noqa: E402  # pyright: ignore[reportMissingImports]
from isaaclab.sim.utils import clone, make_uninstanceable  # noqa: E402  # pyright: ignore[reportMissingImports]
from isaaclab.utils.math import quat_apply_inverse  # noqa: E402  # pyright: ignore[reportMissingImports]
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402  # pyright: ignore[reportMissingImports]

import robolab.constants  # noqa: E402
from robolab.core.environments.config import parse_env_cfg  # noqa: E402  # pyright: ignore[reportMissingImports]
from robolab.core.environments.factory import get_envs  # noqa: E402
from robolab.core.environments.runtime import create_env  # noqa: E402

# robolab resolves from its own uv project at run time, so the checker cannot see these modules.
from robolab.core.events.subtask_recorder import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    SubtaskCompletionRecorderTerm,
)
from robolab.core.task.instruction import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    select_instruction_fields,
)
from robolab.core.task.task import resolve_instruction  # noqa: E402  # pyright: ignore[reportMissingImports]
from robolab.core.utils.function_loader import get_callable_info  # noqa: E402  # pyright: ignore[reportMissingImports]
from robolab.core.utils.isaaclab_compat import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    as_torch,
    scene_state_from_isaaclab,
    scene_state_to_isaaclab,
)
from robolab.core.world.world_state import get_world  # noqa: E402  # pyright: ignore[reportMissingImports]

# Both flags gate recorder construction in the env cfg's ``__post_init__``, so they are set before any
# ``create_env``: subtask progress feeds the wire ``subtask`` observation; per-step image recording only bloats
# the HDF5 the recorder writes. ``create_env`` also writes ``env_cfg.json`` and recordings into the global
# output dir — point it at a temp dir instead of robolab's repo checkout.
robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = True
robolab.constants.RECORD_IMAGE_DATA = False
robolab.constants.set_output_dir(tempfile.mkdtemp(prefix='robolab-env-'))


class RobolabEnv(EnvProtocol):
    """A RoboLab task behind the ``tasks``/``reset``/``step``/``close`` the env server serves.

    Built from the reset token's key (RoboLab env name, instruction variant, episode length, camera set) and the
    clone count, and cached; ``reset`` rebuilds when the key changes and re-randomizes the scene through RoboLab's
    own reset events, or restores an exact recorded state when the token carries one (demo replay). ``step`` maps
    each slot's forwarded commands into its row of the robot's action and reports, per slot, ``done`` (episode over)
    and ``success`` (the task's success termination fired). A slot whose arm state has a fault
    (``arm_fault.arm_faults``) ends its episode as a failure with ``fault``, and the other slots continue. A fault
    after the step of a success only ends the tail of that success.

    The scene clones, one per slot and at most ``max_envs``, share one task, one sim and one ``env.step``; the whole
    batch reruns the same task on every reset, since RoboLab clones a single registered env.
    """

    # The one entry of a task's contact list that the gripper's batch contact sensor leaves out. A contact query over
    # the other entries, in their order, reads that sensor in one pass
    # (``robolab.core.sensors.contact_sensor_utils.create_contact_sensors``).
    _TABLE = 'table'
    # The env origin in the world frame that the server reports every pose in.
    _ENV_IN_WORLD = np.zeros(3, dtype=np.float32)
    # Asset colliders out of the physics, by prim path tail. orange1's stem is 2 mm thick and stands 8.5 mm out of
    # the fruit, and a gripper finger that pins it blows the solver up.
    _DISABLED_COLLIDERS = ('/Orange_01/OrangeStem',)
    # The scene entry and the prim of the table that the robot stands on (``robolab.core.environments.scene_fixture``).
    _FIXTURE = 'table_fixture'

    def __init__(self, max_envs: int = 1):
        if max_envs < 1:
            raise ValueError(f'a server steps at least one scene clone, not {max_envs}')
        self._max_envs = max_envs
        self._num_envs = 0  # the clones of the built env
        self._key = None
        # RoboLab's env, its cfg and the handles below resolve only inside RoboLab's own interpreter, so the
        # checker cannot see their types here.
        self._env: Any = None
        self._env_cfg: Any = None
        self._meta = None
        self._control_dt = None
        # The camera set of each task registered with gymnasium in this process. RoboLab names the env by the task
        # alone, so a task registers again, in place of its prior entry, only when its camera set changes.
        self._registered: dict[str, str] = {}
        self._catalog = TaskCatalog.load(
            Path(robolab.constants.TASK_DIR), args.task_lib, robolab.constants.BENCHMARK_TASK_CATEGORIES
        )
        # Rebuilt with the env: robot handles and model-structure indices.
        self._robot: Any = None
        self._joint_ids: Any = None  # every arm joint of the robot, in the order of the wire arms
        self._grip: Any = None  # each slot's latest grip command per arm, which an arm with no command holds
        self._faults: list[str | None] = []  # per slot, the first fault of its arm state in this episode
        self._world: Any = None
        self._gripper = ''  # the contact gripper label that the gripper contact of the ``gt_state`` reads
        self._objects: list[str] = []
        self._links: dict[str, tuple[str, str]] = {}  # ``link_pose.articulation_links`` of the world
        self._subtask_recorder: Any = None
        self._fixture_tops: list[torch.Tensor] = []  # per clone, ``_fixture_top``; empty for a scene without a fixture
        self._depth_camera: str | None = None  # the scene camera that ``_require_drawn`` reads, if any
        self._success_tail: success_tail.SuccessTail | None = None
        self._success_credit: reset_credit.SuccessCredit | None = None
        self._native_terminated: np.ndarray | None = None
        self._shown_chains: list[Any] = []  # each slot's chain machine at the last frame
        self._episode = 0  # the number of the current episode, counted by resets
        self._episode_task = ''  # the task of the current episode
        self._timeline = omni.timeline.get_timeline_interface()
        self._kit_app = omni.kit.app.get_app()

    @property
    def num_slots(self) -> int:
        return self._max_envs

    def _timed_phase(self, method: Callable[..., Any], name: str) -> Callable[..., Any]:
        """``method`` wrapped to record a ``name`` span (parented to the in-flight ``env.step``/``env.reset``)
        each call, so the sim's native physics/render cost decomposes the step under ``--timing``."""

        def timed(*args: Any, **kwargs: Any) -> Any:
            with telemetry.span(name):
                return method(*args, **kwargs)

        return timed

    def tasks(self, spec: dict[str, Any]) -> list[dict[str, Any]]:
        """The tasks ``spec`` selects: ``task`` is one of RoboLab's categories, a task name, or a list of
        names. Without a ``task`` the whole benchmark runs. A task library's task runs only by its name. Each record
        states the instruction in the phrasing that ``instruction_type`` names and names that phrasing for the reset.
        A task that has phrasings but not that one raises ``ValueError`` here, before any scene is built."""
        selected = self._catalog.select(spec.get('task'))
        instruction_type = spec[keys.SELECT_INSTRUCTION_TYPE]
        return [
            {
                keys.RECORD_NAME: t.name,
                keys.RECORD_EPISODE_LENGTH_S: t.episode_length_s,
                protocol.TASK_INSTRUCTION: resolve_instruction(
                    select_instruction_fields(t.instruction, instruction_type), instruction_type
                ),
                keys.RECORD_INSTRUCTION_TYPE: instruction_type,
            }
            for t in selected
        ]

    @staticmethod
    @clone
    def _spawn_uninstanced(
        prim_path: str, cfg: Any, translation: Any = None, orientation: Any = None, **kwargs: Any
    ) -> Any:
        """Isaac Lab's USD spawner, with no instanced prim in the result. Isaac Sim 6 can leave the instanced meshes of
        a scene out of the image when the process built a scene before."""
        prim = spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
        make_uninstanceable(prim_path)
        return prim

    @staticmethod
    def _add_depth_image(cfg: Any) -> str | None:
        """Give the first fixed camera of the image observations a depth image, and return its name. ``None`` when all
        cameras stand on the robot."""
        for name in vars(cfg.observations.image_obs):
            camera: Any = getattr(cfg.scene, name, None)
            if isinstance(camera, CameraCfg) and '/robot/' not in camera.prim_path:
                camera.data_types = [*camera.data_types, 'depth']
                return name
        return None

    def _fixture_top(self, slot: int) -> torch.Tensor:
        """A grid of points on the top face of the bounding box of a clone's table fixture, in the world frame."""
        prim = self._env.sim.stage.GetPrimAtPath(f'{self._env.scene.env_prim_paths[slot]}/{self._FIXTURE}')
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(prim)
        low, high = (torch.tensor(corner) for corner in (box.ComputeAlignedRange().min, box.ComputeAlignedRange().max))
        x, y = torch.meshgrid(torch.linspace(0.1, 0.9, 9), torch.linspace(0.1, 0.9, 9), indexing='ij')
        return low + torch.stack([x, y, torch.ones_like(x)], dim=-1).reshape(-1, 3) * (high - low)

    def _build(
        self, task: str, instruction_type: str, episode_length_s: float | None, cameras: str, num_envs: int
    ) -> None:
        self._key = None  # a build that raises leaves no cached env for the next reset to reuse
        if self._env is not None:
            self._env.close()  # release the prior task's env before create_env opens a fresh USD stage
        self._num_envs = num_envs
        if self._registered.get(task) != cameras:
            self._register(task, cameras)
            self._registered[task] = cameras
        env_name = get_envs(task=task)[0]
        # ``create_env`` parses a named scene with these arguments and builds its registered entry point,
        # ``RobolabEnv``, from the cfg; a parsed cfg goes to the same class, with the changes below.
        scene = parse_env_cfg(
            env_name,
            device=args.device,
            seed=0,
            num_envs=self._num_envs,
            env_spacing=None,
            eye=None,
            lookat=None,
            use_fabric=True,
        )
        if getattr(scene.scene, self._FIXTURE, None) is not None:
            scene.scene.table_fixture.spawn.func = self._spawn_uninstanced
        self._depth_camera = self._add_depth_image(scene)
        if episode_length_s is not None:
            scene.episode_length_s = episode_length_s
            # RoboLab takes a time-out within two control steps for a physics artifact and resets the clone in
            # place, so such an episode never ends.
            if math.ceil(episode_length_s / (scene.sim.dt * scene.decimation)) <= success_tail.RESET_IN_PLACE_STEPS:
                raise ValueError(f'an episode of {episode_length_s} s is too short for RoboLab to end it')
        self._env, self._env_cfg = create_env(
            scene, device=args.device, num_envs=self._num_envs, instruction_type=instruction_type
        )
        self._disable_colliders()
        fixture = getattr(self._env_cfg.scene, self._FIXTURE, None)
        self._fixture_tops = [] if fixture is None else [self._fixture_top(slot) for slot in range(self._num_envs)]
        self._control_dt = self._env_cfg.sim.dt * self._env_cfg.decimation
        # The sim context's physics ``step`` and ``render`` are the two native phases inside ``env.step``;
        # re-wrapped per build (a fresh env brings a fresh SimulationContext) so their spans nest under the
        # step. Only under --timing — the wrapper is skipped otherwise so an untimed run pays nothing.
        if telemetry.active():
            self._env.sim.step = self._timed_phase(self._env.sim.step, 'physics')
            self._env.sim.render = self._timed_phase(self._env.sim.render, 'render')
        self._success_tail = success_tail.SuccessTail(self._num_envs, self._control_dt)
        self._success_credit = reset_credit.SuccessCredit(self._num_envs)
        terminations = self._env.termination_manager
        terminations.compute = self._tailed(terminations.compute)
        # ``META_INSTRUCTION`` is the instruction text in the phrasing of the reset: ``create_env`` keeps the selected
        # phrasings as a ``{phrasing: text}`` dict. The rest names the task.
        self._meta = {
            keys.META_INSTRUCTION: resolve_instruction(self._env_cfg.instruction, instruction_type),
            'env_name': env_name,
            'task_name': self._env_cfg._task_name,
            'attributes': list(self._env_cfg._task_attributes),
        }
        self._robot = self._env.scene['robot']
        self._bind_robot()
        self._world = get_world(self._env)
        self._objects = [name for name in self._env_cfg.contact_object_list if name != self._TABLE]
        self._links = link_pose.articulation_links(self._world)
        # None for a task without subtasks: RoboLab adds no term for it.
        self._subtask_recorder = self._env.recorder_manager.get_term(SubtaskCompletionRecorderTerm)
        if self._subtask_recorder is not None:
            self._gate_reset_credit(self._subtask_recorder)

    def _gate_reset_credit(self, recorder: Any) -> None:
        """Put ``reset_credit.ResetCredit`` on the subtask conditions of the task. The recorder steps the chain machines
        in ``record_post_step``, so the credit observes each step there first. Each reset of the recorder's chain
        machines, RoboLab's resets in place among them, starts the credit of those clones again."""
        subtasks = {id(subtask): subtask for machine in recorder.subtask_state_machines for subtask in machine.subtasks}
        credit = reset_credit.ResetCredit(self._num_envs, subtasks.values())
        record_post_step, reset = recorder.record_post_step, recorder.reset

        def observed_post_step() -> Any:
            credit.observe(self._env)
            return record_post_step()

        def credited_reset(env_ids: Any = None) -> Any:
            credit.reset(env_ids)
            return reset(env_ids)

        recorder.record_post_step = observed_post_step
        recorder.reset = credited_reset

    def _disable_colliders(self) -> None:
        """Take each collider of ``_DISABLED_COLLIDERS`` in every scene clone out of the physics."""
        for prim in Usd.PrimRange(self._env.sim.stage.GetPrimAtPath(self._env.scene.env_ns)):
            if str(prim.GetPath()).endswith(self._DISABLED_COLLIDERS) and prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)

    @abstractmethod
    def _register(self, task: str, cameras: str) -> None:
        """Register the RoboLab env of ``task`` with this server's robot and the camera set ``cameras``."""

    @abstractmethod
    def _bind_robot(self) -> None:
        """Read the handles of the robot from the built env: ``_joint_ids``, ``_grip``, ``_gripper`` and the robot's
        own."""

    @abstractmethod
    def _robot_meta(self) -> dict[str, Any]:
        """The ``robot_meta`` of a reset."""

    @abstractmethod
    def _action(self, actions: dict[int, dict[str, Any]]) -> torch.Tensor:
        """The ``(num_envs, action values)`` action that the env steps, from each slot's wire action. It also updates
        ``_grip``."""

    @abstractmethod
    def _arm_observations(self, proprio: dict[str, Any]) -> list[dict[str, Any]]:
        """Per slot, the arm fields of the observation payload."""

    def _end_episode(self, slots: list[int] | None = None) -> None:
        """Report what the episode of each slot of ``slots``, or of every slot, has to report as it ends."""

    def _arm_faults(self) -> list[str | None]:
        """Per slot, the fault of its arm state now, or ``None``."""
        assert self._control_dt is not None  # set by the build that a reset runs first
        data = self._robot.data
        return arm_fault.arm_faults(
            self._measured_q().cpu().numpy(),
            as_torch(data.joint_vel)[:, self._joint_ids].cpu().numpy(),
            as_torch(data.joint_pos_limits)[:, self._joint_ids].cpu().numpy(),
            self._control_dt,
        )

    def _tailed(self, compute: Callable[[], torch.Tensor]) -> Callable[[], torch.Tensor]:
        """The termination manager's ``compute``, with each success termination held back for its replay tail.

        RoboLab counts every termination that is not a time-out as a success. The write goes into ``terminated``
        itself, because it is the manager's own buffer: ``env.step``, RoboLab's freeze and its recorders read it.
        """
        terminations = self._env.termination_manager

        def tailed() -> torch.Tensor:
            compute()
            assert self._success_tail is not None
            assert self._success_credit is not None
            fired = terminations.terminated.cpu().numpy().astype(bool, copy=True)
            # Capture RoboLab's pre-tail native termination before overwriting the buffer for the replay tail.
            self._native_terminated = fired
            ended = success_tail.step_success_gate(
                self._success_credit,
                self._success_tail,
                fired,
                terminations.time_outs.cpu().numpy(),
                np.array([fault is not None for fault in self._arm_faults()]),
                self._env.episode_length_buf.cpu().numpy(),
            )
            terminations.terminated[:] = torch.as_tensor(ended, device=terminations.terminated.device)
            return terminations.dones

        return tailed

    @staticmethod
    def _in_camera(camera: Any, slot: int, points: torch.Tensor) -> np.ndarray:
        """World ``points`` in the optical frame of the camera of clone ``slot``."""
        position, quat = as_torch(camera.pos_w)[slot], as_torch(camera.quat_w_ros)[slot]
        return quat_apply_inverse(quat.expand(len(points), 4), points.to(position) - position).cpu().numpy()

    def _require_drawn(self, slots: list[int]) -> None:
        """Raise when the depth camera of a clone in ``slots`` does not show the robot or its table fixture. The next
        reset then builds the scene again. Without a depth camera, nothing is checked."""
        if self._depth_camera is None:
            return
        camera = self._env.scene[self._depth_camera].data
        # The first body of an articulation is its base. The base of the arm is at the top of the fixture, so a drawn
        # fixture would also pass for a drawn arm.
        depth, links = as_torch(camera.output['depth']), as_torch(self._robot.data.body_pos_w)[:, 1:]
        for slot in slots:
            image = depth[slot].squeeze(-1).cpu().numpy()
            intrinsics = as_torch(camera.intrinsic_matrices)[slot].cpu().numpy()
            missing = []
            if not drawn_scene.body_drawn(image, intrinsics, self._in_camera(camera, slot, links[slot])):
                missing.append('robot')
            if self._fixture_tops and not drawn_scene.surface_drawn(
                image, intrinsics, self._in_camera(camera, slot, self._fixture_tops[slot])
            ):
                missing.append(self._FIXTURE)
            if missing:
                self._key = None
                raise RuntimeError(f'{self._episode_task} slot {slot}: the image does not show {", ".join(missing)}')

    @telemetry.traced(telemetry.SPAN_ENV_RESET)
    def reset(self, token: dict[str, Any], draws: dict[int, Any], slots: int | None = None) -> dict[str, Any]:
        num_envs = self._max_envs if slots is None else slots
        if not 1 <= num_envs <= self._max_envs:
            raise ValueError(f'{num_envs} scene clones asked for, but this server steps 1 to {self._max_envs}')
        self._end_episode()
        self._episode += 1
        self._episode_task = token[keys.TOKEN_TASK]
        key = scene_key(token, num_envs)
        if key != self._key:
            self._build(*key)
            self._key = key
        else:
            assert self._env is not None  # the else runs only when a prior reset built the cached env
            self._env.reset_eval_state()  # unfreeze terminated envs so the next trial runs on the cached env
        assert self._env is not None  # built above (key change) or already live (cached)
        assert self._success_tail is not None
        assert self._success_credit is not None
        self._success_tail.reset()
        self._success_credit.reset()
        self._native_terminated = None
        self._grip.zero_()
        self._shown_chains = [None] * self._num_envs
        # RoboLab's own episode runner resets twice — the first randomizes, the second settles the freshly
        # placed scene into the sensors (robolab/eval/episode.py).
        self._env.reset()
        obs, _extras = self._env.reset()
        state = token.get(keys.TOKEN_STATE)
        if state is not None:
            # A recording is env-origin relative and wxyz. It overlays the post-reset state, because
            # ``reset_to`` wants every entity and an older recording can lack the static ones (the table).
            live = scene_state_from_isaaclab(self._env.scene.get_state(is_relative=True))
            merged = scene_state_to_isaaclab(self._merged_state(live, state))
            obs, _extras = self._env.reset_to(merged, None, is_relative=True)
        self._faults = self._arm_faults()
        # Zero progress: the recorder's infos still hold the prior trial until a step refreshes them.
        slots_all = list(range(self._num_envs))
        self._require_drawn(slots_all)
        observed = self._observe(obs, np.zeros((self._num_envs, 4), dtype=np.float32), slots_all, reset=True)
        return {
            protocol.SLOTS: [{protocol.FRAME_OBS: o} for o in observed],
            protocol.FRAME_META: self._meta,
            protocol.FRAME_ROBOT_META: self._robot_meta(),
            protocol.FRAME_CONTROL_DT: self._control_dt,
        }

    @telemetry.traced(telemetry.SPAN_ENV_RESET)
    def reset_slot(self, token: dict[str, Any], draw: Any, slot: int) -> dict[str, Any]:
        """Reset clone ``slot`` alone, with the task of the batch, while the other clones keep their state.

        The reset writes the default state of the clone into the scene and does not step the physics. It runs twice, as
        ``reset`` does. Each per-slot field of this server starts again for the clone.
        """
        if self._env is None or scene_key(token, self._num_envs) != self._key:
            raise ValueError(
                'a slot resets alone only with the task, the episode length, the camera set and the clones of the batch'
            )
        if token.get(keys.TOKEN_STATE) is not None:
            raise ValueError('a slot that resets alone restores no recorded state')
        assert self._success_tail is not None  # built with the env
        assert self._success_credit is not None  # built with the env
        self._end_episode([slot])
        self._success_tail.reset([slot])
        self._success_credit.reset([slot])
        self._grip[slot] = 0.0
        self._shown_chains[slot] = None
        env_ids = torch.tensor([slot], dtype=torch.long, device=self._env.device)
        self._reset_clones(env_ids)
        obs = self._reset_clones(env_ids)
        self._require_drawn([slot])
        self._faults[slot] = self._arm_faults()[slot]
        (observed,) = self._observe(obs, np.zeros((self._num_envs, 4), dtype=np.float32), [slot], reset=True)
        return {
            protocol.SLOTS: {slot: {protocol.FRAME_OBS: observed}},
            protocol.FRAME_META: self._meta,
            protocol.FRAME_ROBOT_META: self._robot_meta(),
            protocol.FRAME_CONTROL_DT: self._control_dt,
        }

    def _reset_clones(self, env_ids: torch.Tensor) -> dict[str, Any]:
        """Isaac Lab's reset of the clones ``env_ids`` alone, and the observation after it.

        RoboLab's ``RobolabEnv`` has no reset of one clone. After the first step, its ``_reset_idx`` freezes a clone in
        place of a reset, and only ``reset_eval_state`` unfreezes, for every clone. So the clones leave RoboLab's frozen
        set and its results, and the reset runs as before the first step, where ``_reset_idx`` resets each clone it
        gets. These are the fields of RoboLab v0.3.3 (``robolab/core/environments/env.py``).
        """
        env = self._env
        env._frozen_envs[env_ids] = False
        env._pre_step_frozen[env_ids] = False
        for env_id in env_ids.tolist():
            env._env_results.pop(env_id, None)
            env._env_term_step.pop(env_id, None)
        stepped, env._has_stepped = env._has_stepped, False
        try:
            obs, _extras = env.reset(env_ids=env_ids)
        finally:
            env._has_stepped = stepped
        return obs

    def _frozen_slots(self) -> list[bool]:
        """Per slot, whether RoboLab froze it — its episode ended and its verdict is recorded."""
        active = set(self._env.active_env_ids)
        return [slot not in active for slot in range(self._num_envs)]

    def _slot_vector(self, value: Any, dtype: Any) -> np.ndarray:
        """Convert a per-clone tensor or array to a 1-D numpy vector of length ``_num_envs``."""
        if value is None:
            raise RuntimeError('expected a per-clone step signal, got None')
        raw = value.detach().cpu() if hasattr(value, 'detach') else value
        vec = np.asarray(raw, dtype=dtype).ravel()
        if vec.size != self._num_envs:
            raise RuntimeError(f'expected {self._num_envs} slot values, got {vec.size}')
        return vec

    @telemetry.traced(telemetry.SPAN_ENV_STEP)
    def step(self, actions: dict[int, dict[str, Any]]) -> dict[str, Any]:
        assert self._env is not None  # step is only served after a reset built the env
        assert self._success_tail is not None  # built with the env
        # Isaac pauses its timeline while assets stream in; stepping a paused sim stalls, so pump the kit
        # update loop until it plays again (robolab's episode loop does the same before every step).
        while not self._timeline.is_playing():
            self._kit_app.update()
        succeeded_earlier = self._success_tail.succeeded()
        self._native_terminated = None
        obs, reward, _term, trunc, _info = self._env.step(self._action(actions))
        self._require_drawn(list(range(self._num_envs)))
        if self._native_terminated is None:
            raise RuntimeError('RoboLab termination wrapper did not capture native termination for this step')
        rewards = self._slot_vector(reward, np.float64)
        terms = self._slot_vector(self._native_terminated, bool)
        truncs = self._slot_vector(trunc, bool)
        now = success_tail.verdict_faults(self._arm_faults(), succeeded_earlier)
        self._faults = [first or fault for first, fault in zip(self._faults, now, strict=True)]
        # ``done``/``success`` key off RoboLab's frozen-env accounting, not the raw term/trunc flags: a
        # termination within the first two steps is a physics artifact its env resets in place and keeps
        # running (never frozen, no verdict), while a real success/time-out freezes the env and records one. A
        # success freezes at the end of its tail. A faulted slot is done too, with no success. A fault after the step of
        # a success ends the tail, and the success stays.
        frozen = self._frozen_slots()
        results = self._env.get_env_results()
        observed = self._observe(obs, self._subtask_progress(), list(range(self._num_envs)), reset=False)
        return {
            protocol.SLOTS: [
                {
                    protocol.FRAME_OBS: observed[slot],
                    protocol.FRAME_DONE: frozen[slot] or fault is not None,
                    protocol.FRAME_SUCCESS: frozen[slot] and fault is None and bool(results[slot]['success']),
                    protocol.FRAME_REWARD: float(rewards[slot]),
                    protocol.FRAME_TERMINATED: bool(terms[slot]),
                    protocol.FRAME_TRUNCATED: bool(truncs[slot]),
                    **({protocol.FRAME_FAULT: fault} if fault is not None else {}),
                }
                for slot, fault in enumerate(self._faults)
            ],
            protocol.FRAME_CONTROL_DT: self._control_dt,
        }

    def _measured_q(self) -> torch.Tensor:
        """Every slot's measured arm joints, ``(num_envs, len(_joint_ids))``."""
        return as_torch(self._robot.data.joint_pos)[:, self._joint_ids]

    def _merged_state(self, base: Any, overlay: Any) -> Any:
        """The scene's live state tree with the recording's entries written over it, as device tensors.

        A recording holds one scene, so each recorded leaf is copied into the row of every clone.
        """
        if not isinstance(base, dict):
            return torch.as_tensor(overlay, dtype=base.dtype, device=self._env.device).expand_as(base).clone()
        return {
            key: self._merged_state(value, overlay[key]) if key in overlay else value for key, value in base.items()
        }

    def _subtask_progress(self) -> np.ndarray:
        """Every slot's live subtask progress as the wire ``[status, completed, total, score]`` vector,
        ``(num_envs, 4)``. A width RoboLab reports for some other number of slots raises here."""
        subtask = np.zeros((self._num_envs, 4), dtype=np.float32)
        if self._subtask_recorder is not None:
            infos = self._subtask_recorder.infos
            subtask[:] = [(info['status'], info['completed'], info['total'], info['score']) for info in infos]
        return subtask

    @telemetry.traced('gt_state')
    def _gt_state(self, slots: list[int], *, reset: bool) -> list[dict[str, Any]]:
        """The ``keys.GT_STATE`` entry of each slot of ``slots``: a flat dict from a recorded suffix to its value."""
        states: list[dict[str, Any]] = [{} for _ in slots]
        for name in self._objects:
            pos, quat = link_pose.object_pose(self._world, name, self._links)
            poses = torch.cat([pos, quat], dim=-1).cpu().numpy().astype(np.float32)
            poses[:, :3] += self._ENV_IN_WORLD
            for state, slot in zip(states, slots, strict=True):
                state[f'.{keys.GT_STATE_OBJECTS}.{name}.{keys.GT_STATE_POSE}'] = poses[slot]
        for slot, state in zip(slots, states, strict=True):
            # On a reset frame the contact sensor still holds the prior trial's last physics step.
            touched = (
                set()
                if reset
                else set(self._world.get_objects_in_contact_with(self._gripper, self._objects, env_id=slot))
            )
            for name in self._objects:
                state[f'.{keys.GT_STATE_OBJECTS}.{name}.{keys.GT_STATE_GRIPPER_CONTACT}'] = name in touched
            state.update(self._progress(slot))
        return states

    def _progress(self, slot: int) -> dict[str, bool]:
        """Per condition of each chain in the slot's current subtask, whether RoboLab counts it done.

        RoboLab replaces a subtask's chain machine in the step that completes the subtask. So the frame of that step
        also reports the machine that RoboLab replaced. Empty for a task without subtasks.
        """
        if self._subtask_recorder is None:
            return {}
        current = self._subtask_recorder.subtask_state_machines[slot].conditionals_state_machine
        shown, self._shown_chains[slot] = self._shown_chains[slot], current
        progress = {}
        for chains in {id(c): c for c in (shown, current) if c is not None}.values():
            progress.update(self._chain_progress(chains))
        return progress

    @staticmethod
    def _chain_progress(chains: Any) -> dict[str, bool]:
        """Per condition of each chain that one RoboLab chain machine tracks, whether it is done."""
        prefix = f'.{keys.GT_STATE_PROGRESS}.{chains.subtask_group_id}'
        progress = {}
        for group, done in chains.object_completed_table.items():
            for index, ((condition, _score), condition_done) in enumerate(
                zip(chains.subtask.get_group(group), done, strict=True)
            ):
                name, _params = get_callable_info(condition)
                progress[f'{prefix}.{group}.{index}.{name}'] = bool(condition_done)
        return progress

    def _observe(
        self, obs: dict[str, Any], subtask: np.ndarray, slots: list[int], *, reset: bool
    ) -> list[dict[str, Any]]:
        """The observation payload of each slot of ``slots``. It moves the chain machine that each of them shows."""
        images = obs['image_obs']
        arms = self._arm_observations(obs['proprio_obs'])
        gt_states = self._gt_state(slots, reset=reset)
        return [
            {
                **arms[slot],
                **{name: frame[slot].cpu().numpy() for name, frame in images.items()},
                keys.SUBTASK: subtask[slot],
                keys.GT_STATE: gt_state,
            }
            for slot, gt_state in zip(slots, gt_states, strict=True)
        ]

    def close(self) -> None:
        self._end_episode()
        if self._env is not None:
            self._env.close()
            self._env = None
