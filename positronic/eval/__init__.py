from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import BuiltinFunctionType, FunctionType
from typing import Any

import configuronic as cfn
import numpy as np
from configuronic.config import INSTANTIATE_PREFIX
from pydantic_core import to_jsonable_python

import pimm
from positronic import geom
from positronic.dataset.serializers import Serializer
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame, ee_frames_entry
from positronic.eval import keys as eval_keys
from positronic.keys import EE_POSE, JOINTS, ONE_ARM, TARGET_EE_POSE, arm_signal
from positronic.utils import redact_secrets


def robot_static_meta(arms: Sequence[str | None]) -> dict[str, Any]:
    """Embodiment-level static meta of ``arms``: how recorded signals map to the canonical robot fields of each arm,
    and the site each pose signal is reported at. Each signal of an arm is named by ``arm_signal``."""
    pose_signals = [arm_signal(EE_POSE, arm) for arm in arms] + [arm_signal(TARGET_EE_POSE, arm) for arm in arms]
    return {
        eval_keys.JOINT_SIGNALS: [arm_signal(JOINTS, arm) for arm in arms],
        eval_keys.POSE_SIGNALS: pose_signals,
        **ee_frames_entry({signal: EEFrame(site=GRIPPER_SITE) for signal in pose_signals}),
    }


ROBOT_STATIC_META = robot_static_meta(ONE_ARM)


# The meta of an arm that publishes no model: no pose signal has a frame, so its rig runs joint-only policies only.
NO_MODEL_ROBOT_META = {eval_keys.POSE_SIGNALS: [], EE_FRAMES: {}}

_QUAT = geom.Rotation.Representation.QUAT


def mount_vector(base_pose: geom.Transform3D) -> list[float]:
    """``base_pose`` as a ``MOUNTS`` value: ``[tx, ty, tz, qw, qx, qy, qz]``."""
    return base_pose.as_vector(_QUAT).tolist()


def mount_pose(mount: Sequence[float]) -> geom.Transform3D:
    """The arm base pose of a ``MOUNTS`` value. A value of three numbers is a position with no rotation."""
    vector = np.asarray(mount, dtype=np.float64)
    if vector.shape == (3,):
        return geom.Transform3D(vector)
    if vector.shape != (3 + _QUAT.size,):
        raise ValueError(f'A mount is [tx, ty, tz] or [tx, ty, tz, qw, qx, qy, qz], got {list(mount)}')
    return geom.Transform3D.from_vector(vector, _QUAT)


def only_keep_written_signals(static: dict[str, Any], written: set[str]) -> dict[str, Any]:
    """Filter ``joint_signals`` and ``pose_signals`` to names the episode actually recorded."""
    return {
        **static,
        **{
            key: [name for name in static[key] if name in written]
            for key in (eval_keys.JOINT_SIGNALS, eval_keys.POSE_SIGNALS)
            if key in static
        },
    }


def _config_leaf_as_json(value: Any) -> Any:
    if isinstance(value, np.ndarray | np.generic):
        return value.tolist()
    if isinstance(value, type | FunctionType | BuiltinFunctionType):
        return f'{INSTANTIATE_PREFIX}{value.__module__}.{value.__qualname__}'
    return repr(value)


def rig_config_meta(config: cfn.Config) -> dict[str, Any]:
    """The static meta that records ``config`` under ``RIG_CONFIG``: its tree with the defaults of each target, as JSON
    data, with each secret redacted."""
    tree = to_jsonable_python(config.to_dict(defaults=True), fallback=_config_leaf_as_json)
    return {eval_keys.RIG_CONFIG: redact_secrets(tree)}


@dataclass
class Observation:
    """A policy-facing signal source and the serializer for its canonical entries.

    The same serializer feeds the policy *and* records the signal — recording is
    canonical policy I/O. ``None`` passes the device value through unchanged. A
    serializer that returns ``None`` drops the value from both the recording and the
    policy input.

    TODO(#638): the serializer (and most of this class's reason to exist) goes away
    once serialization is type-owned: the value's domain type will own its policy- and
    dataset-side encoding, so the channel won't carry a serializer at all.
    """

    source: pimm.ControlSystemEmitter
    serializer: Serializer | None
    # TODO(#638): Remove suffixes when the embodiment declares native signals instead of serializer outputs.
    # The possible suffixes of this source's policy-facing names. An empty suffix keeps the binding name.
    suffixes: tuple[str, ...] = ('',)


@dataclass
class Command:
    """A policy action channel: where its waypoints go, and the serializer that records them under the
    channel's own key."""

    dest: pimm.ControlSystemReceiver
    serializer: Serializer | None


@dataclass
class Embodiment:
    """The signal-dict contract the Harness drives, produced by a factory.

    Backed by 1 or N device control systems. Holds the observation
    serializers (which own the canonical key names), command channels, and what
    a trial readies; the Harness reads these to assemble policy inputs and
    demux actions. ``control_systems`` lists those devices for the runner to
    schedule, and ``simulated`` marks a sim embodiment (virtual clock, in-process
    scheduling).
    """

    descriptor: str
    observations: dict[str, Observation]
    commands: dict[str, Command]
    # Everything a trial readies before it opens, keyed by ``ARM``, ``SCENE`` and the like. One
    # handler serves one caller, so a device backing several command channels appears here once. An arm answers a
    # ``MoveStatus``, and a scene answers None.
    prepare_handlers: dict[str, pimm.calls.ControlSystemHandler[Any, Any]]
    static_meta: dict[str, Any]
    meta_source: pimm.ControlSystemEmitter | None
    # One emitter per arm, keyed by its joint signal; statics carry each key as ``{key: {joint signal: value}}``.
    arm_meta_sources: dict[str, pimm.ControlSystemEmitter] = field(default_factory=dict)
    # One emitter per camera that sends meta at each open, keyed by its image signal; statics merge it into ``cameras``.
    camera_meta_sources: dict[str, pimm.ControlSystemEmitter] = field(default_factory=dict)
    # One handler per device that can hold an error, called with no argument before each episode and before
    # ``prepare_handlers``. A handler named like an observation or a privileged input is also called between episodes
    # while that signal carries a ``pimm.SignalError``. A device answers once it gives valid data, or with the error it
    # cannot clear.
    ready_handlers: dict[str, pimm.calls.ControlSystemHandler[None, None]] = field(default_factory=dict)
    control_systems: tuple[pimm.ControlSystem, ...] = ()
    simulated: bool = False
    # The input of each device that moves to a park pose after a time with no command while the input is True.
    # Each input is False from the ready call of an episode until the harness answers the call, and True after.
    idle_park_inputs: tuple[pimm.ControlSystemReceiver[bool], ...] = ()


class InferenceCharge(StrEnum):
    """What policy computation costs a simulated episode on its clock."""

    # The world holds still until the call answers, so the call costs no episode time.
    ZERO = 'none'
    # The wall duration of each outer decision and each submitted call, including waits and preserving overlap.
    WALL = 'wall'
    # The time the server reports it computed for the call, without its wait for a slot that other sessions hold.
    # A call that reports no server time costs its wall time.
    SERVER = 'server'


@dataclass
class Task:
    """One trial: the goal the policy conditions on, the time budget it runs under, and what sets it up."""

    # The initial instruction a driver can publish when it starts the trial.
    instruction: str
    # Time budget for a rollout; ``None`` ends on ``Eval.done`` alone.
    timeout_sec: float | None
    # What to ask for, keyed as ``Embodiment.prepare_handlers`` is; a handler this does not name goes unasked
    prepare_args: dict[str, Any] = field(default_factory=dict)
    # What the episode records as this trial's identity: its seed, its place in the sweep, its scene
    meta: dict[str, Any] = field(default_factory=dict)
    # What policy computation costs the trial. Only a sim reads it: a real rig pays the wall time.
    inference_charge: InferenceCharge = InferenceCharge.WALL


# rules-allow: stale-doc — a plan is read for what is left, which needs the landed steps marked
# rules-allow: diff-comments — the marks are the plan's state, not a note about an edit
# TODO: one lifecycle for every trial: sim or real, attended or not.
# Roadmap:
# [✓] ``privileged``, ``done`` and ``reset`` are per-run: they move to ``Eval``.
# [✓] ``trials`` becomes ``list[Task]``, one per trial; a ``Task`` carries what ``reset`` is called with.
# [✓] A driver walks the list and calls ``perform_task(task)``; the Harness keeps no plan.
# [✓] ``inference_charge`` is a ``Task`` field, not a context key.
# [✓] Split the reset token from the policy input: the instruction is all a trial gives the policy.
# [✓] Homing becomes a ``prepare`` call the arm and gripper answer once in place; ``Command.home`` goes with it.
# [✓] A trial's reset is every ``prepare`` it asks for — scene, arm, gripper — and it opens once all answer.
# [✓] ``command.Reset`` goes: a robot is moved by a ``prepare`` call that names where to go.
# [✓] The recorder keeps what is on the wire when it opens, and a producer publishes the scene as it answers.
# [✓] A config makes each attended trial, so the keyboard path makes none of its own.
# [✓] A task source makes the plan when the world starts.
# [✓] One runner builds the world for both.
# [✓] A session reports the model's meta, so a policy holds none.
# [✓] The episode call carries the session that runs it, so the Harness holds no policy.
# [✓] The episode call names where it records, so the Harness holds no dataset.
# [✓] A benchmark answers ``tasks(spec)``, so positronic holds no task table of its own.
# [✓] A task carries its instruction as data, so no trial reads it after the reset.
# [ ] A sim eval config names a selection, and a spec flag narrows it to one task.
# [ ] A task names its model, and a routed policy serves the mix.
# [ ] A session logs the trials it ran, and a later run replays that log.
@dataclass
class Eval:
    """An eval = embodiment + the tasks to run on it, produced by a single config.

    ``privileged`` and ``done`` are per-run, not per-task: the World wires the signals once, before it runs.
    ``tasks`` makes the sweep — one entry per (scenario, seed). A driver calls it when it starts, so a
    source that asks its env what tasks it has reaches a live one.
    """

    embodiment: Embodiment
    tasks: Callable[[], Iterable[Task]]
    privileged: dict[str, pimm.ControlSystemEmitter] = field(default_factory=dict)
    done: pimm.ControlSystemEmitter | None = None
    # Source of the initial instruction and subsequent updates when the run uses an external source.
    instruction: pimm.ControlSystemEmitter[str] | None = None
