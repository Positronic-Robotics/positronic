import copy
import logging
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.inference.contracts import ObservationSnapshot, QueryKind
from lerobot.inference.policy_runner import PolicyRunner
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.constants import ACTION as LEROBOT_ACTION
from lerobot.utils.feature_spec import FeatureSpec

from positronic import keys
from positronic.offboard.spec import Model
from positronic.policy import keys as policy_keys
from positronic.policy.base import Obs
from positronic.policy.codecs import ACTION, SplitActionChunk
from positronic.policy.codecs.observation import TASK_FIELD

logger = logging.getLogger(__name__)


@dataclass
class _Session:
    """The runner of one session, and the subtask that its actions follow."""

    runner: PolicyRunner
    task: str = ''
    subtask: str = ''
    asked_at: float = -math.inf


class LerobotModel(Model):
    """A LeRobot 0.7 checkpoint. Each session runs its own `PolicyRunner` over one copy of the weights.

    A call returns the whole action chunk. With ``arms``, each action row holds the actions of those arms one after
    another, in equal parts, and the chunk returns each part as the action of its arm. With ``subtask_interval``, the
    policy names the next subtask of the task at that interval in seconds, and its actions follow that subtask.
    With ``trust_remote_code``, the processors may import the Python code that the checkpoint carries.
    ``processor_overrides`` maps a processor step of the checkpoint to arguments that replace its saved ones.
    """

    @staticmethod
    def _feature_spec(name: str, feature: PolicyFeature) -> FeatureSpec:
        """The input that a `PolicyRunner` takes for a feature of the checkpoint. Images are channels-last."""
        if feature.type is FeatureType.VISUAL:
            channels, height, width = feature.shape
            return FeatureSpec(name, (height, width, channels), 'uint8', kind='rgb', semantics=feature.type.value)
        return FeatureSpec(name, tuple(feature.shape), 'float32', semantics=feature.type.value)

    def __init__(
        self,
        checkpoint: Path,
        device: str,
        *,
        arms: Sequence[str] = (),
        subtask_interval: float | None = None,
        trust_remote_code: bool = False,
        processor_overrides: Mapping[str, Mapping[str, Any]] | None = None,
        extra_meta: dict[str, Any] | None = None,
    ):
        config = PreTrainedConfig.from_pretrained(checkpoint)
        config.pretrained_path = checkpoint
        config.device = device
        if config.action_feature is None:
            raise ValueError(f'The checkpoint {checkpoint} declares no action feature')
        self._device = device
        self._policy = get_policy_class(config.type).from_pretrained(checkpoint, config=config).to(device).eval()
        if subtask_interval is not None and not self._policy.supports_text_generation():
            raise ValueError(f'A {config.type} policy generates no text, so it cannot name subtasks')
        self._subtask_interval = subtask_interval
        overrides = {step: dict(arguments) for step, arguments in (processor_overrides or {}).items()}
        overrides.setdefault('device_processor', {})['device'] = device
        self._processors = make_pre_post_processors(
            config, pretrained_path=checkpoint, preprocessor_overrides=overrides, trust_remote_code=trust_remote_code
        )
        self._features = tuple(
            self._feature_spec(name, feature) for name, feature in (config.input_features or {}).items()
        )
        # Only some policy configs declare the names of their action values. lerobot reads the field the same way.
        names = getattr(config, 'action_feature_names', None) or ()
        shape = tuple(config.action_feature.shape)
        self._action = FeatureSpec(LEROBOT_ACTION, shape, 'float32', names=names, semantics=FeatureType.ACTION.value)
        self._fields = [keys.arm_channel(ACTION, arm) for arm in arms]
        self._sessions: dict[str, _Session] = {}
        self._meta = {**(extra_meta or {}), policy_keys.TYPE: config.type}

    def meta(self) -> dict[str, Any]:
        return self._meta

    def warm_observation(self) -> dict[str, Any]:
        """Zero inputs of the shapes that the policy takes."""
        return {TASK_FIELD: '', **{f.name: np.zeros(f.shape, dtype=f.dtype) for f in self._features}}

    def _new_session(self) -> _Session:
        preprocessor, postprocessor = copy.deepcopy(self._processors)
        runner = PolicyRunner(
            self._policy,
            preprocessor,
            postprocessor,
            # The runner only states this value to its remote clients. `ChunkedSchedule` sets the rate of play.
            action_interval=1.0,
            features=self._features,
            action_feature=self._action,
            language_enabled=self._subtask_interval is not None,
        )
        return _Session(runner)

    def _instruction(self, session: _Session, features: dict[str, np.ndarray], task: str) -> str:
        """The text that the actions follow: the task, or the subtask that the policy names for it."""
        if self._subtask_interval is None or not task:
            return task
        now = time.monotonic()
        if task != session.task or now - session.asked_at >= self._subtask_interval:
            snapshot = ObservationSnapshot(features, now, task)
            session.subtask = session.runner.query(snapshot, kind=QueryKind.NEXT_SUBTASK.value, text=task)
            session.task, session.asked_at = task, now
            logger.info('Subtask %r of the task %r', session.subtask, task)
        return session.subtask

    def __call__(self, obs: Obs, *, session_id: str) -> list[dict[str, Any]]:
        session = self._sessions.get(session_id)
        if session is None:
            session = self._sessions[session_id] = self._new_session()
        features = {f.name: np.asarray(obs[f.name], dtype=f.dtype) for f in self._features}
        instruction = self._instruction(session, features, str(obs[TASK_FIELD]))
        chunk = session.runner.predict(ObservationSnapshot(features, time.monotonic(), instruction))
        actions = chunk.canonical_actions.numpy()
        if not self._fields:
            return [{ACTION: action} for action in actions]
        parts = np.split(actions, len(self._fields), axis=1)
        return SplitActionChunk().decode(dict(zip(self._fields, parts, strict=True)))

    def end_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def close(self) -> None:
        self._sessions.clear()
        del self._policy
        if self._device.startswith('cuda'):
            torch.cuda.empty_cache()
