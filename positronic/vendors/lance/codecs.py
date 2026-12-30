"""Lance codecs.

Mirror the existing LeRobot codecs but add static scalar fields that the Lance
converter writes as scalar columns in the wide per-episode table.
"""

import uuid as _uuid

import configuronic as cfn

from positronic import keys
from positronic.cfg import codecs as base
from positronic.dataset.episode import Episode
from positronic.dataset.transforms.episode import Derive, EpisodeTransform, Get
from positronic.policy.base import Capabilities, Signature
from positronic.policy.codecs import Codec


def _random_uuid(_episode: Episode) -> str:
    return str(_uuid.uuid4())


class _StaticScalars(Codec):
    """Adds arbitrary static scalars derived from the raw episode."""

    def __init__(self, **derivations):
        self._derivations = derivations

    def signature(self, parent: Capabilities, child: Signature | None) -> Signature:
        return Signature()

    @property
    def training_encoder(self) -> EpisodeTransform:
        return Derive(**self._derivations)


@cfn.config(training_fps=15.0, binarize_grip=None, uuid=False)
def _compose(obs, action, training_fps: float, binarize_grip, uuid: bool):
    derivations = {'current_task': Get(keys.TASK, ''), 'language_instruction1': Get(keys.TASK, '')}
    if uuid:
        derivations['uuid'] = _random_uuid
    inner = base.compose(obs=obs, action=action, training_fps=training_fps, binarize_grip=binarize_grip)
    return inner & _StaticScalars(**derivations)


ee = _compose.override(obs=base.eepose_obs.override(image_size=(512, 512)), action=base.absolute_pos_action)
