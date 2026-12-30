"""The model an inference server loads, and the policy deployment it serves the model through."""

from abc import ABC, abstractmethod
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, ClassVar

from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.policy.base import Obs, Policy
from positronic.policy.codecs import Codec
from positronic.policy.needs import joined_needs_entry


class Model(ABC):
    """A loaded inference callable and the resources it owns."""

    # Whether each session keeps its own state, so the calls of two sessions can run at the same time.
    independent_sessions: ClassVar[bool] = False

    @abstractmethod
    def __call__(self, obs: Obs, *, session_id: str) -> Any: ...

    def end_session(self, session_id: str) -> Future[None] | None:
        """Release the session's state. Return its completion future if cleanup can overlap other sessions' calls."""
        return None

    def usage(self, session_id: str) -> dict[str, Any] | None:
        """What the session spent so far, for each answer to carry, or ``None`` for a model that counts nothing."""
        return None

    def meta(self) -> dict[str, Any]:
        return {}

    def close(self) -> None:
        """Release the model's resources after all calls have finished."""
        return None


@dataclass
class PolicyDeployment:
    """The parts between a robot and a model, which a session may retune.

    ``local`` is a client stack of processors and codecs. ``codec`` converts between the observations and commands of a
    robot and generic data. ``model_input`` holds the format of one model: it encodes the output of ``codec`` for the
    model, and decodes the model's output to plain data for ``codec``. Both codecs run on the server.
    """

    local: Policy
    codec: Codec | None = None
    compress_images: bool = True
    model_input: Codec | None = None

    def __post_init__(self) -> None:
        both = (
            self._server_meta.get(roboarm_keys.EE_FRAMES, {}).keys()
            & self.local.meta().get(roboarm_keys.EE_FRAMES, {}).keys()
        )
        if both:
            raise ValueError(
                f'Only one side of a deployment may declare the {roboarm_keys.EE_FRAMES} of {sorted(both)}'
            )

    @property
    def server_codec(self) -> Codec | None:
        """What wraps the model: ``codec`` around ``model_input``."""
        if self.codec is None or self.model_input is None:
            return self.codec or self.model_input
        return self.codec | self.model_input

    @property
    def _server_meta(self) -> dict[str, Any]:
        codec = self.server_codec
        return {} if codec is None else codec.meta()

    def meta(self) -> dict[str, Any]:
        """The server codec's meta and the client stack's, with the frames each side states merged per signal and their
        needs joined."""
        codec_meta = self._server_meta
        local_meta = self.local.meta()
        frames = {**codec_meta.get(roboarm_keys.EE_FRAMES, {}), **local_meta.get(roboarm_keys.EE_FRAMES, {})}
        meta = {**codec_meta, **local_meta, **joined_needs_entry(codec_meta, local_meta)}
        if frames:
            meta[roboarm_keys.EE_FRAMES] = frames
        return meta
