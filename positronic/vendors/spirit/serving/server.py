"""Serve Spirit v1.8 in its native interpreter through the thin model server."""

import logging
import math
import os
from functools import partial
from pathlib import Path
from typing import Any

import configuronic as cfn
import numpy as np
from positronic_model_server.serialization import check_int_range
from positronic_model_server.server import Model, ModelServer, Session
from positronic_model_server.server_wire import ServedHostPort
from positronic_model_server.websocket_wire import WebsocketWire

from . import keys, recipe

logger = logging.getLogger(__name__)


class SpiritSession(Session):
    def __init__(self, policy: Any, client_stack: dict):
        super().__init__(client_stack)
        self._policy = policy

    def infer(self, observation: Any) -> Any:
        return {keys.ACTION: self._policy.predict(observation)}


class SpiritModel(Model):
    """Shared stateless DROID weights; a session holds no state of its own."""

    def __init__(self, policy: Any, *, metadata: dict, image_mappings: dict[str, str]):
        self._policy = policy
        super().__init__(
            parameters={
                keys.HORIZON_SEC: None,
                keys.IMAGE_MAPPINGS: image_mappings,
                keys.COMPRESS_IMAGES: True,
                keys.JPEG_QUALITY: 90,
            },
            metadata={**metadata, keys.ACTION_FPS: keys.FPS},
        )
        self.prepare_session(self.parameters)

    def prepare_session(self, params: dict[str, Any]) -> SpiritSession:
        horizon = params[keys.HORIZON_SEC]
        if horizon is not None and (type(horizon) not in (int, float) or not 0 < horizon < math.inf):
            raise ValueError(f'{keys.HORIZON_SEC} must be finite and positive')
        mappings = params[keys.IMAGE_MAPPINGS]
        if (
            not isinstance(mappings, dict)
            or set(mappings) != set(keys.CAMERAS)
            or any(not isinstance(source, str) or not source for source in mappings.values())
        ):
            raise ValueError(f'{keys.IMAGE_MAPPINGS} must name a source for each of {list(keys.CAMERAS)}')
        check_int_range(params[keys.JPEG_QUALITY], 0, 100, keys.JPEG_QUALITY)
        if type(params[keys.COMPRESS_IMAGES]) is not bool:
            raise ValueError(f'{keys.COMPRESS_IMAGES} must be a boolean')
        return SpiritSession(self._policy, recipe.client_stack(fps=keys.FPS, **params))

    def close(self) -> None:
        self._policy.close()

    def warmup(self) -> None:
        logger.info('Warming Spirit before binding listeners')
        width, height = keys.VIEW_SIZE
        observation = {name: np.zeros((height, width, 3), np.uint8) for name in keys.CAMERAS}
        observation.update({
            keys.EE_POSE: np.array([0.45, 0.0, 0.45, 0.0, 1.0, 0.0, 0.0]),
            keys.GRIP: 0.0,
            keys.TASK: 'Pick up the object.',
        })
        self._policy.predict(observation)


def load_model(
    checkpoint: Path,
    *,
    image_mappings: dict[str, str],
    device: str = 'cuda',
    used_chunk_size: int = 16,
    gripper_threshold: float = 0.5,
) -> SpiritModel:
    from .native import Policy  # noqa: PLC0415 — CLI help must load without native dependencies.

    policy = Policy(checkpoint, device=device, used_chunk_size=used_chunk_size, gripper_threshold=gripper_threshold)
    try:
        model = SpiritModel(
            policy,
            image_mappings=image_mappings,
            metadata={keys.TYPE: 'spirit_v18', keys.CHECKPOINT_ID: str(checkpoint)},
        )
        model.warmup()
        return model
    except BaseException:
        policy.close()
        raise


@cfn.config(
    checkpoint=Path('/opt/spirit/checkpoints/Spirit-v1.8-Franka'),
    image_mappings=recipe.droid_cameras(),
    device='cuda',
    used_chunk_size=16,
    gripper_threshold=0.5,
    host='0.0.0.0',
    port=8000,
)
def serve(
    checkpoint: Path,
    image_mappings: dict[str, str],
    device: str,
    used_chunk_size: int,
    gripper_threshold: float,
    host: str,
    port: int,
):
    server = ModelServer(
        partial(
            load_model,
            Path(checkpoint),
            image_mappings=image_mappings,
            device=device,
            used_chunk_size=used_chunk_size,
            gripper_threshold=gripper_threshold,
        ),
        auth_token=os.environ.get(keys.AUTH_TOKEN_ENV),
    )
    server.serve([WebsocketWire(ServedHostPort(host, port))])


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    cfn.cli({'droid': serve})


if __name__ == '__main__':
    main()
