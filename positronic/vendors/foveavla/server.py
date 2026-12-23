"""Serve FoveaVLA-Single: the stack that the rig runs, and the model behind FoveaVLA's own server."""

from pathlib import Path
from typing import Any

import configuronic as cfn
import numpy as np
from configuronic.cli import CommandTree

from pimm.logging import init_logging
from positronic import keys
from positronic.drivers.camera import BASELINE, CAMERA_MATRIX
from positronic.offboard.server import serve
from positronic.offboard.server_utils import warmup
from positronic.offboard.spec import Model, PolicyDeployment
from positronic.policy import Codec, Sequential
from positronic.policy import keys as policy_keys
from positronic.policy.codecs import PackFields
from positronic.policy.needs import stated_needs
from positronic.policy.processors import ChunkedSchedule, TrajectoryPlayer
from positronic.vendors import foveavla
from positronic.vendors.foveavla import codecs
from positronic.vendors.foveavla.model import FoveaVLAModel, FoveaVLAServer


def _warm_observation() -> dict[str, Any]:
    """A request as ``codecs.droid`` encodes one: black views of a 1280x720 stereo camera, the arm at zero."""
    width, height = foveavla.STEREO_SIZE
    camera_matrix = [[700.0, 0.0, width], [0.0, 700.0, height], [0.0, 0.0, 1.0]]
    return codecs.droid.instantiate().encode({
        keys.EXTERIOR_IMAGE: np.zeros((2 * height, 2 * width, 3), dtype=np.uint8),
        keys.camera_output(keys.EXTERIOR_IMAGE, keys.RIGHT_VIEW): np.zeros((height, width, 3), dtype=np.uint8),
        keys.camera_meta_of(keys.EXTERIOR_IMAGE): {CAMERA_MATRIX: camera_matrix, BASELINE: 0.12},
        keys.JOINTS: np.zeros(7),
        keys.GRIP: 0.0,
        keys.TASK: '',
    })


# ``infer_timeout`` bounds each answer of FoveaVLA's server. Its first answer compiles the model.
@cfn.config(
    foveavla_root=str(Path(__file__).parents[4] / 'FoveaVLA'),
    checkpoint='checkpoints/foveavla_single',
    port=8002,
    mem_fraction=0.7,
    infer_timeout=300.0,
)
def foveavla_model(foveavla_root: str, checkpoint: str, port: int, mem_fraction: float, infer_timeout: float) -> Model:
    """FoveaVLA-Single from ``checkpoint``, a path relative to ``foveavla_root`` or an absolute one."""
    server = FoveaVLAServer(Path(foveavla_root), Path(checkpoint), port, mem_fraction)
    meta = {
        policy_keys.TYPE: 'foveavla',
        policy_keys.CHECKPOINT_ID: Path(checkpoint).name,
        policy_keys.CHECKPOINT_PATH: checkpoint,
    }
    model = FoveaVLAModel(server, infer_timeout, meta)
    try:
        server.start()
        # FoveaVLA compiles its future box stage after it sends the actions. The second call waits for that box.
        warmup(model, _warm_observation(), calls=2)
    except Exception:
        model.close()
        raise
    return model


@cfn.config(codec=codecs.droid)
def pipeline(codec: Codec) -> PolicyDeployment:
    """The rig plays 8 of each chunk's steps at 15 Hz, as FoveaVLA's DROID client does. It sends only the observations
    that ``codec`` reads, and each image at the size its camera sends it, so the foveal crop is cut from the full
    source."""
    horizon_sec = foveavla.EXECUTED_STEPS / foveavla.FPS
    # The call fields name each call in the call log of the episode.
    sent = (*stated_needs(codec.meta).observations, policy_keys.CALL_ID, policy_keys.CALL_TIMINGS)
    local = Sequential(
        TrajectoryPlayer(replan_on_error=True),
        ChunkedSchedule(foveavla.FPS, horizon_sec),
        # It sends only these fields, and passes the answer of the server through.
        PackFields(encode_layout={name: [name] for name in sent}),
    )
    return PolicyDeployment(local, codec)


# The empty key is the default command, so a launch with no argument starts the server.
COMMANDS: CommandTree = {
    name: serve.override(model=foveavla_model, pipeline=pipeline) for name in ('', 'serve', 'droid')
}


if __name__ == '__main__':
    init_logging()
    cfn.cli(COMMANDS)
