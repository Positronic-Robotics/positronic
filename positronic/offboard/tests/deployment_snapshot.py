"""What a deployment gives its model and its client, saved as JSON, so a test shows each change of either."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, get_args

import numpy as np

from positronic.drivers.roboarm import command
from positronic.offboard.spec import PolicyDeployment
from positronic.policy.codecs import Codec
from positronic.policy.spec import from_spec

# An array with more elements than this is saved as a digest.
_MAX_VALUES = 32


def _saved(value: Any) -> Any:
    """``value`` as JSON that keeps each dtype and each bit of a number."""
    if isinstance(value, get_args(command.CommandType)):
        return {'command': _saved(command.to_wire(value))}
    if isinstance(value, Mapping):
        return {name: _saved(item) for name, item in value.items()}
    if isinstance(value, list | tuple):
        return [_saved(item) for item in value]
    if isinstance(value, bytes):
        return {'bytes': value.hex()}
    if isinstance(value, np.ndarray | np.generic):
        array = np.asarray(value)
        if array.size > _MAX_VALUES:
            content = {'sha256': hashlib.sha256(array.tobytes()).hexdigest()}
        else:
            content = {'values': array.tolist()}
        return {'dtype': str(array.dtype), 'shape': list(array.shape), **content}
    return value


def snapshot(deployment: PolicyDeployment, obs: dict[str, Any], output: Any) -> dict[str, Any]:
    """The client stack and the metadata of ``deployment``, the input its model gets for ``obs``, and the commands
    the client gets when the model returns ``output``. The codec that a client builds from the spec of ``codec`` must
    give the same."""

    def served(codec: Codec) -> dict[str, Any]:
        inputs = []

        def model(model_input: dict[str, Any]) -> Any:
            inputs.append(model_input)
            return output

        commands = codec.wrap(model)(obs)
        return _saved({'model_input': inputs[0], 'commands': commands})

    assert deployment.codec is not None and deployment.server_codec is not None and deployment.model_input is not None
    result = served(deployment.server_codec)
    declared = from_spec(json.loads(json.dumps(deployment.codec.to_spec())))
    assert isinstance(declared, Codec)
    assert served(declared | deployment.model_input) == result, 'the declared codec differs from the codec'
    return {
        'local_stack': deployment.local.to_spec(),
        'compress_images': deployment.compress_images,
        'meta': _saved(deployment.meta()),
        **result,
    }


def check_snapshots(path: Path, snapshots: dict[str, dict[str, Any]]) -> None:
    """Compare ``snapshots`` with the file at ``path``. With no file, save them there and fail."""
    if not path.exists():
        path.write_text(json.dumps(snapshots, indent=1) + '\n')
        raise AssertionError(f'{path} did not exist. The test saved it; read it and run the test again')
    saved = json.loads(path.read_text())
    assert set(snapshots) == set(saved)
    for name, snapshot_ in snapshots.items():
        assert json.loads(json.dumps(snapshot_)) == saved[name], name


def textured_frame(height: int, width: int, seed: int) -> np.ndarray:
    """An RGB frame whose pixels change over the rows, the columns, the channels and ``seed``."""
    rows, columns, channels = np.indices((height, width, 3))
    return ((3 * rows + 5 * columns + 40 * channels + 17 * seed) % 256).astype(np.uint8)
