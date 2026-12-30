"""What a deployment gives its model and its client, saved as JSON, so a test shows each change of either."""

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, get_args

import numpy as np

from positronic.drivers.roboarm import command
from positronic.offboard.spec import PolicyDeployment
from positronic.policy.base import Capabilities, Obs, select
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
    give the same. Each codec must read only the fields that its signature names."""

    run = Capabilities(frozenset(obs))

    def served(codec: Codec) -> dict[str, Any]:
        inputs = []

        def model(model_input: Obs) -> Any:
            inputs.append(model_input)
            return output

        commands = codec.wrap(model)(select(obs, codec.signature(run, None)))
        return _saved({'model_input': inputs[0], 'commands': commands})

    assert deployment.codec is not None and deployment.server_codec is not None and deployment.model_input is not None
    result = served(deployment.server_codec)
    offered = deployment.server_codec.capabilities(run).observations
    assert result['model_input'].keys() <= offered, 'the codec encodes a field that it does not offer'
    declared = from_spec(json.loads(json.dumps(deployment.codec.to_spec())))
    assert isinstance(declared, Codec)
    assert served(declared | deployment.model_input) == result, 'the declared codec differs from the codec'
    named = select(declared.encode(obs), deployment.model_input.signature(declared.capabilities(run), None))
    assert _saved(deployment.model_input.encode(named)) == result['model_input'], 'the model input reads other fields'
    return {
        'local_stack': deployment.local.to_spec(),
        'compress_images': deployment.compress_images,
        'meta': _saved(deployment.meta()),
        **result,
    }


def _assert_same(actual: Any, saved: Any, where: str) -> None:
    """Compare two JSON values. The last bits of a float are free, because the math library of each platform rounds its
    own way."""
    if isinstance(saved, float) and isinstance(actual, float):
        assert math.isclose(actual, saved, rel_tol=1e-6, abs_tol=1e-7), f'{where}: {actual!r} is not {saved!r}'
    elif isinstance(saved, dict) and isinstance(actual, dict):
        assert actual.keys() == saved.keys(), where
        for name, value in saved.items():
            _assert_same(actual[name], value, f'{where}.{name}')
    elif isinstance(saved, list) and isinstance(actual, list):
        assert len(actual) == len(saved), where
        for index, value in enumerate(saved):
            _assert_same(actual[index], value, f'{where}[{index}]')
    else:
        assert type(actual) is type(saved) and actual == saved, f'{where}: {actual!r} is not {saved!r}'


def check_snapshots(path: Path, snapshots: dict[str, dict[str, Any]]) -> None:
    """Compare ``snapshots`` with the file at ``path``. With no file, save them there and fail."""
    if not path.exists():
        path.write_text(json.dumps(snapshots, indent=1) + '\n')
        raise AssertionError(f'{path} did not exist. The test saved it; read it and run the test again')
    _assert_same(json.loads(json.dumps(snapshots)), json.loads(path.read_text()), path.parent.parent.name)


def textured_frame(height: int, width: int, seed: int) -> np.ndarray:
    """An RGB frame whose pixels change over the rows, the columns, the channels and ``seed``."""
    rows, columns, channels = np.indices((height, width, 3))
    return ((3 * rows + 5 * columns + 40 * channels + 17 * seed) % 256).astype(np.uint8)
