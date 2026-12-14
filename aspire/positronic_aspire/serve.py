"""Serve ``PickCube`` on a model server, so that a rig runs it as a remote policy.

The config gives the calls of the policy and the codec of the wire. ``example.py`` overrides the config and runs it.
"""

import configuronic as cfn
from positronic_model_server.server import ModelServer
from positronic_model_server.server_wire import ServedHostPort
from positronic_model_server.websocket_wire import WebsocketWire

from positronic.policy.base import Policy
from positronic.policy.codecs import Codec
from positronic.policy.serve import PolicyModel

from .pick_cube import PickCube

pick_cube = cfn.Config(PickCube)


@cfn.config(policy=pick_cube, fps=15.0, host='0.0.0.0', port=8000, auth_token=None)
def serve(policy: Policy, codec: Codec, fps: float, host: str, port: int, auth_token: str | None) -> None:
    """Serve ``policy`` with ``codec`` on ``host:port``. The rig asks for the next step at ``fps``."""
    server = ModelServer(lambda: PolicyModel(policy, codec, fps), auth_token=auth_token)
    server.serve([WebsocketWire(ServedHostPort(host, port))])
