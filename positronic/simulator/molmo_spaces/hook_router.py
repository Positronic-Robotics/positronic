"""A MolmoSpaces server that runs the episodes of each hook file in an env server process of its own.

A hook file adds its directories to the import path of its process, and it registers its modules, its task classes
and its resources there. So two versions of one hook cannot share a process, and an episode without a hook must not
run after an episode with one. The router serves the env-server wire on one address. It starts the env server of a
hook file at the first request that names it, and keeps it until the router stops. The default hook, which changes
nothing, has an env server of its own too.

The router sends each request of a client to the env server of the hook that the request names: a task listing by
its selection, and a reset by its token. A step goes to the env server of the last reset of the client. Each client
holds one connection to each env server that it used, until it closes.
"""

import subprocess
import threading
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from websockets.sync.client import ClientConnection, connect
from websockets.sync.server import Server, ServerConnection, serve

from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.launcher import serve_subprocess
from positronic.simulator.molmo_spaces import env_hook, mapping

# Starts the env server process of one hook file on a host and a port.
Spawn = Callable[[str, int], subprocess.Popen]

# The command of a request that names a hook file, and the field of the request that names it.
_HOOK_FIELDS = {protocol.Command.TASKS: protocol.SPEC, protocol.Command.RESET: protocol.TOKEN}


@dataclass
class _HookServer:
    """The env server process of one hook file: started once, and stopped when the router stops."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    process: ExitStack = field(default_factory=ExitStack)
    address: tuple[str, int] | None = None


def _error(e: Exception) -> bytes:
    return protocol.encode({protocol.ERROR: f'{type(e).__name__}: {e}'})


class _Client:
    """The connections of one client of the router to the env servers that it used."""

    def __init__(self, address: Callable[[mapping.HookFile | None], tuple[str, int]]) -> None:
        self._address = address  # The address of the env server of a hook file.
        self._upstreams: dict[mapping.HookFile | None, ClientConnection] = {}
        self._reset: ClientConnection | None = None  # The connection of the last reset.

    def upstream(self, request: dict[str, Any]) -> ClientConnection:
        """The connection to the env server that answers ``request``, which is not a close."""
        command = protocol.Command(request[protocol.CMD])
        if command not in _HOOK_FIELDS:
            if self._reset is None:
                raise RuntimeError(f'a {command.value} needs a reset first')
            return self._reset
        hook_file = mapping.HookFile.of(request[_HOOK_FIELDS[command]])
        if hook_file not in self._upstreams:
            host, port = self._address(hook_file)
            self._upstreams[hook_file] = connect(
                f'ws://{host}:{port}/', max_size=None, compression=None, ping_timeout=protocol.HEARTBEAT_TIMEOUT_S
            )
        if command is protocol.Command.RESET:
            self._reset = self._upstreams[hook_file]
        return self._upstreams[hook_file]

    def close(self) -> None:
        for upstream in self._upstreams.values():
            upstream.close()  # The env server frees the slot of the client.


class HookRouter:
    """Serve the env-server wire on ``host`` and ``port``, with one env server process for each hook file.

    ``spawn`` starts an env server process on a host and a port. A request can name only a hook file under
    ``hook_root``, and without it no hook file.
    """

    def __init__(self, spawn: Spawn, hook_root: Path | None, host: str, port: int) -> None:
        self._spawn = spawn
        self._hook_root = hook_root
        self._host, self._port = host, port
        self._lock = threading.Lock()  # guards ``_servers``
        self._servers: dict[mapping.HookFile | None, _HookServer] = {}
        self._server: Server | None = None

    def _address(self, hook_file: mapping.HookFile | None) -> tuple[str, int]:
        """The address of the env server of ``hook_file``, which starts at the first call."""
        if hook_file is not None:
            env_hook.under_root(self._hook_root, hook_file.env_hook)
        with self._lock:
            server = self._servers.setdefault(hook_file, _HookServer())
        # The start can take minutes; only the clients of this hook file wait for it.
        with server.lock:
            if server.address is None:
                server.address = server.process.enter_context(serve_subprocess(self._spawn, self._host))
            return server.address

    def _handle(self, connection: ServerConnection) -> None:
        client = _Client(self._address)
        try:
            for message in connection:
                request = protocol.decode(message)
                if request.get(protocol.CMD) == protocol.Command.CLOSE.value:
                    connection.send(protocol.encode({protocol.OK: True}))
                    return
                try:
                    upstream = client.upstream(request)
                except Exception as e:  # The client gets the error as its answer, as from an env server.
                    connection.send(_error(e))
                    continue
                upstream.send(message)
                connection.send(upstream.recv())
        finally:
            client.close()

    def serve_forever(self) -> None:
        """Serve until ``shutdown``; each env server process stops after the router stops serving."""
        # No deflate: see "The env-server wire" in positronic/simulator/README.md.
        with serve(
            self._handle,
            self._host,
            self._port,
            max_size=None,
            compression=None,
            ping_timeout=protocol.HEARTBEAT_TIMEOUT_S,
        ) as server:
            self._server = server
            try:
                server.serve_forever()
            finally:
                with self._lock:
                    servers = list(self._servers.values())
                for hook_server in servers:
                    with hook_server.lock:  # A start that runs ends first, and its process stops too.
                        hook_server.process.close()

    def shutdown(self) -> None:
        if self._server is not None:
            self._server.shutdown()
