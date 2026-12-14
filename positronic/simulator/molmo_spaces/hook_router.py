"""A MolmoSpaces server that runs the episodes of each hook file in an env server process of its own.

A hook file runs in the process of its env server, and it can change the state of that process: the import path, the
cached modules, and what it registers. So two versions of one hook cannot share a process, and an episode without a
hook must not run after an episode with one. The router serves the env-server wire on one address. It starts the env
server of a hook file at the first request that names it, and keeps it until the router stops. The default hook, which
changes nothing, has an env server of its own too.

The router sends each request of a client to the env server of the hook that the request names: a task listing by
its selection, and a reset by its token. A step goes to the env server of the last reset of the client. Each client
holds one connection to each env server that it used, until it closes.
"""

import functools
import logging
import subprocess
import threading
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import ClientConnection, connect
from websockets.sync.server import Server, ServerConnection, serve

from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.launcher import serve_subprocess, terminate
from positronic.simulator.molmo_spaces import env_hook, mapping

logger = logging.getLogger(__name__)

# Starts the env server process of a hook file, or of the default hook for None, on a host and a port.
Spawn = Callable[[mapping.HookFile | None, str, int], subprocess.Popen]

# The command of a request that names a hook file, and the field of the request that names it.
_HOOK_FIELDS = {protocol.Command.TASKS: protocol.SPEC, protocol.Command.RESET: protocol.TOKEN}
# How long the router waits for an env server to acknowledge a close, in seconds.
_CLOSE_ACK_TIMEOUT_S = 5.0


@dataclass
class _HookServer:
    """The env server process of one hook file: started once, and stopped when the router stops."""

    address: Future[tuple[str, int]] = field(default_factory=Future)  # Set when the start ends.
    process: subprocess.Popen | None = None  # Set when the start spawns it.
    stack: ExitStack = field(default_factory=ExitStack)  # Stops the process.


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
        """Close the connection to each env server, which frees the slot of the client before it answers."""
        for upstream in self._upstreams.values():
            try:
                upstream.send(protocol.encode({protocol.CMD: protocol.Command.CLOSE.value}))
                upstream.recv(timeout=_CLOSE_ACK_TIMEOUT_S)
            except ConnectionClosed:
                pass  # An env server that left holds no slot.
            except TimeoutError:  # A cleanup: the slot frees when the connection closes below.
                logger.error('An env server did not acknowledge a close within %.1fs', _CLOSE_ACK_TIMEOUT_S)
            finally:
                upstream.close()
        self._upstreams.clear()


class HookRouter:
    """Serve the env-server wire on ``host`` and ``port``, with one env server process for each hook file.

    ``spawn`` starts the env server process of a hook file on a host and a port. A request can name only a hook file
    under ``hook_root``, and without it no hook file.
    """

    def __init__(self, spawn: Spawn, hook_root: Path | None, host: str, port: int) -> None:
        self._spawn = spawn
        self._hook_root = hook_root
        self._host, self._port = host, port
        self._lock = threading.Lock()  # guards ``_servers``, ``_stopping`` and each ``_HookServer.process``
        self._servers: dict[mapping.HookFile | None, _HookServer] = {}
        self._stopping = False
        self._server: Server | None = None

    def _address(self, hook_file: mapping.HookFile | None) -> tuple[str, int]:
        """The address of the env server of ``hook_file``, which the first call starts and the others wait for."""
        if hook_file is not None:
            env_hook.under_root(self._hook_root, hook_file.env_hook)
        with self._lock:  # One lookup and one insert: the first caller owns the start.
            if self._stopping:
                raise RuntimeError('the router stops')
            server = self._servers.get(hook_file)
            starts = server is None
            if server is None:
                server = self._servers[hook_file] = _HookServer()
        if starts:
            self._start(hook_file, server)
        return server.address.result()

    def _start(self, hook_file: mapping.HookFile | None, server: _HookServer) -> None:
        """Start the env server of ``hook_file`` with no lock held, and set its address or its error."""
        try:
            address = server.stack.enter_context(
                serve_subprocess(functools.partial(self._spawn_into, server, hook_file), self._host)
            )
        except BaseException as e:
            with self._lock:  # A later request starts it again.
                if self._servers.get(hook_file) is server:
                    del self._servers[hook_file]
            server.address.set_exception(e)
            return
        with self._lock:  # The address and the stop flag change together.
            stopped = self._stopping
            if not stopped:
                server.address.set_result(address)
        if stopped:
            server.stack.close()
            server.address.set_exception(RuntimeError('the router stops'))

    def _spawn_into(
        self, server: _HookServer, hook_file: mapping.HookFile | None, host: str, port: int
    ) -> subprocess.Popen:
        process = self._spawn(hook_file, host, port)
        with self._lock:  # The stop flag and the process change together.
            server.process = process
            stopped = self._stopping
        if stopped:
            terminate(process)  # The bind wait sees the exit, and the start fails.
        return process

    def _stop_servers(self) -> None:
        """Stop each env server, and end each start that runs."""
        with self._lock:  # One flag and one swap. After the flag, no start sets an address or adds a server.
            self._stopping = True
            servers, self._servers = self._servers, {}
        for server in servers.values():
            # An address that a start set before the flag. A start that ends after the flag stops its own process.
            if server.address.done() and server.address.exception() is None:
                server.stack.close()
            elif (process := server.process) is not None:
                terminate(process)  # The bind wait sees the exit, and the start fails.

    def _handle(self, connection: ServerConnection) -> None:
        client = _Client(self._address)
        try:
            for message in connection:
                request = protocol.decode(message)
                if request.get(protocol.CMD) == protocol.Command.CLOSE.value:
                    client.close()
                    connection.send(protocol.encode({protocol.OK: True}))
                    return
                try:
                    upstream = client.upstream(request)
                except Exception as e:  # The client gets the error as its answer, as from an env server.
                    connection.send(protocol.encode({protocol.ERROR: f'{type(e).__name__}: {e}'}))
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
                self._stop_servers()

    def shutdown(self) -> None:
        if self._server is not None:
            self._server.shutdown()
