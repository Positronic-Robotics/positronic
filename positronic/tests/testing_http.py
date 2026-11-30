"""A local HTTP server for tests."""

import socketserver
from collections.abc import Callable
from http.server import ThreadingHTTPServer
from typing import Any


class LoopbackHTTPServer(ThreadingHTTPServer):
    """A ``ThreadingHTTPServer`` on a free port of 127.0.0.1 that makes no name lookup.

    ``HTTPServer.server_bind`` looks up the name of its host to set ``server_name``. That lookup takes 35 s on a macOS
    CI runner, and no handler of these tests reads the name.
    """

    def __init__(self, handler: Callable[[Any, Any, Any], socketserver.BaseRequestHandler]):
        super().__init__(('127.0.0.1', 0), handler)

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)
