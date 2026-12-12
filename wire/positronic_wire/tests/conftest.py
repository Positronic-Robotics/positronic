import socket
import threading
from collections.abc import Callable, Mapping

import pytest


def _relay(source: socket.socket, sink: socket.socket) -> None:
    try:
        while data := source.recv(65536):
            sink.sendall(data)
    except OSError:
        pass  # either end closed mid-relay
    finally:
        try:
            sink.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def _tunnel(conn: socket.socket, names: Mapping[str, str], asked: list[str]) -> None:
    """Answers one CONNECT on ``conn``: a 200 and a tunnel to a host that ``names`` resolves, else a 502."""
    with conn:
        head = b''
        while b'\r\n\r\n' not in head:
            if not (chunk := conn.recv(4096)):
                return
            head += chunk
        target = head.split(b' ')[1].decode()
        asked.append(target)
        name, _, port = target.rpartition(':')
        if (address := names.get(name)) is None:
            conn.sendall(b'HTTP/1.1 502 Bad Gateway\r\ncontent-length: 0\r\n\r\n')
            return
        with socket.create_connection((address, int(port))) as upstream:
            conn.sendall(b'HTTP/1.1 200 Connection established\r\n\r\n')
            back = threading.Thread(target=_relay, args=(upstream, conn), daemon=True)
            back.start()
            _relay(conn, upstream)
            back.join()


def _served_proxy(names: Mapping[str, str], asked: list[str]) -> str:
    """The URL of a loopback HTTP proxy that tunnels to each host name of ``names`` at the address it maps to."""
    listener = socket.socket()
    listener.bind(('127.0.0.1', 0))
    listener.listen()

    def accept_each() -> None:
        while True:
            conn, _ = listener.accept()
            threading.Thread(target=_tunnel, args=(conn, names, asked), daemon=True).start()

    threading.Thread(target=accept_each, daemon=True).start()
    host, port = listener.getsockname()
    return f'http://{host}:{port}'


# Each variable that names a proxy or exempts a host from one. `websockets` reads them through `urllib.request`.
_PROXY_VARIABLES = ('ws_proxy', 'wss_proxy', 'socks_proxy', 'http_proxy', 'https_proxy', 'all_proxy', 'no_proxy')


@pytest.fixture
def proxy_named_in(monkeypatch) -> Callable[[str, Mapping[str, str]], list[str]]:
    """Starts a proxy that resolves the host names of a mapping, as a proxy on a private network does, and names it in
    one environment variable. Returns the targets of the CONNECTs it got, in order."""
    for variable in _PROXY_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
        monkeypatch.delenv(variable.upper(), raising=False)

    def start(variable: str, names: Mapping[str, str]) -> list[str]:
        asked: list[str] = []
        monkeypatch.setenv(variable, _served_proxy(names, asked))
        return asked

    return start
