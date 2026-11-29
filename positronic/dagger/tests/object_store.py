"""A stub of S3 over HTTP, for presigned URLs and for boto3: PUT, HEAD, GET of an object or of a range of it, and the
list of the objects under a prefix. It keeps each object in ``objects`` by ``<bucket>/<key>``, and it does not check
signatures."""

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit
from xml.sax.saxutils import escape

_NO_SUCH_KEY = b'<?xml version="1.0" encoding="UTF-8"?><Error><Code>NoSuchKey</Code></Error>'


class _Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    objects: dict[str, bytes]

    def log_message(self, format, *args):
        pass

    def _send(self, status: int, body: bytes, *, head: bool = False) -> None:
        self.send_response(status)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def _name(self) -> str:
        return unquote(urlsplit(self.path).path).lstrip('/')

    def do_PUT(self):
        if 'Content-Length' not in self.headers:
            self._send(411, b'')
            return
        self.objects[self._name()] = self.rfile.read(int(self.headers['Content-Length']))
        self._send(200, b'')

    def do_HEAD(self):
        body = self.objects.get(self._name())
        self.send_response(404 if body is None else 200)
        self.send_header('Content-Length', str(0 if body is None else len(body)))
        self.end_headers()

    def do_GET(self):
        query = parse_qs(urlsplit(self.path).query)
        if query.get('list-type') == ['2']:
            self._list(self._name(), query.get('prefix', [''])[0])
            return
        body = self.objects.get(self._name())
        if body is None:
            self._send(404, _NO_SUCH_KEY)
        elif self.headers.get('Range'):
            first, _, last = self.headers['Range'].removeprefix('bytes=').partition('-')
            self._send(206, body[int(first) : int(last) + 1])
        else:
            self._send(200, body)

    def _list(self, bucket: str, prefix: str) -> None:
        keys = sorted(name.removeprefix(f'{bucket}/') for name in self.objects if name.startswith(f'{bucket}/{prefix}'))
        contents = ''.join(f'<Contents><Key>{escape(key)}</Key><Size>0</Size></Contents>' for key in keys)
        self._send(
            200,
            (
                '<?xml version="1.0" encoding="UTF-8"?><ListBucketResult>'
                f'<Name>{escape(bucket)}</Name><Prefix>{escape(prefix)}</Prefix><KeyCount>{len(keys)}</KeyCount>'
                f'<MaxKeys>1000</MaxKeys><IsTruncated>false</IsTruncated>{contents}</ListBucketResult>'
            ).encode(),
        )


@contextmanager
def serve() -> Iterator[tuple[str, dict[str, bytes]]]:
    """Serve a stub of S3 for the context. The value is its endpoint URL and its objects."""
    objects: dict[str, bytes] = {}
    server = ThreadingHTTPServer(('127.0.0.1', 0), type('Handler', (_Handler,), {'objects': objects}))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_address[1]}', objects
    finally:
        server.shutdown()
        server.server_close()
