import socket
import time
import types

import httpx

from positronic import utils
from positronic.drivers.webxr import Frontend, WebXR
from positronic.tests.testing_inference import free_port

t = time.monotonic()
name = socket.gethostname()
print('gethostname', name, round(time.monotonic() - t, 2))
for host in (name, 'localhost'):
    t = time.monotonic()
    try:
        print('gethostbyname', host, socket.gethostbyname(host), round(time.monotonic() - t, 2))
    except OSError as error:
        print('gethostbyname', host, error, round(time.monotonic() - t, 2))
t = time.monotonic()
print('resolve_host_ip', utils.resolve_host_ip(), round(time.monotonic() - t, 2))
t = time.monotonic()
print('interface_ipv4_addresses', utils.interface_ipv4_addresses(), round(time.monotonic() - t, 2))

for _ in range(2):
    webxr = WebXR(port=free_port(), frontend=Frontend.HEADSET, use_https=False, pairing_key='pairkey2')
    stop = types.SimpleNamespace(value=False)
    t = time.monotonic()
    run = webxr.run(stop, None)
    next(run)
    print('start', round(time.monotonic() - t, 2))
    t = time.monotonic()
    while True:
        try:
            httpx.get(f'http://127.0.0.1:{webxr.port}/core.js', timeout=1.0, verify=False)
            break
        except httpx.TransportError:
            time.sleep(0.05)
    print('answer', round(time.monotonic() - t, 2))
    t = time.monotonic()
    stop.value = True
    list(run)
    print('stop', round(time.monotonic() - t, 2))
