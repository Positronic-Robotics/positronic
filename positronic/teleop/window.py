"""The window of the teleop service on the station screen: a page that a browser on the station shows.

It tells the station that a trial is human, shows the lines of the view, takes Cancel, and shows the cameras of the run.
It also tells each stereo feed of the run (`StereoFeed`) whether the service asks for its pairs, and takes the pairs, on
a websocket. Ready comes from the headset, the phone, the pedal, or the keys of the window (`ControlSample`,
`TeleopService.press_clutch_key`).
"""

import asyncio
import threading
import time
from pathlib import Path
from typing import Annotated
from urllib.parse import urlparse

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, NonNegativeInt
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.status import WS_1008_POLICY_VIOLATION

from .controls import Control, ControlSample
from .protocol import TeleopInput
from .service import Badge, NoLeaderTrial, NotWaiting, Phase, TeleopService
from .stereo import STEREO_PATH, StereoMeta, StereoSwitch

STATIC_DIR = Path(__file__).resolve().parent / 'static'
_HOST = '127.0.0.1'
# How often the window reads whether the service asks a stereo feed for its pairs
STEREO_SWITCH_POLL_SEC = 0.05


class WindowStatus(BaseModel):
    phase: Phase
    button_view: NonNegativeInt
    task: str
    control: bool
    cameras: list[str]
    tracked: bool
    # Whether leader arms drive the arms, so the space key is the clutch
    clutch_key: bool
    # The time until the key clutch holds, 0 while it holds, or None while it is off
    clutch_in: float | None
    # Whether the keys of the window give the controls of the trial (`ControlSample`)
    keys: bool
    needs_window_prompt: bool
    # The lines of the headset view with no task: what to press, and the state of each arm
    lines: list[str]


def _decoded_rgb(jpeg: bytes) -> np.ndarray:
    """The RGB image of ``jpeg``. Raise ``ValueError`` for bytes that are no JPEG image."""
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('a stereo feed sent a message that is no JPEG image')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


async def _switch_stereo_feed(service: TeleopService, websocket: WebSocket, camera: str) -> None:
    """Send the feed of ``camera`` a `StereoSwitch` now and at each change of the ask of ``service``, until the feed
    closes."""
    sent: bool | None = None
    while True:
        if (on := service.asks_for_stereo(camera)) != sent:
            try:
                await websocket.send_text(StereoSwitch(on=on).model_dump_json())
            except WebSocketDisconnect:
                return  # A closed feed needs no switch.
            sent = on
        await asyncio.sleep(STEREO_SWITCH_POLL_SEC)


def _add_control_route(app: FastAPI, service: TeleopService, keys: bool) -> None:
    """The window confirms a prompt for a pedal or phone, or sends it with each key press."""
    if not keys:

        @app.post('/status')
        async def report_prompt(button_view: NonNegativeInt, visible: bool = True) -> None:
            service.report_window_prompt(button_view, visible=visible)

        return

    @app.post('/keys')
    async def take_keys(
        down: frozenset[Control],
        presses: dict[Control, NonNegativeInt],
        press_views: dict[Control, NonNegativeInt | None],
        held_ms: dict[Control, NonNegativeInt],
    ) -> None:
        views = {control: press_views.get(control) for control in Control}
        service.take_controls(ControlSample(down, presses, press_views=views, held_ms=held_ms))


def window_app(service: TeleopService, keys: bool = False) -> FastAPI:
    """The app of the window. With ``keys``, the keys of the window give the controls of the service."""
    app = FastAPI()
    # The window binds the loopback address. A page under another name, which a DNS rebind can point at it, gets no
    # answer, so the origin check below compares against a host that it can trust.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[_HOST, 'localhost'])

    @app.middleware('http')
    async def refuse_foreign_origins(request: Request, call_next):
        """A page on another site cannot cancel a trial. A browser sends ``Origin`` with each cross-site
        POST, and a client that sends none passes."""
        origin = request.headers.get('origin')
        if request.method != 'GET' and origin is not None and urlparse(origin).netloc != request.url.netloc:
            return await http_exception_handler(request, HTTPException(403, 'cross-origin request refused'))
        return await call_next(request)

    @app.exception_handler(NotWaiting)
    @app.exception_handler(NoLeaderTrial)
    async def conflict(request: Request, exc: NotWaiting | NoLeaderTrial):
        return await http_exception_handler(request, HTTPException(409, str(exc)))

    def status() -> WindowStatus:
        state, text = service.text_snapshot(task=False)
        leaders = state.teleop_input is TeleopInput.LEADERS
        return WindowStatus(
            phase=state.phase,
            button_view=state.button_view,
            task=state.task,
            control=state.control,
            cameras=list(state.cameras),
            tracked=state.tracked,
            clutch_key=leaders and not state.waiting_for_robot,
            clutch_in=state.key_clutch_in,
            keys=keys and leaders,
            needs_window_prompt=state.needs_window_prompt,
            lines=[line.text if isinstance(line, Badge) else line for line in text.lines],
        )

    @app.get('/')
    async def page():
        return FileResponse(STATIC_DIR / 'window.html')

    @app.get('/window-keys.js')
    async def keys_module():
        return FileResponse(STATIC_DIR / 'window-keys.js', media_type='text/javascript')

    @app.get('/status')
    async def get_status() -> WindowStatus:
        return status()

    @app.post('/cancel')
    async def cancel(button_view: NonNegativeInt) -> WindowStatus:
        service.cancel_ready_wait(button_view)
        return status()

    @app.post('/clutch')
    async def clutch(button_view: NonNegativeInt, repeated: bool) -> WindowStatus:
        service.press_clutch_key(button_view, repeated=repeated)
        return status()

    _add_control_route(app, service, keys)

    @app.get('/camera/{name}.jpg')
    async def camera(name: str) -> Response:
        try:
            image = service.camera_image(name)
        except KeyError:
            raise HTTPException(404, f'the run sends no camera {name}') from None
        encoded, jpeg = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        assert encoded, 'OpenCV encodes an RGB image as JPEG'
        return Response(jpeg.tobytes(), media_type='image/jpeg', headers={'cache-control': 'no-store'})

    @app.websocket(STEREO_PATH)
    async def stereo(websocket: WebSocket, meta: Annotated[StereoMeta, Query()]) -> None:
        """Tell the feed of ``meta.camera`` whether the service asks for its pairs, and take each message, a JPEG of a
        stereo pair, until the feed closes."""
        # A page in a browser of this host sends `Origin`, and `StereoFeed` sends none. So only a process of this host
        # feeds pairs.
        if websocket.headers.get('origin') is not None:
            await websocket.close(WS_1008_POLICY_VIOLATION, 'a page cannot feed stereo pairs')
            return
        await websocket.accept()
        switching = asyncio.create_task(_switch_stereo_feed(service, websocket, meta.camera))
        try:
            async for jpeg in websocket.iter_bytes():
                pair = await run_in_threadpool(_decoded_rgb, jpeg)
                service.take_stereo(meta.camera, pair, meta.hfov_deg)
        finally:
            switching.cancel()

    return app


class Window:
    """Serve ``app`` on ``127.0.0.1:port`` while the context is open. A station browser opens ``url``."""

    START_TIMEOUT_SEC = 10.0

    def __init__(self, app: FastAPI, port: int):
        self.url = f'http://{_HOST}:{port}/'
        self._server = uvicorn.Server(uvicorn.Config(app, host=_HOST, port=port, log_level='warning'))
        self._thread = threading.Thread(target=self._server.run, name='teleop-window', daemon=True)

    def __enter__(self) -> 'Window':
        self._thread.start()
        deadline = time.monotonic() + self.START_TIMEOUT_SEC
        while not self._server.started:
            if not self._thread.is_alive():
                raise RuntimeError(f'the teleop window could not serve on {self.url}: the log above names the cause')
            if time.monotonic() > deadline:
                raise TimeoutError(f'the teleop window did not start on {self.url}')
            time.sleep(0.01)
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10)
