import logging
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pos3
import pytest
from positronic_model_server import keys as server_keys
from positronic_model_server.websocket_wire import ServedUnixSocket

import pimm
import positronic.cfg.policy
import positronic.cfg.simulator
from pimm.time import EMITTED_WORLD
from positronic import geom, keys, telemetry, telemetry_keys
from positronic.cfg.eval.sim.positronic import stack_cubes
from positronic.cli.eval.run import main
from positronic.dataset.local_dataset import LocalDataset
from positronic.drivers.webxr import STATE_PATH, WebXR
from positronic.eval import keys as eval_keys
from positronic.policy import keys as policy_keys
from positronic.policy.base import PolicyEnd
from positronic.policy.executor import Executor
from positronic.policy.tests.fakes import start_policy
from positronic.teleop import command, scripted_headset
from positronic.teleop.service import Phase, TeleopService
from positronic.teleop.tests.conftest import HOLD_SEC
from positronic.teleop.tests.test_service import (
    _TELEOP_STACK,
    CAMERA_PERIOD_SEC,
    HAND,
    PAIRED_FRAGMENT,
    PAIRING_KEY,
    _buttons,
    _drive,
    _Headset,
    _in_thread,
    _is_move,
    _policy,
    _target,
    _until_phase,
)
from positronic.tests.testing_inference import free_port
from positronic.utils import package_assets_path


class _BlankRenderer:
    """A MuJoCo renderer that draws black images, so the test needs no GL."""

    def __init__(
        self, _model: object, *, height: int, width: int, max_geom: int = 10000, font_scale: object = None
    ) -> None:
        self.height, self.width = height, width

    def update_scene(self, _data: object, camera: object = None) -> None:
        pass

    def render(self, out: np.ndarray | None = None) -> np.ndarray | None:
        image = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        if out is None:
            return image
        out[:] = image
        return None

    def close(self) -> None:
        pass


@pytest.mark.timeout(120)
@pytest.mark.parametrize('params', [{}, {'image_fps': 30}], ids=['jpeg', 'jpeg-in-the-background'])
def test_a_person_completes_a_trial_on_mujoco_franka_through_a_remote_policy(
    socket_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, params: dict[str, Any]
) -> None:
    monkeypatch.setattr('positronic.simulator.mujoco.sim.mj.Renderer', _BlankRenderer)
    # A run writes the 3 MB of `uv.lock` to its metadata, which takes 2 s of CPU time.
    monkeypatch.setattr('positronic.utils.find_uv_lock', lambda _start_dir: None)
    # The spans of each processor record only at the step level.
    monkeypatch.setenv(telemetry.ENV_TELEMETRY_LEVEL, telemetry.Level.STEP.name.lower())
    ev = stack_cubes(
        mujoco_model_path=package_assets_path('assets/mujoco/franka_table.xml'),
        loaders=positronic.cfg.simulator.stack_cubes_loaders(),
        camera_fps=10,
        camera_dict={
            keys.EXTERIOR_IMAGE: 'back_view_ph',
            keys.WRIST_IMAGE: 'handcam_left_ph',
            keys.HANDCAM_RIGHT_IMAGE: 'handcam_right_ph',
        },
        instruction='Pick up the green cube.',
        timeout=60,
    )

    def teleoperate(service: TeleopService, headset: _Headset) -> None:
        # The sim loads before the first trial waits for Ready, and a loaded machine loads it slowly.
        _until_phase(service, Phase.READY_WAIT, seconds=60)
        headset.press(b=1.0)
        _until_phase(service, Phase.RUNNING)
        time.sleep(0.3)
        headset.press(a=1.0)
        # A frame that reads both the press of A and the hold of B ends the trial with no target, so wait for control.
        deadline = time.monotonic() + 30
        while not service.state().control:
            assert time.monotonic() < deadline, 'control never came on'
            time.sleep(0.005)
        headset.pose = geom.Transform3D(HAND.translation + np.array([0.0, 0.0, 0.03]), HAND.rotation)
        time.sleep(0.3)
        headset.buttons = _buttons(b=1.0)

    service = TeleopService(ServedUnixSocket(socket_path), ready_limit=60.0, silence_limit=60.0, hold_sec=HOLD_SEC)
    policy = _policy(socket_path, operator_position='BACK', cameras=[keys.EXTERIOR_IMAGE], **params)
    with service, _Headset(service) as headset, pos3.mirror(), _in_thread(teleoperate, service, headset):
        main(policy=policy, evals=[ev], output_dir=str(tmp_path))

    [episode] = LocalDataset(tmp_path)
    policy_meta = policy_keys.POLICY_META
    assert episode.static[eval_keys.ENDED_BY] == eval_keys.EndedBy.POLICY
    assert episode.static[eval_keys.POLICY_END] == PolicyEnd.COMPLETE
    assert episode.static[f'{policy_meta}.{policy_keys.TYPE}'] == 'remote'
    assert episode.static[f'{policy_meta}.{policy_keys.SERVER}.{policy_keys.TYPE}'] == 'teleop'
    effective = f'{policy_meta}.{policy_keys.SERVER}.{server_keys.EFFECTIVE_PARAMS}'
    assert episode.static[f'{effective}.operator_position'] == 'BACK'
    for name in (keys.TARGET_EE_POSE, keys.TARGET_GRIP):
        assert len(episode.signals[name].timestamps(EMITTED_WORLD)) > 0
    names = {span.name for span in telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS))}
    assert {telemetry.component_name(_TELEOP_STACK), telemetry_keys.SPAN_POLICY_INFER} <= names


def _until_served(url: str, world_runs: Future) -> None:
    while True:
        try:
            httpx.get(url).raise_for_status()
            return
        except httpx.TransportError:
            if world_runs.done():
                world_runs.result()
                raise AssertionError(f'the World stopped before anything served {url}') from None
            time.sleep(0.05)


@pytest.mark.timeout(120)
def test_the_scripted_headset_readies_moves_and_completes_each_trial_through_the_page(
    socket_path: Path, runtime: Executor, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=scripted_headset.__name__)
    port = free_port()
    page = f'http://127.0.0.1:{port}'
    webxr = WebXR(port, use_https=False, pairing_key=PAIRING_KEY)
    # A loaded machine starts the page and the scripted headset slowly, so the ready limit is long. On a loaded machine,
    # two samples can come more than 0.5 s apart. Then control goes off for the rest of the trial, so the silence limit
    # is long too.
    service = TeleopService(ServedUnixSocket(socket_path), ready_limit=30.0, silence_limit=60.0, hold_sec=HOLD_SEC)
    headset = command._Bridge(service)
    with service, pimm.World() as world, ThreadPoolExecutor(max_workers=3) as pool:
        world.connect(webxr.controller_positions, headset.controller_positions)
        world.connect(webxr.buttons, headset.buttons)
        world.connect(headset.page_state, webxr.page_state)
        # As in `serve`, the page runs in a process of its own. Its start blocks for a while on some machines.
        loops = pool.submit(world.run, [headset], [webxr])
        try:
            _until_served(page + STATE_PATH, loops)
            # The hand moves for 2 s, so a loaded machine still turns control on and plays a move in each trial. It
            # moves on half a circle, so a service that reads only its last pose still sees it move.
            trials = pool.submit(
                scripted_headset.drive, page=page + '/' + PAIRED_FRAGMENT, trials=2, trial_sec=2.0, circle_sec=4.0
            )
            ends, moves = [], []
            for _ in range(2):
                started = pool.submit(start_policy, runtime, _policy(socket_path, operator_position='BACK'))
                # A failure of the scripted headset is the cause of a run that never gets Ready, so it raises first.
                wait([trials, started], return_when=FIRST_COMPLETED)
                if trials.done():
                    trials.result()
                run = started.result()
                steps, end = _drive(run, 10.0, period_sec=CAMERA_PERIOD_SEC)
                run.close()
                ends.append(end)
                moves.append(np.array([_target(step).translation for step in steps if _is_move(step)]))
            trials.result(timeout=10)
        finally:
            world.request_stop()
            loops.result(timeout=10)
    assert ends == [PolicyEnd.COMPLETE, PolicyEnd.COMPLETE]
    for trial, targets in enumerate(moves):
        assert np.ptp(targets, axis=0).max() > 0.01, f'trial {trial} played {len(targets)} moves with no motion'
