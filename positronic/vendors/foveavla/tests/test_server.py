import configuronic as cfn
import numpy as np
import pytest
from positronic_model_server import keys as offboard_keys
from positronic_model_server.protocol import ProtocolVersion

from positronic import keys
from positronic.policy.base import Step
from positronic.policy.codecs import ACTION
from positronic.policy.executor import Executor, InferenceCharge
from positronic.policy.needs import stated_needs
from positronic.policy.remote import declared_stack
from positronic.policy.tests.fakes import DueAnswer
from positronic.vendors import foveavla
from positronic.vendors.foveavla import Stage, codecs, server
from positronic.vendors.foveavla.tests.test_model import FakeFoveaVLA, FakeServer, box


@pytest.mark.parametrize('name', sorted(server.COMMANDS))
def test_each_command_builds_a_deployment_that_asks_for_the_right_view_and_the_camera_meta(name: str):
    command = server.COMMANDS[name]
    assert isinstance(command, cfn.Config)
    deployment = command.kwargs['pipeline'].instantiate()

    deployment.local.to_spec()
    needs = stated_needs(deployment.meta()).observations
    right_view = keys.camera_output(keys.EXTERIOR_IMAGE, keys.RIGHT_VIEW)
    assert {right_view, keys.camera_meta_of(keys.EXTERIOR_IMAGE)} <= set(needs)


@pytest.fixture
def warmed(monkeypatch: pytest.MonkeyPatch) -> FakeFoveaVLA:
    """The connection that the model used while the server loaded it."""
    fake = FakeServer(*[box(0.4, 0.4, 0.5, 0.5)] * 8)
    monkeypatch.setattr(server.FoveaVLAServer, 'start', lambda self: None)
    monkeypatch.setattr(server.FoveaVLAServer, 'dial', lambda self: fake.dial())
    server.foveavla_model.instantiate().close()
    [connection] = fake.connections
    return connection


def test_the_server_warms_the_model_up_with_both_views_of_a_stereo_camera(warmed: FakeFoveaVLA):
    width, height = foveavla.STEREO_SIZE
    assert {request[foveavla.RIGHT_RGB].shape for request in warmed.requests} == {(height, width, 3)}


def test_the_model_is_ready_only_after_foveavla_answered_a_future_box(warmed: FakeFoveaVLA):
    assert Stage.FUTURE_BOX in warmed.read


@pytest.mark.parametrize('version', [ProtocolVersion.V2, ProtocolVersion.V3])
def test_the_rig_sends_only_the_observations_that_foveavla_reads(rig_obs: dict, version: ProtocolVersion):
    deployment = server.pipeline.instantiate()
    stack = declared_stack({offboard_keys.LOCAL_STACK: deployment.local.to_spec()}, version)
    unused = {
        keys.EXTERIOR_IMAGE_2: rig_obs[keys.EXTERIOR_IMAGE],
        keys.WRIST_IMAGE: rig_obs[keys.EXTERIOR_IMAGE],
        keys.EE_POSE: np.zeros(7),
    }
    sent = []
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)
    run = runtime.start(stack, lambda obs: sent.append(dict(obs)) or [{ACTION: np.zeros(8)}])
    try:
        run.send({**rig_obs, **unused})
        runtime.wait(timeout_sec=5)
    finally:
        run.close()
        runtime.close()

    assert len(sent) == 1 and not set(unused) & set(sent[0])
    assert set(stated_needs(deployment.meta()).observations) <= set(sent[0])
    codecs.droid.instantiate().encode(sent[0])


def test_the_rig_plays_8_of_the_16_steps_at_15_hz_before_it_asks_again(rig_obs: dict, monkeypatch: pytest.MonkeyPatch):
    now, calls, played = [0], [], []
    runtime = Executor(lambda: now[0], simulated=True, charge=InferenceCharge.NONE)
    monkeypatch.setattr(runtime, 'submit', lambda function, obs: DueAnswer(runtime, function(obs), now[0]))

    def infer(obs: dict) -> list[dict]:
        calls.append(now[0])
        return [{'step': index} for index in range(16)]

    run = runtime.start(server.pipeline.instantiate().local, infer)
    try:
        while len(calls) < 2 and len(played) <= 16:
            step = run.send(rig_obs)
            assert isinstance(step, Step)
            played += [(now[0], step.commands['step'])] if step.commands else []
            now[0] = max(now[0], step.resume_at_ns)
    finally:
        run.close()
        runtime.close()
    assert played == [(round(index * 1e9 / 15), index) for index in range(8)]
