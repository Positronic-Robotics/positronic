import os
import xml.etree.ElementTree as ET
from dataclasses import replace
from functools import partial
from typing import Any

import mujoco as mj
import numpy as np
import pos3
import pytest
import tqdm

import pimm
import positronic.cfg.simulator
from pimm.time import EMITTED_WORLD
from positronic import keys, telemetry, telemetry_keys
from positronic.cfg.eval import number_trials
from positronic.cfg.eval.sim.positronic import stack_cubes
from positronic.cli.eval.run import main
from positronic.dataset.local_dataset import LocalDataset
from positronic.dataset.serializers import Serializers
from positronic.drivers.roboarm import command as roboarm_command
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.ik import _prepare_spec
from positronic.drivers.roboarm.models import EE_LINK, FLANGE_LINK, GRIPPER_SITE, bundled_panda_model, parse_ee_frames
from positronic.eval import ROBOT_STATIC_META, Command, Embodiment, Eval, Observation, Task
from positronic.eval import keys as eval_keys
from positronic.policy.tests.test_harness import RIG_FRAMES, FramedPolicy, RemoteStubPolicy, StubPolicy
from positronic.simulator.env_server import telemetry as env_telemetry
from positronic.simulator.mujoco.sim import SCENE_XML, SIM_STATE_INTEGRATION, MujocoSim
from positronic.simulator.mujoco.transforms import AddBox, SetBodyPosition
from positronic.utils import package_assets_path


# This integration test exercises the unified `main` end-to-end on the sim embodiment.
@pytest.mark.timeout(30.0)
def test_sim_emits_commands_and_records_dataset(tmp_path, monkeypatch):  # noqa: C901
    class DummyTqdm:
        def __init__(self, *args, **kwargs):
            self.n = 0.0

        def refresh(self):
            pass

        def close(self):
            pass

        def update(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr(tqdm, 'tqdm', lambda *args, **kwargs: DummyTqdm(*args, **kwargs))
    monkeypatch.setenv('MUJOCO_GL', 'egl')

    class FakeRenderer:
        def __init__(self, _model, *, height, width, max_geom=10000, font_scale=None):
            self.height = height
            self.width = width

        def update_scene(self, _data, camera=None):
            pass

        def render(self, out=None):
            if out is not None:
                out[:] = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                return None
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)

        def close(self):
            pass

    monkeypatch.setattr('positronic.simulator.mujoco.sim.mj.Renderer', FakeRenderer)

    # The policy states the site the sim reports its poses at, so it reads the pose and commands the arm in poses.
    policy = FramedPolicy(RIG_FRAMES)

    camera_dict = {keys.WRIST_IMAGE: 'handcam_left_ph'}

    with pos3.mirror():
        ev = stack_cubes(
            mujoco_model_path='positronic/assets/mujoco/franka_table.xml',
            loaders=positronic.cfg.simulator.stack_cubes_loaders(),
            camera_fps=10,
            camera_dict=camera_dict,
            instruction='integration-test',
            timeout=0.4,
        )
        task = next(iter(ev.tasks()))
        trials = number_trials([(task, {eval_keys.SEED: 100 + i}) for i in range(2)])
        main(policy=policy, evals=[replace(ev, tasks=partial(iter, trials))], output_dir=str(tmp_path))

    ds = LocalDataset(tmp_path)
    # Two trials: the driver walks the plan, each trial ending at the task's timeout.
    assert len(ds) == 2

    episode = ds[0]
    assert episode.static[eval_keys.TERMINATED] is False
    assert episode.static[eval_keys.TRIAL_INDEX] == 0
    assert episode.static[eval_keys.SEED] == 100
    assert episode.static[eval_keys.UNIVERSE] == 'sim'
    assert episode.static[eval_keys.EMBODIMENT] == 'mujoco.franka'
    assert episode.static[eval_keys.TIMEOUT] == 0.4
    # The post-loader scene description rides robot_meta into static: with eval.seed it makes
    # the episode self-contained for downstream scoring and faithful replay.
    assert episode.static[SCENE_XML].startswith('<mujoco')
    recorded_frames = parse_ee_frames(episode.static[roboarm_keys.EE_FRAMES])
    assert {name: frame.site for name, frame in recorded_frames.items()} == dict.fromkeys(
        (keys.EE_POSE, keys.TARGET_EE_POSE), GRIPPER_SITE
    )
    signals = episode.signals
    assert keys.TARGET_EE_POSE in signals
    assert 'target_grip' in signals
    assert keys.WRIST_IMAGE in signals
    # Privileged ground truth: the full sim state is recorded as a time-series signal.
    assert SIM_STATE_INTEGRATION in signals

    camera_samples = list(signals[keys.WRIST_IMAGE])
    assert camera_samples, 'Camera signal for handcam_left is empty'
    first_image, _ = camera_samples[0]
    assert isinstance(first_image, np.ndarray)

    # Each episode opens on its own scene (seeds 100 and 101), so its first sim-state sample is
    # bit-reproducible from a fresh reset on the same seed. A stale step from the prior trial's run loop
    # bleeding in would record a post-step state instead.
    # TODO: the reference is a bare reset because no config asks for a starting arm pose. A task that sets
    # ``ARM`` in ``prepare_args`` moves the arm before the episode opens, and the reference needs the
    # same move.
    for i, seed in enumerate((100, 101)):
        reference = MujocoSim(
            'positronic/assets/mujoco/franka_table.xml', positronic.cfg.simulator.stack_cubes_loaders()
        )
        reference.reset(seed=seed)
        first_state, _ = list(ds[i].signals[SIM_STATE_INTEGRATION])[0]
        np.testing.assert_allclose(first_state, reference.save_state()['mjSTATE_INTEGRATION'], rtol=1e-6)

    pose_signal = signals[keys.TARGET_EE_POSE]
    pose_samples = list(pose_signal)
    assert pose_samples, f'{keys.TARGET_EE_POSE} signal is empty'
    first_pose, _first_pose_ts = pose_samples[0]
    np.testing.assert_allclose(first_pose[:3], np.array([0.4, 0.5, 0.6], dtype=np.float32))
    np.testing.assert_allclose(first_pose[3:], np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert np.all(np.diff([ts[EMITTED_WORLD] for _, ts in pose_samples]) > 0) or len(pose_samples) == 1

    grip_signal = signals['target_grip']
    grip_samples = list(grip_signal)
    assert grip_samples, 'target_grip signal is empty'
    grip_values = [value for value, _ts in grip_samples]
    # Nothing but the policy commands this channel, so the stream starts with its first commanded grip
    # (0.33) — consistent with ``robot_command.pose`` above.
    assert grip_values[0] == pytest.approx(0.33, rel=1e-2, abs=1e-2)
    assert np.all(np.diff([ts[EMITTED_WORLD] for _, ts in grip_samples]) > 0) or len(grip_samples) == 1

    assert policy.observations, 'Policy did not receive any observations'
    last_obs = policy.observations[-1]
    assert isinstance(last_obs[keys.WRIST_IMAGE], np.ndarray)
    assert keys.EE_POSE in last_obs
    assert last_obs[keys.TASK] == 'integration-test'
    assert last_obs[keys.DESCRIPTOR] == 'mujoco.franka'


class _CountdownProducer(pimm.ControlSystem):
    """A local deterministic producer standing in for the simulator, so the harness+recorder control loop
    is exercised end to end without MuJoCo. Obs encodes the env step count — ``reset`` is step 0, each step
    adds 1 — so a recorded episode's first ``value`` sample says how far past the reset the episode opened.
    ``done`` fires after ``done_after`` steps (``None`` → never). The producer is the eval's sole
    time-master: it sleeps one ``control_dt`` every turn and free-runs — it advances each tick regardless of
    the commands the policy emits.
    """

    def __init__(self, done_after: int | None = None, control_dt: float = 0.01):
        self._done_after = done_after
        self._control_dt = control_dt
        self._steps = 0
        self._active = False
        self.observations = pimm.EmitterDict(self)
        self.commands = pimm.ReceiverDict(self)
        self.robot_meta = pimm.ControlSystemEmitter(self)
        self.instruction = pimm.ControlSystemEmitter[str](self)
        self.done = pimm.ControlSystemEmitter(self)
        self.env_reset = pimm.calls.ControlSystemHandler[Any, None](self)

    def _emit_obs(self) -> None:
        self.observations['value'].emit(np.full(7, self._steps, dtype=np.float64))

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock):
        while not should_stop.value:
            yield pimm.Sleep(self._control_dt)
            if (call := next(self.env_reset.incoming(), None)) is not None:
                self._steps, self._active = 0, True
                self.robot_meta.emit({})
                self.instruction.emit('count from reset')
                self._emit_obs()  # step 0, published with the answer the trial opens on
                self.done.emit({})
                call.set_result(None)
            elif self._active:
                self._steps += 1
                self._emit_obs()
                if self._done_after is not None and self._steps >= self._done_after:
                    self.done.emit({eval_keys.SUCCESS: True})
                    self._active = False


def _countdown_eval(producer: _CountdownProducer, timeout: float) -> Eval:
    embodiment = Embodiment(
        descriptor='test.countdown',
        observations={'value': Observation(producer.observations['value'], None)},
        commands={
            keys.ROBOT_COMMAND: Command(producer.commands[keys.ROBOT_COMMAND], Serializers.robot_command),
            keys.TARGET_GRIP: Command(producer.commands[keys.TARGET_GRIP], None),
        },
        prepare_handlers={eval_keys.SCENE: producer.env_reset},
        static_meta=dict(ROBOT_STATIC_META),
        meta_source=producer.robot_meta,
        control_systems=(producer,),
        simulated=True,
    )
    plan = [Task(instruction='count', timeout_sec=timeout)]
    return Eval(embodiment, partial(iter, plan), done=producer.done)


@pytest.mark.timeout(30.0)
def test_every_trial_records_from_its_own_reset(tmp_path):
    """[harness + recorder + sim] with no MuJoCo: every recorded episode's first ``value`` sample is its own
    post-reset scene (all-zeros), trials after the first included. The small ``control_dt`` wakes the
    producer quickly between trials, so a stray step from the previous trial would show up as a non-zero
    first sample."""
    producer = _CountdownProducer(control_dt=0.01)
    ev = _countdown_eval(producer, timeout=0.35)
    task = next(iter(ev.tasks()))
    trials = number_trials([(task, {eval_keys.SEED: i}) for i in range(2)])
    with pos3.mirror():
        main(
            policy=StubPolicy(command=roboarm_command.JointPosition(np.zeros(7)), target_grip=0.0),
            evals=[replace(ev, tasks=partial(iter, trials), instruction=producer.instruction)],
            # the degenerate obs is not Franka-shaped, so run the policy unwrapped
            output_dir=str(tmp_path),
        )

    ds = LocalDataset(tmp_path)
    assert len(ds) == 2
    for i in range(2):
        first_value, _ts = ds[i].signals['value'][0]
        np.testing.assert_array_equal(first_value, np.zeros(7))
        assert [text for text, _ in ds[i].signals[eval_keys.INSTRUCTION]] == ['count from reset']


@pytest.mark.timeout(30.0)
def test_an_untimed_sweep_writes_the_harness_sidecar_under_the_output_dir(tmp_path):
    """[harness + recorder + sim] with no ``--timing``: a run that records episodes records its spans too,
    under the directory `pos3.sync` mirrors. Nothing on the box asked for it — `prepare_output_dir` points
    the sidecar at the run, so every binary that resolves its output dir there uploads the spans with the
    episodes. ``--timing`` adds the pass span and the machine-load stream on top."""
    ev = _countdown_eval(_CountdownProducer(control_dt=0.01), timeout=0.2)
    task = next(iter(ev.tasks()))
    with pos3.mirror():
        main(
            policy=RemoteStubPolicy(command=roboarm_command.JointPosition(np.zeros(7)), target_grip=0.0),
            evals=[replace(ev, tasks=partial(iter, number_trials([(task, {})])))],
            output_dir=str(tmp_path),
        )

    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    names = {rec.name for rec in spans}
    assert telemetry_keys.SPAN_EPISODE in names
    assert telemetry_keys.SPAN_POLICY_INFER in names
    # The pass span and the machine-load stream stay `--timing`'s: this is the harness sidecar alone.
    assert telemetry_keys.SPAN_EVAL_PASS not in names
    assert not telemetry.stats_path(tmp_path, telemetry_keys.HARNESS_PROCESS).exists()


@pytest.mark.timeout(30.0)
def test_timing_writes_telemetry_sidecars(tmp_path, monkeypatch):
    """[harness + recorder + sim] under ``--timing``: the sweep writes the harness telemetry sidecars, the
    span taxonomy nests (episode under pass; reset, policy.infer and the recorder's record.io under episode),
    and the machine-load stats stream records at least one sample. record.io parenting proves the episode span
    stays in flight while the recorder commits STOP."""
    # A run restores these, so absence afterwards is only an assertion while they start absent.
    monkeypatch.delenv(env_telemetry.ENV_TELEMETRY_DIR, raising=False)
    monkeypatch.delenv(env_telemetry.ENV_RUN_ID, raising=False)
    ev = _countdown_eval(_CountdownProducer(control_dt=0.01), timeout=0.2)
    task = next(iter(ev.tasks()))
    trials = number_trials([(task, {}), (task, {})])
    with pos3.mirror():
        main(
            policy=RemoteStubPolicy(command=roboarm_command.JointPosition(np.zeros(7)), target_grip=0.0),
            evals=[replace(ev, tasks=partial(iter, trials))],
            output_dir=str(tmp_path),
            timing=True,
        )

    # Neither outlives the run: both are set inside a `scoped_env_var`.
    assert env_telemetry.ENV_RUN_ID not in os.environ
    assert env_telemetry.ENV_TELEMETRY_DIR not in os.environ

    spans = list(telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    assert {rec.process for rec in spans} == {telemetry_keys.HARNESS_PROCESS}
    by_name: dict[str, list] = {}
    for rec in spans:
        by_name.setdefault(rec.name, []).append(rec)

    assert len(by_name[telemetry_keys.SPAN_EVAL_PASS]) == 1
    assert len(by_name[telemetry_keys.SPAN_EPISODE]) == 2  # one per trial
    assert (
        by_name[telemetry_keys.SPAN_RESET]
        and by_name[telemetry_keys.SPAN_RECORD_IO]
        and by_name[telemetry_keys.SPAN_POLICY_INFER]
    )

    pass_id = by_name[telemetry_keys.SPAN_EVAL_PASS][0].span_id
    episode_ids = {episode.span_id for episode in by_name[telemetry_keys.SPAN_EPISODE]}
    assert all(episode.parent_id == pass_id for episode in by_name[telemetry_keys.SPAN_EPISODE])
    # The phase spans all parent to some episode — record.io most of all, since it is committed by a
    # different control system after the harness emits STOP.
    by_id = {rec.span_id: rec for rec in spans}
    for name in (telemetry_keys.SPAN_RESET, telemetry_keys.SPAN_RECORD_IO, telemetry_keys.SPAN_POLICY_INFER):
        for rec in by_name[name]:
            parent_id = rec.parent_id
            while parent_id not in episode_ids:
                assert parent_id in by_id, f'{name} has no episode ancestor'
                parent_id = by_id[parent_id].parent_id

    stats = list(telemetry.read_stats(telemetry.stats_path(tmp_path, telemetry_keys.HARNESS_PROCESS)))
    assert len(stats) >= 1
    assert all(telemetry.STAT_T_NS in sample and telemetry.STAT_GPUS in sample for sample in stats)


@pytest.mark.timeout(30.0)
def test_countdown_terminates_on_done_records_payload(tmp_path):
    """[harness + recorder + sim] with no MuJoCo: a trial ends early when the producer's ``done`` fires,
    recording ``eval.terminated`` True and the delivered payload into the episode's static data."""
    ev = _countdown_eval(_CountdownProducer(done_after=4), timeout=15.0)
    trial = number_trials([(next(iter(ev.tasks())), {eval_keys.SEED: 100})])[0]
    with pos3.mirror():
        main(
            policy=StubPolicy(command=roboarm_command.JointPosition(np.zeros(7)), target_grip=0.0),
            evals=[replace(ev, tasks=partial(iter, [trial]))],
            output_dir=str(tmp_path),
        )

    ds = LocalDataset(tmp_path)
    assert len(ds) == 1
    episode = ds[0]
    assert episode.static[eval_keys.TERMINATED] is True
    assert episode.static[eval_keys.SUCCESS] is True  # the delivered ``done`` payload lands in static data
    assert episode.static[eval_keys.EMBODIMENT] == 'test.countdown'
    # The terminal frame (the step where ``done`` fired) is recorded, not dropped by STOP closing the writer.
    values = [v for v, _ in episode.signals['value']]
    assert values[-1][0] == 4.0


@pytest.mark.timeout(30.0)
def test_sim_reset_seed_reproduces_scene():
    """Same seed → identical post-reset scene, state- and model-level; different seed → a different scene.

    The fixed (non-freejointed) marker box randomizes at the model level, so it only
    re-randomizes because reset rebuilds the model wholesale.
    """
    loaders = [
        *positronic.cfg.simulator.stack_cubes_loaders(),
        AddBox(name='marker', size=[0.01, 0.01, 0.01], pos=[0.0, 0.0, 0.05]),
        SetBodyPosition(body_name='marker_body', random_position=[[0.9, 0.5, 0.05], [1.0, 0.6, 0.05]]),
    ]
    sim = MujocoSim('positronic/assets/mujoco/franka_table.xml', loaders)
    sim.reset(seed=123)
    first = sim.save_state()
    first_xml = sim.scene_xml
    first_marker = sim.model.body('marker_body').pos.copy()
    sim.reset(seed=99)
    second = sim.save_state()
    second_marker = sim.model.body('marker_body').pos.copy()
    sim.reset(seed=123)
    third = sim.save_state()

    for name, array in first.items():
        np.testing.assert_array_equal(third[name], array)
    assert sim.scene_xml == first_xml
    np.testing.assert_array_equal(sim.model.body('marker_body').pos, first_marker)
    assert any(not np.array_equal(second[name], array) for name, array in first.items())
    assert not np.array_equal(second_marker, first_marker)

    # A fresh sim (its own random draw) restores the recorded scene wholesale: load_state
    # rebuilds the model from scene_xml, so model-level randomization replays faithfully.
    # Model fields pass through XML text, so they round-trip to float-printing precision;
    # the state arrays are set verbatim and stay exact.
    replayed = MujocoSim('positronic/assets/mujoco/franka_table.xml', loaders)
    replayed.load_state({**third, SCENE_XML: first_xml}, reset_time=False)
    np.testing.assert_allclose(replayed.model.body('marker_body').pos, first_marker, rtol=1e-6)
    for name, array in replayed.save_state().items():
        np.testing.assert_array_equal(array, third[name])


def test_sim_state_reconstructs_dynamics():
    """A recorded sim state reconstructs the simulation, not just the instant: restore it and the
    continued trajectory matches the original step-for-step.

    This is the contract that lets ``STATE_SPECS`` be a minimal subset — it must carry everything a
    forward step reads (the solver warm-start, the actuator ``ctrl``), or contact-rich motion
    diverges and the assertions below break.
    """
    sim = MujocoSim('positronic/assets/mujoco/franka_table.xml', positronic.cfg.simulator.stack_cubes_loaders())
    sim.reset(seed=123)
    # Drive the arm off equilibrium so the saved state carries live velocity and warm-started contact
    # forces; a settled scene would not exercise the parts a thinned subset drops.
    sim.data.ctrl[:7] += 0.3
    for _ in range(200):
        sim.step()

    saved = sim.save_state()
    trajectory = []
    for _ in range(300):
        sim.step()
        trajectory.append((sim.data.qpos.copy(), sim.data.qvel.copy()))

    # Restore onto the same model (no ``scene_xml`` → no recompile) so the comparison isolates state
    # sufficiency from the model's float-printed XML round-trip.
    sim.load_state(saved, reset_time=False)
    for qpos, qvel in trajectory:
        sim.step()
        np.testing.assert_array_equal(sim.data.qpos, qpos)
        np.testing.assert_array_equal(sim.data.qvel, qvel)


def test_recorded_urdf_matches_sim_kinematics():
    """The model the sim records for the viewer and IK reproduces the MuJoCo model the sim runs:
    the arm link frames, the flange, the grip point and the ``end_effector`` control frame agree with ``panda.xml``
    across joint configurations, and the joint limits match. The control frame is the contract that keeps
    ``ik_joints_from_episode`` inverting ``robot_state.ee_pose`` against the grasp site the sim
    measured; the limits are what ``DLSIKSolverWithLimits`` constrains each solve to.
    """
    joints = bundled_panda_model()[roboarm_keys.JOINT_NAMES]

    def compiled(spec):
        # A URDF carries its named frames as frame-only bodies; resolve each to a readable site.
        sites = {site.name for body in spec.bodies for site in body.sites}
        for name in (EE_LINK, FLANGE_LINK, GRIPPER_SITE):
            if name not in sites and spec.body(name) is not None:
                spec.body(name).add_site().name = name
        model = spec.compile()
        return model, mj.MjData(model)

    root = ET.fromstring(bundled_panda_model()[roboarm_keys.URDF])  # drop meshes so the URDF compiles file-free
    for link in root.findall('.//link'):
        for el in link.findall('visual') + link.findall('collision'):
            link.remove(el)
    m_urdf, d_urdf = compiled(mj.MjSpec.from_string(ET.tostring(root, encoding='unicode')))
    m_mjcf, d_mjcf = compiled(mj.MjSpec.from_file(str(package_assets_path('assets/mujoco/panda.xml'))))

    qadr_urdf = [m_urdf.joint(n).qposadr.item() for n in joints]
    qadr_mjcf = [m_mjcf.joint(n).qposadr.item() for n in joints]
    sites = [
        (mj.mj_name2id(m_urdf, mj.mjtObj.mjOBJ_SITE, urdf_name), mj.mj_name2id(m_mjcf, mj.mjtObj.mjOBJ_SITE, mjcf_name))
        for urdf_name, mjcf_name in ((EE_LINK, EE_LINK), (FLANGE_LINK, FLANGE_LINK), (GRIPPER_SITE, GRIPPER_SITE))
    ]
    for n in joints:
        np.testing.assert_allclose(m_urdf.joint(n).range, m_mjcf.joint(n).range, atol=1e-6)
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.uniform(-1.5, 1.5, len(joints))
        d_urdf.qpos[qadr_urdf] = q
        d_mjcf.qpos[qadr_mjcf] = q
        mj.mj_forward(m_urdf, d_urdf)
        mj.mj_forward(m_mjcf, d_mjcf)
        for link in (f'link{i}' for i in range(1, 8)):
            bu = mj.mj_name2id(m_urdf, mj.mjtObj.mjOBJ_BODY, link)
            bm = mj.mj_name2id(m_mjcf, mj.mjtObj.mjOBJ_BODY, link)
            np.testing.assert_allclose(d_urdf.xpos[bu], d_mjcf.xpos[bm], atol=1e-6)
            assert abs(float(np.dot(d_urdf.xquat[bu], d_mjcf.xquat[bm]))) > 1 - 1e-6
        for site_urdf, site_mjcf in sites:
            np.testing.assert_allclose(d_urdf.site_xpos[site_urdf], d_mjcf.site_xpos[site_mjcf], atol=1e-6)
            np.testing.assert_allclose(d_urdf.site_xmat[site_urdf], d_mjcf.site_xmat[site_mjcf], atol=1e-6)


def test_scene_frames_match_the_recorded_urdf_frames():
    """The scene the sim runs carries the flange and the grip point of the model it records, measured from the
    arm base."""
    sim = MujocoSim('positronic/assets/mujoco/franka_table.xml', loaders=())
    frames = (FLANGE_LINK, GRIPPER_SITE)
    m_urdf = _prepare_spec(bundled_panda_model()[roboarm_keys.URDF], *frames).compile()
    d_urdf = mj.MjData(m_urdf)
    joints = bundled_panda_model()[roboarm_keys.JOINT_NAMES]
    # rules-allow: hardcoded-keys — the scene's name suffix and arm base are this test's input, not names it shares
    suffix, scene_base = '_ph', 'link0_ph'

    def frame_from_base(data, base, frame):
        base_rotation = data.body(base).xmat.reshape(3, 3)
        offset = base_rotation.T @ (data.site(frame).xpos - data.body(base).xpos)
        return offset, base_rotation.T @ data.site(frame).xmat.reshape(3, 3)

    rng = np.random.default_rng(0)
    for _ in range(10):
        q = rng.uniform(-1.5, 1.5, len(joints))
        d_urdf.qpos[[m_urdf.joint(n).qposadr.item() for n in joints]] = q
        sim.data.qpos[[sim.model.joint(f'{n}{suffix}').qposadr.item() for n in joints]] = q
        mj.mj_forward(m_urdf, d_urdf)
        mj.mj_forward(sim.model, sim.data)
        for frame in frames:
            urdf_pos, urdf_rot = frame_from_base(d_urdf, 'world', frame)
            scene_pos, scene_rot = frame_from_base(sim.data, scene_base, f'{frame}{suffix}')
            np.testing.assert_allclose(scene_pos, urdf_pos, atol=1e-6)
            np.testing.assert_allclose(scene_rot, urdf_rot, atol=1e-6)


def test_scene_frame_sites_stay_out_of_the_camera_images():
    """The sim renders the default site groups, and the frame sites sit outside them."""
    sim = MujocoSim('positronic/assets/mujoco/franka_table.xml', loaders=())
    rendered_groups = mj.MjvOption().sitegroup
    for frame in (FLANGE_LINK, GRIPPER_SITE):
        # rules-allow: hardcoded-keys — the scene's name suffix is this test's input, not a name it shares
        assert not rendered_groups[sim.model.site(f'{frame}_ph').group.item()]


def test_scene_gripper_sits_midway_between_the_fingertip_pads():
    """The grip point is the midpoint of the two fingertip pads at every arm pose and every opening."""
    sim = MujocoSim('positronic/assets/mujoco/franka_table.xml', loaders=())
    joints = bundled_panda_model()[roboarm_keys.JOINT_NAMES]
    fingers = bundled_panda_model()[roboarm_keys.GRIPPER][roboarm_keys.GRIPPER_JOINTS]
    # rules-allow: hardcoded-keys — the scene's name suffix and pad geoms are this test's input, not names it shares
    suffix, pads = '_ph', ('left_finger_pad_ph', 'right_finger_pad_ph')
    arm_qpos = [sim.model.joint(f'{n}{suffix}').qposadr.item() for n in joints]
    finger_qpos = [sim.model.joint(f'{n}{suffix}').qposadr.item() for n in fingers]

    rng = np.random.default_rng(0)
    for q in rng.uniform(-1.5, 1.5, (5, len(joints))):
        for opening in (0.0, 0.02, 0.04):
            sim.data.qpos[arm_qpos] = q
            sim.data.qpos[finger_qpos] = opening
            mj.mj_forward(sim.model, sim.data)
            pad_midpoint = (sim.data.geom(pads[0]).xpos + sim.data.geom(pads[1]).xpos) / 2
            np.testing.assert_allclose(sim.data.site(f'{GRIPPER_SITE}{suffix}').xpos, pad_midpoint, atol=1e-9)
