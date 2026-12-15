"""What the CRON model dump reads from the controller, and what it writes."""

import numpy as np
import pytest

from positronic.drivers.roboarm.cron import controller as cron_controller
from positronic.drivers.roboarm.cron import dump_model
from positronic.drivers.roboarm.cron.controller import JOINTS, POSE, to_pose
from positronic.drivers.roboarm.tests.test_cron import FakeRctl

# Calls that read the controller or its local model, and move nothing
READS = {
    'connect',
    'disconnect',
    'get_cycle_count',
    'sync_robot_model',
    'is_model_valid',
    'model_get_dh',
    'model_get_capsules',
    'model_get_frame',
    'get_tool',
    'get_gravity',
    'compute_fk',
    'rpy2quat',
    'jacob',
    'model_is_collision',
}


class DumpRctl(FakeRctl):
    def __init__(self):
        super().__init__()
        self.dh = [{'a': 0.1 * i, 'd': 0.2 * i, 'alpha': 0.3 * i, 'theta': 0.4 * i} for i in range(JOINTS)]
        self.wall = 0.5
        self.used: list[str] = []

    def model_get_dh(self):
        return self.dh

    def model_get_capsules(self):
        return [{'link': 1, 'radius': 0.05}]

    def model_get_frame(self, index):
        return index


class Spy:
    """The client seen through each name that the dump reads from it."""

    def __init__(self, fake: DumpRctl):
        self._fake = fake

    def __getattr__(self, name):
        self._fake.used.append(name)
        return getattr(self._fake, name)

    def __dir__(self):
        return dir(self._fake)


@pytest.fixture
def fake(monkeypatch) -> DumpRctl:
    fake = DumpRctl()
    monkeypatch.setattr(dump_model, 'rctl', Spy(fake))
    # The fake's own Jacobian converts poses through the client of the controller module
    monkeypatch.setattr(cron_controller, 'rctl', fake)
    return fake


def test_the_dump_uses_only_calls_that_read_and_never_takes_control(fake, tmp_path):
    dump_model.dump('10.0.0.1', tmp_path / 'model.npz', samples=20, seed=0)

    assert set(fake.used) <= READS, set(fake.used) - READS
    assert fake.calls == ['connect', 'sync_robot_model', 'disconnect']


def test_the_dump_writes_the_dh_table_and_the_model_at_each_joint_set(fake, tmp_path):
    dump_model.dump('10.0.0.1', tmp_path / 'model.npz', samples=50, seed=3)

    with np.load(tmp_path / 'model.npz') as file:
        np.testing.assert_allclose(file['dh'][2], [0.2, 0.4, 0.6, 0.8])
        q = file['q']
        assert q.shape == (50, JOINTS) and np.all(np.abs(q) <= np.pi)
        for i in (0, 49):
            pose = to_pose(fake.compute_fk(q[i])[POSE])
            np.testing.assert_allclose(file['position'][i], pose.translation)
            np.testing.assert_allclose(file['quat_xyzw'][i], pose.rotation.as_quat_xyzw)
            np.testing.assert_allclose(file['jacobian'][i], fake.jacob(list(q[i]), False))
        np.testing.assert_allclose(file['min_distance'], np.clip(0.5 - q[:, 0], 0.0, 1.0))
        np.testing.assert_array_equal(file['collision'], q[:, 0] >= 0.5)
        assert file['fk_ok'].all() and not file['past_limit'].any()
        np.testing.assert_allclose(file['gravity'], [0.0, 0.0, 9.81])
        assert 'model_get_dh' in file['names']


def test_the_dump_records_each_getter_with_no_argument_and_the_error_of_one_that_needs_an_argument(fake, tmp_path):
    dump_model.dump('10.0.0.1', tmp_path / 'model.npz', samples=1, seed=0)

    with np.load(tmp_path / 'model.npz') as file:
        getters = list(file['getters'])
    assert getters[0] == "model_get_capsules: [{'link': 1, 'radius': 0.05}]"
    assert getters[1].startswith('model_get_frame: error TypeError:')
    assert len(getters) == 2


def test_a_joint_set_with_no_fk_solution_is_written_as_nan(fake, tmp_path):
    fake.fk_fails = True
    fake.jacob = lambda q, in_tcp: np.zeros((6, JOINTS))

    dump_model.dump('10.0.0.1', tmp_path / 'model.npz', samples=3, seed=0)

    with np.load(tmp_path / 'model.npz') as file:
        assert not file['fk_ok'].any()
        assert np.isnan(file['position']).all() and np.isnan(file['quat_xyzw']).all()


def test_the_dump_disconnects_when_the_model_does_not_become_valid(fake, tmp_path, monkeypatch):
    fake.is_model_valid = lambda: False
    monkeypatch.setattr(dump_model, '_CONNECT_TIMEOUT_S', 0.05)

    with pytest.raises(TimeoutError, match='valid model'):
        dump_model.dump('10.0.0.1', tmp_path / 'model.npz', samples=1, seed=0)

    assert fake.calls[-1] == 'disconnect'
    assert not (tmp_path / 'model.npz').exists()


def test_the_dump_stops_before_it_samples_when_the_controller_has_a_tool(fake, tmp_path):
    fake.tool = np.array([0.0, 0.0, 0.1, 0.0, 0.0, 0.0])

    with pytest.raises(RuntimeError, match='has the tool'):
        dump_model.dump('10.0.0.1', tmp_path / 'model.npz', samples=5, seed=0)

    assert 'compute_fk' not in fake.used
    assert fake.calls[-1] == 'disconnect'
    assert not (tmp_path / 'model.npz').exists()
