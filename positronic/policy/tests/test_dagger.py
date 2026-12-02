from contextlib import closing

import pytest

from positronic import geom
from positronic import keys as robot_keys
from positronic.drivers.roboarm.command import CartesianPosition
from positronic.drivers.roboarm.keys import EE_FRAMES
from positronic.drivers.roboarm.models import EEFrame, ee_frames_entry
from positronic.eval import InferenceCharge
from positronic.policy import keys
from positronic.policy.base import Policy, PolicyEnd, Step
from positronic.policy.codecs import PolicyCommandError
from positronic.policy.dagger import Dagger, Help, HelpAnswer, HelpKind, HelpOutcome, HelpResult
from positronic.policy.executor import Executor
from positronic.policy.processors import EndOnField
from positronic.policy.sequential import Sequential


class Script(Policy):
    def __init__(self, *steps, meta=None, runtime_meta=None):
        self.steps = steps
        self.metadata = meta or {}
        self.runtime_meta = runtime_meta or {}
        self.closed = False
        # The ``DAGGER`` observation of each step
        self.seen = []

    def meta(self):
        return self.metadata

    def run(self, runtime):
        try:
            for name, value in self.runtime_meta.items():
                runtime.set_metadata(name, value)
            obs = yield
            for step in self.steps:
                self.seen.append(obs.get(keys.DAGGER))
                if isinstance(step, PolicyEnd):
                    return step
                obs = yield step
            pytest.fail('Script advanced past its last step')
        finally:
            self.closed = True


@pytest.fixture
def runtime():
    with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.NONE)) as runtime:
        yield runtime


def test_manager_owns_whole_robot_until_release_and_base_stays_current(runtime):
    base = Script(*(Step({'joint': i}, 20) for i in range(4)))
    manager = Script(
        Step({}, 10), Step({'left.pose': 2}, 10, {'grip_error': 0.1}), Step({'left.pose': 3}, 10), Step({}, 10)
    )
    with closing(runtime.start(Dagger(base, manager))) as run:
        assert run.send({}) == Step({'joint': 0}, 10, {keys.DAGGER_ACTIVE_POLICY: 'base'})
        assert run.send({}) == Step({'left.pose': 2}, 10, {keys.DAGGER_ACTIVE_POLICY: 'manager', 'grip_error': 0.1})
        assert run.send({}) == Step({'left.pose': 3}, 10)
        assert run.send({}) == Step({'joint': 3}, 10, {keys.DAGGER_ACTIVE_POLICY: 'base'})
    assert base.closed and manager.closed


def test_sibling_frame_declarations_do_not_grant_pose_access(runtime):
    class JointsOnly(Policy):
        def run(self, runtime):
            obs = yield
            assert robot_keys.EE_POSE not in obs
            yield Step({robot_keys.ROBOT_COMMAND: CartesianPosition(geom.Transform3D.identity)}, 10)
            return PolicyEnd.COMPLETE

    frames = ee_frames_entry(dict.fromkeys((robot_keys.EE_POSE, robot_keys.TARGET_EE_POSE), EEFrame(site='gripper')))
    manager = Script(Step({}, 10), runtime_meta=frames)
    with closing(runtime.start(Dagger(JointsOnly(), manager))) as run:
        with pytest.raises(PolicyCommandError, match='states no'):
            run.send({robot_keys.EE_POSE: geom.Transform3D.identity})


def test_base_end_waits_until_handback(runtime):
    base = Script(PolicyEnd.COMPLETE)
    manager = Script(Step({'grip': 1}, 10), Step({'grip': 2}, 10), Step({}, 10))
    with closing(runtime.start(Dagger(base, manager))) as run:
        assert run.send({}) == Step({'grip': 1}, 10, {keys.DAGGER_ACTIVE_POLICY: 'manager'})
        assert run.send({}) == Step({'grip': 2}, 10)
        assert run.send({}) == Step({}, 0, {keys.DAGGER_ACTIVE_POLICY: 'base'})
        with pytest.raises(StopIteration) as stop:
            run.send({})
        assert stop.value.value is PolicyEnd.COMPLETE


@pytest.mark.parametrize('asks', [False, True])
@pytest.mark.parametrize('engaged', [False, True])
@pytest.mark.parametrize('manager_end', list(PolicyEnd))
@pytest.mark.parametrize('base_ends', [False, True])
def test_manager_ending_wins(runtime, asks, engaged, manager_end, base_ends):
    base_end = PolicyEnd.GIVE_UP if manager_end == PolicyEnd.COMPLETE else PolicyEnd.COMPLETE
    first = {'motor': 1, keys.HELP: TAKEOVER.model_dump(mode='json')} if asks else {'motor': 1}
    base = Script(Step(first, 20), base_end if base_ends else Step({'motor': 2}, 20))
    manager = Sequential(
        EndOnField(), Script(Step({'grip': 1} if engaged else {}, 10), Step({keys.END: manager_end.value}, 10))
    )
    with closing(runtime.start(Dagger(base, manager))) as run:
        run.send({})
        with pytest.raises(StopIteration) as stop:
            run.send({})
        assert stop.value.value is manager_end


APPROVE = Help(kind=HelpKind.APPROVE, cause='Is the cup in the gripper?')
TAKEOVER = Help(kind=HelpKind.TAKEOVER, cause='The cup slipped')


def _press(answer: str, time: int) -> dict:
    return {keys.ANSWER: {'answer': answer, 'time': time}}


def test_the_robot_holds_while_a_help_request_waits(runtime):
    asks = {'motor': 2, keys.HELP: APPROVE.model_dump(mode='json')}
    base = Script(Step({'motor': 1}, 20), Step(asks, 20), Step({'motor': 3}, 20), Step({'motor': 4}, 20))
    manager = Script(Step({}, 10), Step({}, 10), Step({}, 10), Step(_press('yes', 5), 10))
    with closing(runtime.start(Dagger(base, manager))) as run:
        assert run.send({}) == Step({'motor': 1}, 10, {keys.DAGGER_ACTIVE_POLICY: 'base'})
        assert run.send({}) == Step({}, 10, {keys.DAGGER_HELP: APPROVE.model_dump_json()})
        assert run.send({}) == Step({}, 10)
        result = HelpResult(request=APPROVE, outcome=HelpOutcome.ANSWERED, answer=HelpAnswer.YES, n=1)
        assert run.send({}) == Step({'motor': 4}, 10, {keys.DAGGER_HELP_ANSWER: result.model_dump_json()})
    assert [seen['help'] for seen in manager.seen] == [None, None, *[APPROVE.model_dump(mode='json')] * 2]


def test_the_answer_of_the_manager_reaches_the_base_in_the_step_of_the_answer(runtime):
    asks = {keys.HELP: APPROVE.model_dump(mode='json')}
    base = Script(Step(asks, 20), Step({}, 20), Step(asks, 20), Step({}, 20), Step({}, 20))
    manager = Script(Step({}, 10), Step(_press('no', 5), 10), Step(_press('no', 5), 10), Step(_press('yes', 7), 10))
    with closing(runtime.start(Dagger(base, manager))) as run:
        for _ in range(4):
            run.send({})
    first = {'request': APPROVE.model_dump(mode='json'), 'outcome': 'answered', 'answer': 'no', 'n': 1}
    # The press that answered the first request does not answer the second.
    assert [seen['help_answer'] for seen in base.seen] == [None, first, first, {**first, 'answer': 'yes', 'n': 2}]


def test_a_hand_back_ends_a_waiting_request(runtime):
    base = Script(Step({keys.HELP: TAKEOVER.model_dump(mode='json')}, 20), *(Step({'motor': i}, 20) for i in range(3)))
    manager = Script(Step({}, 10), Step({'grip': 1}, 10), Step({}, 10), Step({}, 10))
    with closing(runtime.start(Dagger(base, manager))) as run:
        assert run.send({}).commands == {}
        assert run.send({}).commands == {'grip': 1}
        result = HelpResult(request=TAKEOVER, outcome=HelpOutcome.HANDED_BACK, n=1)
        assert run.send({}) == Step(
            {'motor': 1}, 10, {keys.DAGGER_ACTIVE_POLICY: 'base', keys.DAGGER_HELP_ANSWER: result.model_dump_json()}
        )
    assert base.seen[2]['help_answer'] == result.model_dump(mode='json')


def test_each_child_sees_who_drives_and_the_base_sees_each_handoff_in_its_step(runtime):
    base = Script(*(Step({'motor': i}, 20) for i in range(4)))
    manager = Script(Step({}, 10), Step({'grip': 1}, 10), Step({'grip': 2}, 10), Step({}, 10))
    with closing(runtime.start(Dagger(base, manager))) as run:
        for _ in range(4):
            run.send({})
    assert [seen['active_policy'] for seen in base.seen] == ['base', 'manager', 'manager', 'base']
    assert [seen['active_policy'] for seen in manager.seen] == [None, 'base', 'manager', 'manager']


def test_handback_does_not_replay_a_suppressed_base_step(runtime):
    base = Script(Step({'motor': 5}, 10, {'sample': 0.1}), PolicyEnd.COMPLETE)
    manager = Script(Step({'grip': 1}, 10), Step({'grip': 2}, 10), Step({}, 10))
    with closing(runtime.start(Dagger(base, manager))) as run:
        assert run.send({}) == Step({'grip': 1}, 10, {keys.DAGGER_ACTIVE_POLICY: 'manager'})
        assert run.send({}) == Step({'grip': 2}, 10)
        assert run.send({}) == Step({}, 0, {keys.DAGGER_ACTIVE_POLICY: 'base'})
        with pytest.raises(StopIteration) as stop:
            run.send({})
        assert stop.value.value is PolicyEnd.COMPLETE


@pytest.mark.parametrize('site', ['gripper', 'flange'])
def test_child_metadata_is_scoped_and_shared_pose_frames_must_agree(runtime, site):
    base = Script(meta=ee_frames_entry({'pose': EEFrame(site='gripper')}), runtime_meta={keys.SESSION_ID: 'model'})
    manager = Script(runtime_meta={**ee_frames_entry({'pose': EEFrame(site=site)}), keys.SESSION_ID: 'headset'})
    policy = Dagger(base, manager)
    if site == 'flange':
        with pytest.raises(ValueError, match='pose'):
            runtime.start(policy)
    else:
        with closing(runtime.start(policy)):
            meta = runtime.metadata_snapshot()
            assert meta['base.session_id'] == 'model'
            assert meta['manager.session_id'] == 'headset'
            assert meta[EE_FRAMES] == base.meta()[EE_FRAMES]
    assert base.closed and manager.closed
