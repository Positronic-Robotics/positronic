"""End-to-end check that the RoboLab env server works: replay recorded demos over the socket.

``droid_validate.py`` checks the command transform's *algebra* in-process. This drives the **real boundary**:
positronic launches the env-server subprocess (RoboLab's own Isaac Lab interpreter) and replays a recorded
demo's raw joint-position actions through the actual socket — the ``joint_pos`` path is a bit-identical
passthrough to the 8-dim ``[q1..q7, gripper]`` action RoboLab's own replay feeds its jointpos env. The gate
asserts the boundary mechanics. The server answers its own task list. The exact-state reset lands the arm on
the demo's opening joints and resolves the instruction that the task list states. Every recorded action
round-trips the socket without a wire error. The demos' grasps show in ``gt_state`` as a gripper contact and a
done ``object_grabbed`` condition, and a reset frame shows neither.
Task success is reported but not asserted. At the pinned commit the demo does not reach success here, and
RoboLab's own faithful replay of it (``examples/run_recorded.py``, with the recorded env config and initial state)
does not reach success either. So a success oracle needs a policy-driven differential, not a demo log.

The demos come from a tiny committed ``.npz`` fixture — each demo's action log + initial scene state, not the
multi-GB recording; ``make_fixture.py`` extracts it once from a RoboLab ``data.hdf5``. Run on a RoboLab-capable
box (the env server bootstraps the Isaac Lab stack via ``uv run --project`` on the pinned checkout)::

    uv run --locked python -m positronic.simulator.robolab.e2e \
        --fixture positronic/simulator/robolab/tests/rubiks_cube_and_banana.npz
"""

import argparse
import sys

import numpy as np
from positronic_model_server import termination

from positronic.cfg.eval import spec
from positronic.eval import keys as eval_keys
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.client import EnvConnection
from positronic.simulator.robolab import keys as robolab_keys
from positronic.simulator.robolab.adapter import RobolabDroidAdapter
from positronic.simulator.robolab.launcher import serve_robolab

# Keep re-sending the last action after the log ends, matching RoboLab's own replay tail: the final placement
# can settle (and the success term fire) a few control steps after the last recorded command.
_HOLD_TAIL_STEPS = 10
# The exact-state reset must land the arm on the demo's opening joint configuration.
_RESET_DRIFT_TOL = 0.05  # rad
# The condition that opens each pick chain of RoboLab's tasks (``robolab.core.task.conditionals``).
_GRABBED = 'object_grabbed'
_INSTRUCTION_TYPE = 'default'


def _load_fixture(path: str) -> list[tuple[np.ndarray, dict]]:
    """The ``(actions, initial_state)`` episodes ``make_fixture.py`` packed into a fixture."""
    with np.load(path) as npz:
        data = dict(npz)
    episodes = []
    for i in range(sum(k.startswith('actions_') for k in data)):
        prefix = f'initial_state_{i}/'
        state: dict = {}
        for key in data:
            if key.startswith(prefix):
                node = state
                *parents, leaf = key[len(prefix) :].split('/')
                for part in parents:
                    node = node.setdefault(part, {})
                node[leaf] = data[key]
        episodes.append((data[f'actions_{i}'], state))
    return episodes


def _gt_state_events(state: dict) -> set[str]:
    """The kinds of event that one ``gt_state`` shows: a gripper contact, a done ``object_grabbed``."""
    events = set()
    for key, value in state.items():
        if value is True and key.endswith(f'.{robolab_keys.GT_STATE_GRIPPER_CONTACT}'):
            events.add(robolab_keys.GT_STATE_GRIPPER_CONTACT)
        if value is True and key.startswith(f'.{robolab_keys.GT_STATE_PROGRESS}.') and key.endswith(f'.{_GRABBED}'):
            events.add(_GRABBED)
    return events


def _replay_episode(
    conn: EnvConnection, actions: np.ndarray, initial_state: dict, task: str, instruction: str
) -> tuple[bool, set[str]]:
    """Replay one demo; return whether it ended in success, and the kinds of event its ``gt_state`` showed."""
    # Exact-state reset: the token carries the task plus the demo's own recorded initial scene state.
    out = conn.reset({
        robolab_keys.TOKEN_TASK: task,
        robolab_keys.TOKEN_INSTRUCTION_TYPE: _INSTRUCTION_TYPE,
        robolab_keys.TOKEN_CAMERAS: robolab_keys.WRIST_LEFT,
        robolab_keys.TOKEN_STATE: initial_state,
    })
    resolved = out[protocol.FRAME_META][robolab_keys.META_INSTRUCTION]
    assert resolved == instruction, f'the task list states {instruction!r}, and the reset resolved {resolved!r}'
    stale = _gt_state_events(out[protocol.FRAME_OBS][robolab_keys.GT_STATE])
    assert not stale, f'the reset frame shows {sorted(stale)}, so it holds the prior demo'
    seen: set[str] = set()
    drift = float(np.abs(protocol.ArmObs.decode(out[protocol.FRAME_OBS]).joint_pos - actions[0][:7]).max())
    print(f'  reset joints vs first action: {drift:.4f} rad')
    assert drift < _RESET_DRIFT_TOL, f'exact-state reset missed the demo start: {drift:.4f} rad'
    for action in [*actions, *([actions[-1]] * _HOLD_TAIL_STEPS)]:
        joints = {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: action[:7]}
        out = conn.step(protocol.single_arm_action(joints, float(action[7])))
        seen |= _gt_state_events(out[protocol.FRAME_OBS][robolab_keys.GT_STATE])
        if out['done']:
            return bool(out['success']), seen
    print(
        f'  no terminal; final subtask [status, completed, total, score]: {out["obs"][robolab_keys.SUBTASK].tolist()}'
    )
    return False, seen


def _check_task_list(conn: EnvConnection, task: str) -> str:
    """Assert the server answers its own task list, as the adapter reads it. Return the task's instruction."""
    adapter = RobolabDroidAdapter({})
    records = conn.tasks(spec(task=task, **{robolab_keys.SELECT_INSTRUCTION_TYPE: _INSTRUCTION_TYPE}))
    params = adapter.task_params(records)
    assert [p[eval_keys.TASK] for p in params] == [task], f'{task} asked for, {params} answered'
    assert params[0][robolab_keys.EPISODE_LENGTH] > 0, f'{task} reports no episode budget, so a trial has no deadline'
    whole = adapter.task_params(conn.tasks({robolab_keys.SELECT_INSTRUCTION_TYPE: _INSTRUCTION_TYPE}))
    assert task in {p[eval_keys.TASK] for p in whole}, f'{task} is missing from the whole benchmark'
    return records[0][protocol.TASK_INSTRUCTION]


def run_replay(fixture_path: str, *, task: str) -> float:
    """Check the task list, then replay every episode in ``fixture_path``; return the replay success rate."""
    episodes = _load_fixture(fixture_path)
    successes = 0
    seen: set[str] = set()
    with serve_robolab() as (host, port):
        conn = EnvConnection(host, port)
        try:
            instruction = _check_task_list(conn, task)
            for i, (actions, initial_state) in enumerate(episodes):
                ok, events = _replay_episode(conn, actions, initial_state, task, instruction)
                seen |= events
                successes += int(ok)
                print(f'  episode {i}: {"success" if ok else "FAIL"} ({len(actions)} steps)')
        finally:
            conn.close()
    missing = {robolab_keys.GT_STATE_GRIPPER_CONTACT, _GRABBED} - seen
    assert not missing, f'the demos grasp, but gt_state never showed {sorted(missing)}'
    return successes / len(episodes)


@termination.sigterm_calls(sys.exit)
def main() -> None:
    parser = argparse.ArgumentParser(description='Replay RoboLab demos through the env server over the socket.')
    parser.add_argument('--fixture', required=True, help='the .npz fixture from make_fixture.py')
    parser.add_argument('--task', default='RubiksCubeAndBananaTask', help='RoboLab task the fixture was recorded on')
    args = parser.parse_args()

    rate = run_replay(args.fixture, task=args.task)
    print(f'replay success rate (informational): {rate:.2f}')
    print('E2E REPLAY PASSED')


if __name__ == '__main__':
    main()
