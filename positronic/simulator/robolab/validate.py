"""The on-box checks that hold for every robot module of the env server, and the run of a robot's own checks.

positronic's suite cannot import Isaac Lab, so a robot's check script (``droid_validate.py``, ``yam_validate.py``)
builds the real env and drives it with no sockets. It prints one line per check, and ``ALL CHECKS PASSED`` only when
every check passes. A check script runs its ``main`` through ``run``, so a check that raises exits with status 1.
With ``--max-envs`` above one it also checks a batch of clones, in an env of its own.
``--cameras`` names the camera set of the resets.

Run a check script on a RoboLab-capable box as the launcher runs ``serve.py`` (AppLauncher flags apply)::

    PYTHONPATH=positronic/simulator/env_server \
        uv run --extra isaac50 --project <robolab clone> positronic/simulator/robolab/droid_validate.py --headless

On the Isaac Sim 6 stack, the flags are ``--python 3.12 --extra isaac60 --with websockets==17.1``, and
``UV_PROJECT_ENVIRONMENT=<robolab clone>/.venv-isaac60`` selects the venv of that stack (``launcher.IsaacStack``).

The script of a robot from another package also puts the directory of its robot module on ``PYTHONPATH``.
"""

import argparse
import os
import sys
import traceback
from collections.abc import Callable

import keys
import numpy as np
import protocol  # pyright: ignore[reportMissingImports]
import torch

# Importing ``env`` launches the Isaac app — a precondition for every isaaclab/robolab import of a check script.
from env import RobolabEnv, simulation_app

HOLD_STEPS = 30
SETTLE_STEPS = 10
FRAME_POS_TOL = 1e-4  # m — float32 body poses, so well above round-off and far below a real geometry change


def cameras(default: str) -> str:
    """The camera set that ``--cameras`` names, or ``default``."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--cameras', help='a camera set of the robot')
    return parser.parse_known_args()[0].cameras or default


def token(cameras: str) -> dict:
    """The reset token of the checks: the simplest pick-and-place, with the camera set ``cameras``."""
    return {keys.TOKEN_TASK: 'BananaInBowlTask', keys.TOKEN_INSTRUCTION_TYPE: 'default', keys.TOKEN_CAMERAS: cameras}


def reset(env: RobolabEnv, token: dict) -> dict:
    """Reset the env under validation and report its one slot's frame: these checks drive a single scene."""
    return protocol.slot_frame(env.reset(token), 0)


def step(env: RobolabEnv, action: dict) -> dict:
    """Step the env under validation with one slot's action and report that slot's frame."""
    return protocol.slot_frame(env.step({0: action}), 0)


def check_gt_state(env: RobolabEnv, obs: dict, *, reset: bool) -> None:
    """The ``gt_state`` of one frame: every object's pose and contact flag, bool progress, and a bool for each
    condition of every subtask on a frame after a step."""
    state = dict(obs[keys.GT_STATE])
    objects = f'.{keys.GT_STATE_OBJECTS}.'
    progress = f'.{keys.GT_STATE_PROGRESS}.'
    conditions = {key: state.pop(key) for key in list(state) if key.startswith(f'.{keys.GT_STATE_CONDITIONS}.')}
    expected = 0 if reset else sum(len(chain.conditions) for subtask in env._subtasks for chain in subtask.chains)
    assert len(conditions) == expected, f'gt_state holds {len(conditions)} conditions, not {expected}'
    assert all(isinstance(held, bool) for held in conditions.values()), f'conditions {conditions!r}'
    for name in env._objects:
        pose = state.pop(f'{objects}{name}.{keys.GT_STATE_POSE}')
        assert isinstance(pose, np.ndarray) and pose.shape == (7,) and pose.dtype == np.float32, f'{name} pose {pose!r}'
        assert abs(float(np.linalg.norm(pose[3:])) - 1.0) < 1e-3, f'{name} quat norm {pose[3:]}'
        contact = state.pop(f'{objects}{name}.{keys.GT_STATE_GRIPPER_CONTACT}')
        assert isinstance(contact, bool), f'{name} contact {contact!r}'
        assert not (reset and contact), f'{name} touches the gripper on a reset frame, so it holds the prior trial'
    _status, completed, total, _score = obs[keys.SUBTASK]
    assert state or completed == total > 0, f'gt_state has no progress, but {completed} of {total} subtasks are done'
    for key, done in state.items():
        assert key.startswith(progress), f'gt_state holds {key}, which is no object and no progress'
        assert isinstance(done, bool), f'{key}: {done!r}'
        assert not (reset and done), f'{key} is done on a reset frame, so it holds the prior trial'


def check_gt_state_is_the_clones_own(env: RobolabEnv, obs: dict, slot: int) -> None:
    """Each object's ``gt_state`` pose is the pose that RoboLab reads for this clone alone.

    A slot that reports another clone's poses fails this only where the clones' scenes differ.
    """
    for name in env._objects:
        pos, quat = env._world.get_pose(name, is_relative=True, env_id=slot)
        own = torch.cat([pos, quat]).cpu().numpy()
        own[:3] += env._ENV_IN_WORLD
        recorded = obs[keys.GT_STATE][f'.{keys.GT_STATE_OBJECTS}.{name}.{keys.GT_STATE_POSE}']
        assert np.allclose(recorded, own, atol=1e-5), f'clone {slot} reports {recorded} for {name}, not its own {own}'


def passed() -> None:
    """Print the verdict of a run whose checks all passed, and close the Isaac app."""
    # ``simulation_app.close()`` can end the process outright, so the verdict prints before it — and flushes,
    # because a redirected stdout is block-buffered and would otherwise lose every check line with it.
    print('ALL CHECKS PASSED', flush=True)
    simulation_app.close()


def run(main: Callable[[], None]) -> None:
    """Run a check script's ``main``, and end the process with status 1 when it raises.

    The Isaac app turns an uncaught exception into status 0, and its shutdown can hang, so a failed check ends here.
    """
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
