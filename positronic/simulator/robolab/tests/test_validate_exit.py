"""The exit status of a RoboLab check script when a check raises.

The Isaac app swallows an uncaught exception: the process then exits with status 0. A stub ``env`` module does the
same with ``sys.excepthook``, so each script runs here with no Isaac Lab.
"""

import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROBOLAB = Path(__file__).resolve().parents[1]
ENV_SERVER = ROBOLAB.parent / 'env_server'

_FAILING_ENV = """
    class {name}:
        def __init__(self):
            raise RuntimeError('the env failed to build')
    """

_STUBS = {
    'env.py': """
        import os
        import sys
        from types import SimpleNamespace

        sys.excepthook = lambda *exc: os._exit(0)
        args = SimpleNamespace(max_envs=1, robot=None)
        simulation_app = SimpleNamespace(close=lambda: None)
        RobolabEnv = object
        """,
    'droid_env.py': _FAILING_ENV.format(name='DroidEnv'),
    'yam_env.py': _FAILING_ENV.format(name='YamEnv') + _FAILING_ENV.format(name='YamAbcEnv'),
    'torch.py': 'def __getattr__(name):\n    return lambda *args, **kwargs: None\n',
    'pxr.py': 'Usd = UsdPhysics = None\n',
    'isaaclab/__init__.py': '',
    'isaaclab/utils/__init__.py': '',
    'isaaclab/utils/math.py': 'matrix_from_quat = quat_apply = quat_inv = quat_mul = None\n',
    'robolab/__init__.py': '',
    'robolab/core/__init__.py': '',
    'robolab/core/sensors/__init__.py': '',
    'robolab/core/sensors/contact_sensor_utils.py': 'get_batch_contact_sensor = None\n',
    'robolab/core/utils/__init__.py': '',
    'robolab/core/utils/isaaclab_compat.py': (
        'as_torch = quat_isaaclab_to_wxyz = quat_wxyz_to_isaaclab = None\n'
        'write_joint_state = write_root_pose = write_root_velocity = None\n'
    ),
    'robolab/robots/__init__.py': '',
    'robolab/robots/droid.py': 'EEF_OFFSET_ROT = None\n',
}


@pytest.mark.parametrize('script', ['droid_validate.py', 'yam_validate.py'])
def test_a_check_script_whose_env_raises_exits_with_status_1(tmp_path, script):
    for name in (script, 'validate.py', 'keys.py', 'yam_spec.py'):
        shutil.copy(ROBOLAB / name, tmp_path / name)
    for name, text in _STUBS.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(textwrap.dedent(text))
    run = subprocess.run(
        [sys.executable, str(tmp_path / script)],
        env={'PYTHONPATH': f'{tmp_path}:{ENV_SERVER}'},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 1, run.stderr
    assert 'the env failed to build' in run.stderr
