"""An Isaac env server ends at a memory fault, although Isaac Lab's launcher gives SIGSEGV a Python handler.

Each server module runs here on stubs. The stub of the launcher sets such a handler, and the first import that needs the
running app reads address 0.
"""

import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_ISAAC_STUBS = {
    'isaaclab/__init__.py': '',
    'isaaclab/app.py': """
        import signal

        class AppLauncher:
            app = None

            def __init__(self, args):
                signal.signal(signal.SIGSEGV, lambda signum, frame: None)

            @staticmethod
            def add_app_launcher_args(parser):
                parser.set_defaults(headless=True, kit_args='')
        """,
    'omni/__init__.py': """
        import ctypes
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        ctypes.string_at(0)
        """,
}
_ROBOLAB_STUBS = {'torch.py': ''}  # the test environment does not have it
_ROBODOJO_STUBS = {'env/camera_manager/capture/render_sync.py': 'add_zero_delay_kit_args = lambda args: None\n'}


@pytest.mark.parametrize(
    'package, module, stubs',
    [('robolab', 'env', _ROBOLAB_STUBS), ('robodojo', 'serve', _ROBODOJO_STUBS)],
    ids=['robolab', 'robodojo'],
)
def test_a_memory_fault_after_the_launch_ends_the_server(
    tmp_path: Path, package: str, module: str, stubs: dict[str, str]
) -> None:
    for name, text in {**_ISAAC_STUBS, **stubs}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(textwrap.dedent(text))
    simulator = Path(__file__).resolve().parents[2]
    python_path = ':'.join(str(path) for path in (tmp_path, simulator / package, simulator / 'env_server'))
    run = subprocess.run(
        [sys.executable, '-c', f'import {module}'],
        env={'PYTHONPATH': python_path},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == -signal.SIGSEGV, run.stderr
