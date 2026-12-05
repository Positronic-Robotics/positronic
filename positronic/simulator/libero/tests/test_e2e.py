"""The LIBERO env-server e2e, as a pytest.

It drives the real env-server subprocess, which needs LIBERO's 3.10 interpreter and offscreen rendering: a demo
replay from a tiny committed ``.npz`` fixture, and the task list the benchmark itself answers. That is too heavy
for the normal suite, so this path is kept out of the default ``testpaths``: the dedicated
``.github/workflows/libero-e2e.yaml`` lane runs it by explicit path (Linux software rendering,
``MUJOCO_GL=osmesa``); a plain ``uv run pytest`` never collects it.

One test reads the robosuite and MuJoCo pins of openpi's LIBERO eval over the network, at the openpi commit that
``docker/Makefile`` names.

The fixture is generated once on a LIBERO box::

    uv run --no-project positronic/simulator/libero/make_fixture.py \
        --demo-path "$LIBERO_DATASETS/libero_spatial/<task>_demo.hdf5" \
        --out positronic/simulator/libero/tests/libero_spatial_task0.npz

then run by explicit path (macOS renders via GLFW, no env var; Linux needs ``MUJOCO_GL=osmesa``)::

    uv run --locked pytest positronic/simulator/libero/tests/test_e2e.py
"""

import os
import re
import tomllib
import urllib.request
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from positronic.simulator.env_server.client import EnvConnection
from positronic.simulator.libero.e2e import run_replay
from positronic.simulator.libero.launcher import serve_libero

_FIXTURE = os.path.join(os.path.dirname(__file__), 'libero_spatial_task0.npz')


@pytest.mark.skipif(
    not os.path.exists(_FIXTURE), reason='e2e fixture missing — generate it on a LIBERO box with make_fixture.py'
)
@pytest.mark.timeout(900)  # the env server bootstraps its 3.10 deps on first run, which can take minutes
@pytest.mark.parametrize('command_mode', ['cartesian', 'cartesian_delta'])
def test_demo_replay_reaches_success(command_mode):
    rate = run_replay(_FIXTURE, suite='libero_spatial', task_id=0, command_mode=command_mode)
    assert rate == 1.0, f'demo replay ({command_mode}) rate {rate:.2f} — every prerecorded demo must replay to success'


@pytest.mark.timeout(900)
def test_the_env_lists_the_tasks_a_spec_selects():
    """A sweep is built from LIBERO's own registry, which only this lane reaches."""
    with serve_libero() as (host, port):
        conn = EnvConnection(host, port)
        try:
            records = conn.tasks({'suite': 'libero_spatial'})
            assert [r['task_id'] for r in records] == list(range(len(records)))
            assert {r['suite'] for r in records} == {'libero_spatial'}
            assert all(r['name'] for r in records), 'every record carries the id the episode records'

            pinned = conn.tasks({'suite': 'libero_spatial', 'task_id': 3})
            assert [(r['suite'], r['task_id']) for r in pinned] == [('libero_spatial', 3)]
            assert pinned[0]['name'] == records[3]['name'], 'the id does not move when the selection narrows'

            pair = conn.tasks({'suite': ['libero_spatial', 'libero_object']})
            assert {r['suite'] for r in pair} == {'libero_spatial', 'libero_object'}

            with pytest.raises(RuntimeError):
                conn.tasks({'suite': 'libero_spatial', 'task_id': 999})
        finally:
            conn.close()


# The PEP 723 reference regex for a ``script`` metadata block.
_SCRIPT_BLOCK = re.compile(r'(?m)^# /// script$\s((?:^#(?:| .*)$\s)+)^# ///$')


def _script_requirements(script: Path) -> dict[str, Requirement]:
    (block,) = _SCRIPT_BLOCK.findall(script.read_text())
    toml = ''.join(line[2:] if line.startswith('# ') else line[1:] for line in block.splitlines(keepends=True))
    return {r.name: r for r in map(Requirement, tomllib.loads(toml)['dependencies'])}


_DOCKER_MAKEFILE = Path(__file__).resolve().parents[4] / 'docker' / 'Makefile'


def _makefile_value(name: str) -> str:
    (value,) = re.findall(rf'(?m)^{name} := (\S+)$', _DOCKER_MAKEFILE.read_text())
    return value


def _openpi_libero_requirements() -> dict[str, Requirement]:
    repo = _makefile_value('OPENPI_REPO').removeprefix('https://github.com/').removesuffix('.git')
    url = f'https://raw.githubusercontent.com/{repo}/{_makefile_value("OPENPI_REF")}/examples/libero/requirements.txt'
    with urllib.request.urlopen(url, timeout=60) as response:
        lines = response.read().decode().splitlines()
    # A compiled requirements file: each pin starts a line, and indented ``# via`` lines follow it.
    return {r.name: r for r in map(Requirement, (line for line in lines if line and line[0] not in ' #'))}


_LIBERO_DIR = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('script', ['env.py', 'validate.py'])
def test_the_script_runs_the_engine_that_openpis_libero_eval_runs(script):
    """positronic compares its LIBERO success rate with openpi's, so both must run the same robosuite and MuJoCo."""
    pins = _script_requirements(_LIBERO_DIR / script)
    openpi = _openpi_libero_requirements()
    for name in ('robosuite', 'mujoco'):
        assert pins[name].specifier == openpi[name].specifier, (
            f'{script} pins {pins[name]}, and openpi at OPENPI_REF in docker/Makefile pins {openpi[name]}'
        )
