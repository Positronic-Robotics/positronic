import inspect
import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import EntryPoint, EntryPoints, entry_points
from pathlib import Path
from typing import Any

import pytest
import yaml

from positronic import keys
from positronic.simulator import robot_spec
from positronic.simulator.env_server import protocol
from positronic.simulator.mujoco_env import mujoco_spec
from positronic.simulator.robot_spec import CommandKind, DataSpec, SpecError
from positronic.simulator.robot_spec import __main__ as check_command
from positronic.simulator.robot_spec import spec as spec_module
from positronic.simulator.robot_spec.__main__ import GROUP, check_all, main
from positronic.simulator.robot_spec.spec import DATA_SUFFIX, Part, parse_entry
from positronic.simulator.robot_spec.spec_source import model_directory
from positronic.simulator.robot_spec.tests import fake_spec

ROOT = Path(__file__).resolve().parents[4]
# The spec files of the repository, outside the hidden directories such as the virtual environment.
SPEC_FILES = sorted(ROOT.glob(f'[!.]*/**/*{DATA_SUFFIX}'))
FAKE = Path(__file__).with_name('fake.robot.yaml')
MODELS = FAKE.with_name('models')
ONE_ARM = 'positronic.simulator.robot_spec.tests.fake_spec:OneArmSpec'
ISAAC, MUJOCO = 'isaac', mujoco_spec.ENGINE  # the engines of the model entries of the fake spec

# Imports the spec module as a flat file, as an env server does, and reads and checks a spec file with one problem.
_CHECK_WITHOUT_POSITRONIC = """
import json
import sys
from pathlib import Path

import spec

data = spec.read(Path('flat.robot.yaml'))
positronic = sorted(name for name in sys.modules if name.partition('.')[0] == 'positronic')
print(json.dumps({'problems': spec.problems(spec.parse(data, 'flat')), 'positronic': positronic}))
"""

_FLAT_SPEC = """
descriptor: fake.flat
arms:
  main: {mount: [0, 0, 0], site: tip}
commands:
  robot_command: {kind: joints}
cameras:
  top_cam: {wire: exterior, parent: base, pos: [0, 0, 1], rot_wxyz: [1, 0, 0, 0], size: [64, 48], focal_px: 50.0}
"""


def _write(tmp_path: Path, edit: Callable[[dict[str, Any]], Any]) -> str:
    raw = yaml.safe_load(FAKE.read_text())
    edit(raw)
    path = tmp_path / 'broken.robot.yaml'
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return str(path)


def pass_each_entry(spec: DataSpec, name: str, directory: Path) -> None:
    """An engine check that finds no problem."""


@pytest.fixture
def fake_isaac_check(monkeypatch):
    """The installed engine checks, with ``pass_each_entry`` as the check of the engine ``isaac``, which no installed
    package gives."""
    installed = [entry for entry in entry_points(group=GROUP) if entry.name != ISAAC]
    checks = EntryPoints([*installed, EntryPoint(ISAAC, f'{__name__}:pass_each_entry', GROUP)])
    monkeypatch.setattr(check_command, 'entry_points', lambda **params: checks.select(**params))


def test_the_fake_spec_file_loads_with_every_part():
    spec = robot_spec.load(str(FAKE))

    assert isinstance(spec, DataSpec)
    assert spec.descriptor == 'fake.two_arm'
    assert tuple(spec.models) == (ISAAC, MUJOCO)
    assert spec.root_in_rig_world == (0.3, 0.0, 0.2)
    assert spec.arms['right'].mount == (0.0, -0.3, 0.0)
    assert spec.arms['left'].site == {ISAAC: 'left_tip', MUJOCO: 'pinch'}
    assert spec.arms['left'].control_frame == robot_spec.ControlFrame(
        pos={ISAAC: (0.0, 0.0, 0.0), MUJOCO: (0.0, 0.0, 0.01)}, rot_wxyz=(1.0, 0.0, 0.0, 0.0)
    )
    assert spec.arms['right'].control_frame is None
    assert spec.commands['robot_command.right'].kind is CommandKind.POSE
    assert spec.cameras['left_wrist_cam'].wire == keys.WRIST_LEFT_IMAGE
    assert spec.cameras['top_cam'].size == (64, 48)
    assert spec.cameras['left_wrist_cam'].pos == {ISAAC: (0.0, 0.0, 0.05), MUJOCO: (0.0, 0.05, 0.0)}
    assert spec.camera_sets == {'top_and_wrist': ('top_cam', 'left_wrist_cam')}
    assert spec.static_meta is None


# Every spec file in the repository must pass. A test writes a spec that must fail to ``tmp_path``.
@pytest.mark.parametrize('path', SPEC_FILES, ids=lambda path: str(path.relative_to(ROOT)))
@pytest.mark.usefixtures('fake_isaac_check')
def test_each_spec_file_in_the_repository_passes_the_check(path):
    check_all(str(path))


def test_the_spec_files_in_the_repository_include_the_fake_spec():
    assert FAKE in SPEC_FILES


@pytest.mark.usefixtures('fake_isaac_check')
def test_the_check_command_passes_a_good_spec_of_each_form(capsys):
    assert main([str(FAKE), ONE_ARM]) == 0

    assert capsys.readouterr().out.splitlines() == [
        f'robot spec {FAKE}: no problems',
        f'robot spec {ONE_ARM}: no problems',
    ]


@pytest.mark.usefixtures('fake_isaac_check')
def test_the_check_command_prints_the_problems_of_each_spec_and_fails(tmp_path, capsys):
    def edit(raw: dict[str, Any]) -> None:
        del raw['commands']['robot_command.right']
        raw['cameras']['top_cam']['wire'] = 'exterior'

    broken = _write(tmp_path, edit)

    assert main([broken, 'no_such_dir/fake.robot.yaml', str(FAKE)]) == 1

    assert capsys.readouterr().out.splitlines() == [
        f'robot spec {broken} has 2 problem(s):',
        '  - commands: no robot_command.right; each arm needs one',
        "  - cameras.top_cam.wire: 'exterior' does not start with 'image.'",
        'robot spec no_such_dir/fake.robot.yaml has 1 problem(s):',
        '  - the file does not exist',
        f'robot spec {FAKE}: no problems',
    ]


@pytest.mark.usefixtures('fake_isaac_check')
def test_the_check_command_prints_the_model_problems_of_a_spec_with_a_mujoco_entry(tmp_path, capsys):
    raw = yaml.safe_load(FAKE.read_text())
    raw['arms']['right']['site']['mujoco'] = 'no_such_site'
    raw['models']['mujoco']['arm'] = str(MODELS / 'fake_arm.xml')
    raw['models']['mujoco']['gripper']['model'] = str(MODELS / 'fake_gripper.xml')
    path = tmp_path / 'broken.robot.yaml'
    path.write_text(yaml.safe_dump(raw, sort_keys=False))

    assert main([str(path)]) == 1

    assert capsys.readouterr().out.splitlines() == [
        f'robot spec {path} has 1 problem(s):',
        "  - arms.right.site: no site 'no_such_site' in the arm model or the gripper model; the spec gives a name in "
        'the model file, before the prefix',
    ]


def _write_engine_package(path: Path, checks: dict[str, str], package: str = 'fake_engines') -> Path:
    """Write the metadata of the installed package ``package`` to ``path``. It gives the check of each engine of
    ``checks`` by its entry point (``module:attr``). With ``path`` on ``sys.path``, the package is installed. Return
    ``path``."""
    info = path / f'{package}-0.dist-info'
    info.mkdir(parents=True)
    (info / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: {package}\nVersion: 0\n')
    lines = [f'[{GROUP}]', *(f'{engine} = {value}' for engine, value in checks.items())]
    (info / 'entry_points.txt').write_text('\n'.join(lines) + '\n')
    return path


# A spec of an engine that positronic does not know.
_GAZEBO_SPEC = """
descriptor: fake.gazebo
models: {gazebo: {world: robot.sdf}}
arms:
  main: {mount: [0, 0, 0], site: tip}
commands:
  robot_command: {kind: joints}
"""


def refuse_each_gazebo_entry(spec: DataSpec, name: str, directory: Path) -> None:
    raise SpecError(name, [f'models.gazebo: {spec.models["gazebo"]["world"]} is not in {directory}'])


def test_the_check_command_finds_the_check_of_an_engine_by_its_name(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(_write_engine_package(tmp_path, {'gazebo': f'{__name__}:refuse_each_gazebo_entry'}))
    path = tmp_path / 'gazebo.robot.yaml'
    path.write_text(_GAZEBO_SPEC)

    assert main([str(path)]) == 1

    assert capsys.readouterr().out.splitlines() == [
        f'robot spec {path} has 1 problem(s):',
        f'  - models.gazebo: robot.sdf is not in {tmp_path}',
    ]


def test_the_check_command_refuses_an_engine_that_no_installed_package_checks(tmp_path, capsys):
    path = tmp_path / 'gazebo.robot.yaml'
    path.write_text(_GAZEBO_SPEC)

    assert main([str(path)]) == 1

    assert capsys.readouterr().out.splitlines() == [
        f'robot spec {path} has 1 problem(s):',
        f'  - models.gazebo: 0 installed packages give the check of the engine gazebo in the entry-point group '
        f'{GROUP}, and the spec check runs an engine check only when exactly one package gives it; the installed '
        f'engines are {", ".join(sorted(entry_points(group=GROUP).names))}',
    ]


def test_the_check_command_refuses_an_engine_that_two_installed_packages_check(tmp_path, monkeypatch, capsys):
    check = f'{__name__}:refuse_each_gazebo_entry'
    monkeypatch.syspath_prepend(_write_engine_package(tmp_path / 'one', {'gazebo': check}, 'gazebo_one'))
    monkeypatch.syspath_prepend(_write_engine_package(tmp_path / 'two', {'gazebo': check}, 'gazebo_two'))
    path = tmp_path / 'gazebo.robot.yaml'
    path.write_text(_GAZEBO_SPEC)

    assert main([str(path)]) == 1

    assert capsys.readouterr().out.splitlines() == [
        f'robot spec {path} has 1 problem(s):',
        f'  - models.gazebo: 2 installed packages give the check of the engine gazebo in the entry-point group '
        f'{GROUP}, and the spec check runs an engine check only when exactly one package gives it; the packages are '
        'gazebo_one, gazebo_two',
    ]


def test_the_check_command_runs_as_a_module(tmp_path):
    broken = _write(tmp_path, lambda raw: raw.update(descriptor=''))

    result = subprocess.run(
        [sys.executable, '-m', 'positronic.simulator.robot_spec', ONE_ARM, broken], capture_output=True, text=True
    )

    assert result.returncode == 1
    assert result.stdout.splitlines()[0] == f'robot spec {ONE_ARM}: no problems'
    assert 'descriptor: String should have at least 1 character' in result.stdout


def test_an_env_server_reads_and_checks_a_spec_file_without_positronic(tmp_path):
    (tmp_path / 'flat.robot.yaml').write_text(_FLAT_SPEC)
    path = os.pathsep.join(str(Path(inspect.getfile(module)).parent) for module in (spec_module, protocol))
    result = subprocess.run(
        [sys.executable, '-c', _CHECK_WITHOUT_POSITRONIC],
        env={**os.environ, 'PYTHONPATH': path},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )

    assert json.loads(result.stdout) == {
        'problems': ["cameras.top_cam.wire: 'exterior' does not start with 'image.'"],
        'positronic': [],
    }


def test_a_two_arm_spec_names_each_arm_on_its_channels():
    assert [arm.channel_arm for arm in robot_spec.arm_channels(robot_spec.load(str(FAKE)))] == ['left', 'right']


def test_a_one_arm_spec_uses_the_bare_channels():
    assert tuple(arm.channel_arm for arm in robot_spec.arm_channels(robot_spec.load(ONE_ARM))) == keys.ONE_ARM


def test_the_channels_of_each_arm_have_the_arm_name_and_the_bare_names_for_one_arm():
    assert list(robot_spec.arm_channels(robot_spec.load(str(FAKE)))) == [
        ('left', 'left', 'robot_command.left', 'target_grip.left'),
        ('right', 'right', 'robot_command.right', 'target_grip.right'),
    ]
    assert list(robot_spec.arm_channels(robot_spec.load(ONE_ARM))) == [(None, 'main', 'robot_command', 'target_grip')]


def test_the_grip_arms_are_the_arms_with_a_grip_command():
    assert robot_spec.grip_arms(robot_spec.load(str(FAKE))) == ('left', 'right')
    assert robot_spec.grip_arms(robot_spec.load(ONE_ARM)) == ()


def test_a_code_spec_loads_by_import_path_of_a_class_as_a_data_spec():
    spec = robot_spec.load(ONE_ARM)

    assert isinstance(spec, DataSpec)
    assert spec.descriptor == 'fake.one_arm'
    assert tuple(spec.models) == (MUJOCO,)


def test_a_code_spec_loads_by_import_path_of_an_instance():
    spec = robot_spec.load('positronic.simulator.robot_spec.tests.fake_spec:ONE_ARM')

    assert spec == robot_spec.load(ONE_ARM)


def test_a_code_spec_with_plain_parts_loads_as_a_data_spec_with_its_parts():
    class PlainParts:
        descriptor = 'fake.plain_parts'
        models = {'mujoco': {'arm': 'models/fake_arm.xml'}}
        arms = {'main': {'mount': [0.0, 0.0, 0.0], 'site': 'tip'}}
        commands = {'robot_command': {'kind': 'pose'}}

    spec = robot_spec.check(PlainParts(), 'PlainParts')

    assert tuple(spec.models) == (MUJOCO,)
    assert spec.arms['main'].mount == (0.0, 0.0, 0.0)


def test_a_code_spec_with_a_command_object_loads_the_command_of_its_kind():
    @dataclass(frozen=True)
    class Joints:
        kind = 'joints'

    class ObjectCommand(fake_spec.OneArmSpec):
        commands = {'robot_command': Joints()}

    spec = robot_spec.check(ObjectCommand(), 'ObjectCommand')

    assert spec.commands['robot_command'] == robot_spec.Command(kind=CommandKind.JOINTS)


def test_a_static_meta_that_names_a_function_passes(tmp_path):
    robot_spec.load(_write(tmp_path, lambda raw: raw.update(static_meta=fake_spec.OneArmSpec.static_meta)))


@pytest.mark.parametrize(
    ('name', 'message'),
    [
        ('fake_robot', 'a robot spec is a data file that ends in .robot.yaml, or an import path module:attr'),
        ('fake_robot:', 'a robot spec is a data file that ends in .robot.yaml, or an import path module:attr'),
        (
            'specs/droid/droid.yaml',
            'a robot spec is a data file that ends in .robot.yaml, or an import path module:attr',
        ),
        ('positronic.simulator.no_such_module:SPEC', "cannot import it: No module named 'positronic.simulator.no_such"),
        ('no_such_module:SPEC', "cannot import it: No module named 'no_such_module'"),
        ('positronic.simulator.robot_spec.tests.fake_spec:NO_SPEC', "has no attribute 'NO_SPEC'"),
        ('no_such_dir/fake.robot.yaml', 'the file does not exist'),
    ],
)
def test_load_refuses_a_name_that_gives_no_spec(name, message):
    with pytest.raises(SpecError, match=f'robot spec {name} has 1 problem') as error:
        robot_spec.load(name)

    assert message in str(error.value)


@pytest.mark.parametrize(
    ('bug', 'raised'),
    [('import no_such_dependency_of_the_spec', ModuleNotFoundError), ('SPEC = object().descriptor', AttributeError)],
)
@pytest.mark.parametrize('use', ['spec', 'static_meta'])
def test_a_bug_in_the_module_of_a_spec_keeps_its_traceback(tmp_path, monkeypatch, bug, raised, use):
    module = tmp_path / 'buggy_robot_spec.py'
    module.write_text(f'{bug}\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    name = 'buggy_robot_spec:SPEC'
    if use == 'static_meta':
        name = _write(tmp_path, lambda raw: raw.update(static_meta=name))

    with pytest.raises(raised) as error:
        robot_spec.load(name)

    assert any(Path(entry.path) == module for entry in error.traceback)


def test_load_refuses_a_file_that_is_not_yaml(tmp_path):
    path = tmp_path / 'bad.robot.yaml'
    path.write_text('arms: [')

    with pytest.raises(SpecError, match='the file is not valid YAML'):
        robot_spec.load(str(path))


def test_load_refuses_a_key_given_twice_in_one_mapping(tmp_path):
    lines = FAKE.read_text().splitlines()
    at = next(index for index, line in enumerate(lines) if line.startswith('  target_grip.right:'))
    lines[at] = lines[at].replace('target_grip.right', 'target_grip.left')
    path = tmp_path / 'twice.robot.yaml'
    path.write_text('\n'.join(lines))

    with pytest.raises(SpecError) as error:
        robot_spec.load(str(path))

    assert error.value.problems == [
        f"the file is not valid YAML: line {at + 1}: the key 'target_grip.left' is given twice"
    ]


@pytest.mark.usefixtures('fake_isaac_check')
def test_the_check_command_gives_a_result_for_each_file_after_a_file_that_it_cannot_read(tmp_path, capsys):
    directory = tmp_path / 'directory.robot.yaml'
    directory.mkdir()
    latin = tmp_path / 'latin.robot.yaml'
    latin.write_bytes('descriptor: caf\xe9'.encode('latin-1'))

    assert main([str(directory), str(latin), str(FAKE)]) == 1

    assert capsys.readouterr().out.splitlines() == [
        f'robot spec {directory} has 1 problem(s):',
        '  - cannot read the file: Is a directory',
        f'robot spec {latin} has 1 problem(s):',
        '  - the file is not UTF-8 text',
        f'robot spec {FAKE}: no problems',
    ]


def _drop(*path: str) -> Callable[[dict[str, Any]], None]:
    def edit(raw: dict[str, Any]) -> None:
        for part in path[:-1]:
            raw = raw[part]
        del raw[path[-1]]

    return edit


def _set(value: Any, *path: str) -> Callable[[dict[str, Any]], None]:
    def edit(raw: dict[str, Any]) -> None:
        for part in path[:-1]:
            raw = raw[part]
        raw[path[-1]] = value

    return edit


@pytest.mark.parametrize(
    ('edit', 'problems'),
    [
        pytest.param(_drop('descriptor'), 'descriptor: Field required', id='no descriptor'),
        pytest.param(_set({}, 'arms'), 'arms: has 0 entries, and needs at least 1', id='no arm'),
        pytest.param(
            _set([0.0, 0.3], 'arms', 'left', 'mount'), 'arms.left.mount: needs 3 numbers, not 2', id='short mount'
        ),
        pytest.param(
            _set([1.0, 0.0, 0.0, 0.0, 0.0], 'cameras', 'top_cam', 'rot_wxyz'),
            'cameras.top_cam.rot_wxyz: needs 4 numbers, not 5',
            id='long quaternion',
        ),
        pytest.param(
            _set({'isaac': 'left_tip', 'mujoco': 'tip', 'gazebo': 'tip'}, 'arms', 'left', 'site'),
            'arms.left.site: a name for gazebo, which models does not have',
            id='per-engine name for an engine with no entry',
        ),
        pytest.param(
            _set(3, 'arms', 'left', 'site'),
            'arms.left.site: needs a name, or a name for each engine',
            id='name that is not a name',
        ),
        pytest.param(
            lambda raw: raw.update(urdf='urdf/fake.urdf'),
            'urdf: not a field of DataSpec; its fields are descriptor, models, root_in_rig_world, arms, commands, '
            'cameras, camera_sets, static_meta',
            id='unknown field of the spec',
        ),
        pytest.param(
            lambda raw: raw['arms'].update({'left arm': raw['arms'].pop('left')}),
            "arms: the key 'left arm': not a name of letters, digits and underscores",
            id='arm name with a space',
        ),
        pytest.param(
            _drop('commands', 'target_grip.left', 'kind'),
            "commands['target_grip.left']: needs a kind: joints, pose, grip",
            id='no kind',
        ),
        pytest.param(
            _set(1.0, 'cameras', 'top_cam', 'rot_xyzw'),
            'cameras.top_cam.rot_xyzw: not a field of Camera; its fields are wire, parent, pos, rot_wxyz, size, '
            'focal_px',
            id='unknown field',
        ),
        pytest.param(
            _set({'kind': 'wave'}, 'commands', 'target_grip.left'),
            "commands['target_grip.left'].kind: must be 'joints', 'pose' or 'grip'",
            id='unknown kind',
        ),
        pytest.param(
            _set({'arm': 'fake.xml'}, 'models', 'my engine'),
            "models: the key 'my engine': not an engine name of letters, digits and underscores",
            id='engine name with a space',
        ),
        pytest.param(
            _set('robot.arm', 'static_meta'),
            'static_meta: not an import path module:attr',
            id='static_meta not an import path',
        ),
        pytest.param(
            _set({'kind': 'grip'}, 'commands', 'target_grip.middle'),
            "commands['target_grip.middle']: not a command channel of this spec; its channels are robot_command.left, "
            'target_grip.left, robot_command.right, target_grip.right',
            id='command for no arm',
        ),
        pytest.param(
            _drop('commands', 'robot_command.right'),
            'commands: no robot_command.right; each arm needs one',
            id='no arm command',
        ),
        pytest.param(
            _set({'kind': 'grip'}, 'commands', 'robot_command.left'),
            "commands['robot_command.left']: the kind of a robot_command command is joints or pose, not grip",
            id='grip on robot_command',
        ),
        pytest.param(
            _set({'kind': 'pose'}, 'commands', 'target_grip.left'),
            "commands['target_grip.left']: the kind of a target_grip command is grip, not pose",
            id='pose on target_grip',
        ),
        pytest.param(
            _set('tip', 'commands', 'robot_command.right', 'site'),
            "commands['robot_command.right'].site: not a field of Command; its fields are kind",
            id='site on a command',
        ),
        pytest.param(
            _set({'isaac': 'remote.robolab.fake', 'gazebo': 'remote.gazebo.fake'}, 'descriptor'),
            [
                'descriptor: no descriptor for mujoco, which models has',
                'descriptor: a descriptor for gazebo, which models does not have',
            ],
            id='per-engine descriptor for an engine with no entry',
        ),
        pytest.param(
            _set({'isaac': 'remote.robolab.fake'}, 'descriptor'),
            'descriptor: no descriptor for mujoco, which models has',
            id='per-engine descriptor misses an engine',
        ),
        pytest.param(
            _set({'isaac': 'remote.robolab.fake', 'mujoco': ''}, 'descriptor'),
            'descriptor.mujoco: String should have at least 1 character',
            id='per-engine descriptor that is empty',
        ),
        pytest.param(
            _set({'isaac': 'left_link3'}, 'cameras', 'left_wrist_cam', 'parent'),
            'cameras.left_wrist_cam.parent: no name for mujoco, which models has',
            id='per-engine name misses an engine',
        ),
        pytest.param(
            _drop('models', 'isaac'),
            [
                'arms.left.site: a name for isaac, which models does not have',
                'arms.left.control_frame.pos: a position for isaac, which models does not have',
                'arms.right.site: a name for isaac, which models does not have',
                'cameras.left_wrist_cam.parent: a name for isaac, which models does not have',
                'cameras.left_wrist_cam.pos: a position for isaac, which models does not have',
                'cameras.left_wrist_cam.rot_wxyz: a rotation for isaac, which models does not have',
            ],
            id='per-engine name for an engine with no model',
        ),
        pytest.param(
            _set('exterior', 'cameras', 'top_cam', 'wire'),
            "cameras.top_cam.wire: 'exterior' does not start with 'image.'",
            id='wire without image prefix',
        ),
        pytest.param(
            _set(keys.EXTERIOR_IMAGE, 'cameras', 'left_wrist_cam', 'wire'),
            [
                f'cameras.top_cam.wire: another camera has the same wire {keys.EXTERIOR_IMAGE!r}',
                f'cameras.left_wrist_cam.wire: another camera has the same wire {keys.EXTERIOR_IMAGE!r}',
            ],
            id='same wire',
        ),
        pytest.param(
            _set([1.0, 1.0, 0.0, 0.0], 'cameras', 'top_cam', 'rot_wxyz'),
            'cameras.top_cam.rot_wxyz: the length of the quaternion is 1.4142, not 1',
            id='quaternion not unit',
        ),
        pytest.param(
            _set([float('nan'), 0.0, 0.0, 0.0], 'cameras', 'top_cam', 'rot_wxyz'),
            'cameras.top_cam.rot_wxyz: the length of the quaternion is nan, not 1',
            id='quaternion with nan',
        ),
        pytest.param(
            _set({'isaac': [0.0, 0.0, 0.05]}, 'cameras', 'left_wrist_cam', 'pos'),
            'cameras.left_wrist_cam.pos: no position for mujoco, which models has',
            id='per-engine pos misses an engine',
        ),
        pytest.param(
            _set({'isaac': [0.0, 0.0, 0.05], 'mujoco': [0.0, 0.05]}, 'cameras', 'left_wrist_cam', 'pos'),
            'cameras.left_wrist_cam.pos.mujoco: needs 3 numbers, not 2',
            id='per-engine pos with 2 numbers',
        ),
        pytest.param(
            _set('up', 'cameras', 'top_cam', 'pos'),
            'cameras.top_cam.pos: needs 3 numbers, or 3 numbers for each engine',
            id='pos that is not numbers',
        ),
        pytest.param(
            _set({'pos': [0.0, 0.0, 0.0]}, 'arms', 'right', 'control_frame'),
            'arms.right.control_frame.rot_wxyz: Field required',
            id='control frame without rotation',
        ),
        pytest.param(
            _set(
                {'isaac': [0.5, 0.5, -0.5, -0.5], 'mujoco': [1.0, 0.0, 1.0, 0.0]},
                'cameras',
                'left_wrist_cam',
                'rot_wxyz',
            ),
            'cameras.left_wrist_cam.rot_wxyz.mujoco: the length of the quaternion is 1.4142, not 1',
            id='per-engine camera quaternion not unit',
        ),
        pytest.param(
            _set(
                {'isaac': [1.0, 0.0, 0.0, 0.0], 'mujoco': [0.0, 0.0, 0.0, 0.0]},
                'arms',
                'left',
                'control_frame',
                'rot_wxyz',
            ),
            'arms.left.control_frame.rot_wxyz.mujoco: the length of the quaternion is 0.0000, not 1',
            id='control frame quaternion not unit',
        ),
        pytest.param(
            _set(['top_cam', 'right_wrist_cam'], 'camera_sets', 'top_and_wrist'),
            "camera_sets.top_and_wrist: no camera 'right_wrist_cam' in cameras",
            id='camera set names no camera',
        ),
        pytest.param(
            _set('positronic.drivers.roboarm.models:no_such_model', 'static_meta'),
            'static_meta: cannot import positronic.drivers.roboarm.models:no_such_model: module '
            "'positronic.drivers.roboarm.models' has no attribute 'no_such_model'",
            id='static_meta not found',
        ),
        pytest.param(
            _set('positronic.keys:GRIP', 'static_meta'),
            'static_meta: positronic.keys:GRIP is not a function',
            id='static_meta not a function',
        ),
    ],
)
def test_the_check_refuses_a_broken_spec(tmp_path, edit, problems):
    path = _write(tmp_path, edit)

    with pytest.raises(SpecError) as error:
        robot_spec.load(path)

    expected = [problems] if isinstance(problems, str) else problems
    assert error.value.problems == expected
    assert str(error.value).startswith(f'robot spec {path} has {len(expected)} problem(s):')


def test_a_spec_for_an_engine_that_positronic_does_not_know_passes_the_shared_check():
    class Gazebo:
        descriptor = 'fake.gazebo'
        models = {'gazebo': {'world': 'robot.sdf', 'joints': {'robot_command': ['shoulder', 'elbow']}}}
        arms = {'main': {'mount': [0.0, 0.0, 0.0], 'site': {'gazebo': 'tip'}}}
        commands = {'robot_command': {'kind': 'joints'}}

    spec = robot_spec.check(Gazebo(), 'Gazebo')

    assert tuple(spec.models) == ('gazebo',)
    assert robot_spec.engine_value(spec.arms['main'].site, 'gazebo') == 'tip'


def test_the_entry_of_an_outside_engine_gives_the_problem_of_its_own_missing_kind():
    class Sensor(Part):
        kind: str

    class GazeboModel(Part):
        sensors: dict[str, Sensor] = {}

    with pytest.raises(SpecError) as error:
        parse_entry(GazeboModel, {'sensors': {'wrist': {}}}, 'gazebo', 'gazebo.robot.yaml')

    assert error.value.problems == ['models.gazebo.sensors.wrist.kind: Field required']


def test_a_per_engine_value_gives_the_value_of_each_engine():
    spec = robot_spec.load(str(FAKE))
    camera = spec.cameras['left_wrist_cam']

    assert robot_spec.engine_value(camera.pos, MUJOCO) == (0.0, 0.05, 0.0)
    assert robot_spec.engine_value(camera.pos, ISAAC) == (0.0, 0.0, 0.05)
    assert robot_spec.engine_value(spec.cameras['top_cam'].pos, MUJOCO) == (0.0, 0.0, 1.0)


def test_a_per_engine_descriptor_gives_the_descriptor_of_each_engine(tmp_path):
    descriptors = {'isaac': 'remote.robolab.fake', 'mujoco': 'remote.mujoco.fake'}
    spec = robot_spec.load(_write(tmp_path, _set(descriptors, 'descriptor')))

    assert robot_spec.engine_value(spec.descriptor, ISAAC) == 'remote.robolab.fake'
    assert robot_spec.engine_value(spec.descriptor, MUJOCO) == 'remote.mujoco.fake'
    assert robot_spec.engine_value(robot_spec.load(str(FAKE)).descriptor, ISAAC) == 'fake.two_arm'


def test_relative_model_paths_start_at_the_directory_of_the_spec():
    assert model_directory(str(FAKE)) == FAKE.parent
    assert model_directory(ONE_ARM) == Path(fake_spec.__file__).parent


def test_the_check_reports_every_problem_of_a_spec(tmp_path):
    def edit(raw: dict[str, Any]) -> None:
        del raw['commands']['robot_command.right']
        raw['cameras']['top_cam']['wire'] = 'exterior'

    with pytest.raises(SpecError) as error:
        robot_spec.load(_write(tmp_path, edit))

    assert error.value.problems == [
        'commands: no robot_command.right; each arm needs one',
        "cameras.top_cam.wire: 'exterior' does not start with 'image.'",
    ]


def test_the_check_refuses_a_code_spec_that_misses_a_required_part():
    class NoCommands:
        descriptor = 'fake.no_commands'
        arms = fake_spec.OneArmSpec.arms

    with pytest.raises(SpecError) as error:
        robot_spec.check(NoCommands(), 'NoCommands')

    assert error.value.problems == ['commands: Field required']


def test_the_check_refuses_a_code_spec_with_a_value_that_is_not_valid():
    class NoDescriptor(fake_spec.OneArmSpec):
        descriptor = ''

    with pytest.raises(SpecError) as error:
        robot_spec.check(NoDescriptor(), 'NoDescriptor')

    assert error.value.problems == ['descriptor: String should have at least 1 character']


def test_a_one_arm_spec_refuses_a_channel_with_an_arm_name():
    class NamedChannel(fake_spec.OneArmSpec):
        commands = {'robot_command.main': fake_spec.OneArmSpec.commands['robot_command']}

    with pytest.raises(SpecError) as error:
        robot_spec.check(NamedChannel(), 'NamedChannel')

    assert error.value.problems == [
        "commands['robot_command.main']: not a command channel of this spec; its channels are robot_command, "
        'target_grip',
        'commands: no robot_command; each arm needs one',
    ]
