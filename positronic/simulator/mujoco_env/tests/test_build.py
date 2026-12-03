import inspect
import json
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import mujoco_menagerie
import numpy as np
import pytest
import yaml

from positronic.simulator import robot_spec
from positronic.simulator.env_server import protocol
from positronic.simulator.mujoco_env import build, mujoco_spec
from positronic.simulator.robot_spec import CommandKind, SpecError, spec_source
from positronic.simulator.robot_spec import spec as spec_module
from positronic.simulator.robot_spec.tests import fake_spec

FAKE = Path(fake_spec.__file__).with_name('fake.robot.yaml')
MODELS = FAKE.with_name('models')
ONE_ARM = 'positronic.simulator.robot_spec.tests.fake_spec:OneArmSpec'
# Every MuJoCo warning is an error here: an attach that drops or renames a part of a model warns.
pytestmark = pytest.mark.filterwarnings('error')

# Builds the fake spec with the build module and the spec module as flat files, as the MuJoCo env server does.
_BUILD_WITHOUT_POSITRONIC = """
import json
import sys
from pathlib import Path

import build
import spec

path = Path(sys.argv[1])
robot = build.build(spec.parse(spec.read(path), 'fake'), 'fake', path.parent)
model = robot.scene.compile()
positronic = sorted(name for name in sys.modules if name.partition('.')[0] == 'positronic')
print(json.dumps({'actuators': [model.actuator(i).name for i in range(model.nu)], 'positronic': positronic}))
"""


def _write_spec(tmp_path: Path, edit: Callable[[dict[str, Any]], Any] = lambda raw: None) -> str:
    raw = yaml.safe_load(FAKE.read_text())
    edit(raw)
    if not (tmp_path / 'models').exists():
        shutil.copytree(MODELS, tmp_path / 'models')
    path = tmp_path / 'edited.robot.yaml'
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return str(path)


def _edit_model(tmp_path: Path, name: str, old: str, new: str) -> None:
    path = tmp_path / 'models' / name
    if not (tmp_path / 'models').exists():
        shutil.copytree(MODELS, tmp_path / 'models')
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


def _build(name: str) -> build.Robot:
    return build.build(robot_spec.load(name), name, spec_source.model_directory(name))


def _compiled(robot: build.Robot) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = robot.scene.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    return model, data


def test_the_two_arm_spec_builds_each_arm_and_gripper_with_its_prefix():
    robot = _build(str(FAKE))
    model, _ = _compiled(robot)

    assert [model.body(i).name for i in range(model.nbody)] == [
        'world',
        'root',
        *('left_base', 'left_link_1', 'left_link_2', 'left_link_3', 'left_gripper/base', 'left_gripper/finger'),
        *('right_base', 'right_link_1', 'right_link_2', 'right_link_3', 'right_gripper/base', 'right_gripper/finger'),
    ]
    assert robot.bindings == {
        'robot_command.left': build.Binding(
            CommandKind.JOINTS,
            'left_gripper/pinch',
            ('left_joint1', 'left_joint2', 'left_joint3'),
            ('left_joint1', 'left_joint2', 'left_joint3'),
        ),
        'target_grip.left': build.Binding(CommandKind.GRIP, 'left_gripper/pinch', ('left_gripper/fingers',), (None,)),
        'robot_command.right': build.Binding(
            CommandKind.POSE,
            'right_gripper/pinch',
            ('right_joint1', 'right_joint2', 'right_joint3'),
            ('right_joint1', 'right_joint2', 'right_joint3'),
        ),
        'target_grip.right': build.Binding(
            CommandKind.GRIP, 'right_gripper/pinch', ('right_gripper/fingers',), (None,)
        ),
    }
    for binding in robot.bindings.values():
        assert model.site(binding.site) is not None
        assert all(model.actuator(name) is not None for name in binding.actuators)
        assert all(model.joint(name) is not None for name in binding.joints if name is not None)


def test_the_one_arm_spec_builds_its_arm_under_the_arm_name_with_no_warning(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # MuJoCo writes each warning to MUJOCO_LOG.TXT in the current directory
    robot = _build(ONE_ARM)
    model, _ = _compiled(robot)

    assert [model.body(i).name for i in range(model.nbody)] == [
        *('world', 'root', 'main/base', 'main/link_1', 'main/link_2', 'main/link_3')
    ]
    assert robot.bindings == {
        'robot_command': build.Binding(
            CommandKind.POSE,
            'main/tip',
            ('main/joint1', 'main/joint2', 'main/joint3'),
            ('main/joint1', 'main/joint2', 'main/joint3'),
        )
    }
    assert not (tmp_path / 'MUJOCO_LOG.TXT').exists()


def test_each_arm_base_is_at_its_mount_moved_by_the_model_base():
    spec = robot_spec.load(str(FAKE))
    model, data = _compiled(_build(str(FAKE)))

    mujoco_entry = mujoco_spec.entry(spec, str(FAKE))
    assert mujoco_entry.base is not None
    root, base = np.array(spec.root_in_rig_world), np.array(mujoco_entry.base.pos)
    np.testing.assert_allclose(data.body('root').xpos, root)
    for name, arm in spec.arms.items():
        prefix = mujoco_entry.arms[name].prefix
        np.testing.assert_allclose(data.body(f'{prefix}base').xpos, root + np.array(arm.mount) + base, atol=1e-9)
        np.testing.assert_allclose(data.body(f'{prefix}base').xquat, (1.0, 0.0, 0.0, 0.0), atol=1e-9, err_msg=name)


def test_a_rotated_model_base_turns_the_arm(tmp_path):
    quarter = [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
    path = _write_spec(tmp_path, lambda raw: raw['models']['mujoco']['base'].update(rot_wxyz=quarter))

    _, data = _compiled(_build(path))

    np.testing.assert_allclose(data.body('left_base').xquat, quarter, atol=1e-9)


def test_the_gripper_is_at_the_attach_to_site_of_its_arm():
    _, data = _compiled(_build(str(FAKE)))

    for prefix in ('left_', 'right_'):
        np.testing.assert_allclose(data.body(f'{prefix}gripper/base').xpos, data.site(f'{prefix}tip').xpos, atol=1e-9)


def test_the_gripper_has_the_axes_of_the_attach_to_site_without_a_rotation():
    _, data = _compiled(_build(str(FAKE)))

    for prefix in ('left_', 'right_'):
        np.testing.assert_allclose(
            data.body(f'{prefix}gripper/base').xmat, data.site(f'{prefix}tip').xmat, atol=1e-9, err_msg=prefix
        )


def test_a_rotated_gripper_turns_at_the_attach_to_site(tmp_path):
    quarter = [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
    path = _write_spec(tmp_path, lambda raw: raw['models']['mujoco']['gripper'].update(rot_wxyz=quarter))

    _, data = _compiled(_build(path))

    for prefix in ('left_', 'right_'):
        site, gripper = data.site(f'{prefix}tip'), data.body(f'{prefix}gripper/base')
        turn = np.zeros(9)
        mujoco.mju_quat2Mat(turn, np.array(quarter))
        np.testing.assert_allclose(gripper.xpos, site.xpos, atol=1e-9, err_msg=prefix)
        np.testing.assert_allclose(gripper.xmat.reshape(3, 3), site.xmat.reshape(3, 3) @ turn.reshape(3, 3), atol=1e-9)


def test_each_camera_has_its_pose_in_its_parent_and_the_fovy_of_its_focal_length():
    spec = robot_spec.load(str(FAKE))
    model, _ = _compiled(_build(str(FAKE)))

    for key, parent in (('top_cam', 'root'), ('left_wrist_cam', 'left_link_3')):
        camera, expected = model.camera(f'camera/{key}'), spec.cameras[key]
        width, height = expected.size
        assert model.body(camera.bodyid[0]).name == parent
        np.testing.assert_allclose(camera.pos, robot_spec.engine_value(expected.pos, mujoco_spec.ENGINE))
        np.testing.assert_allclose(
            camera.quat, robot_spec.engine_value(expected.rot_wxyz, mujoco_spec.ENGINE), atol=1e-6
        )
        # The focal length in pixels of a pinhole camera with this vertical field of view.
        focal_px = height / 2.0 / math.tan(math.radians(model.cam_fovy[camera.id]) / 2.0)
        assert focal_px == pytest.approx(expected.focal_px)
        assert tuple(model.cam_resolution[camera.id]) == (width, height)


def test_the_build_puts_the_robot_in_the_scene_it_is_given():
    scene = mujoco.MjSpec()
    scene.worldbody.add_body(name='table').add_geom(size=(0.5, 0.5, 0.02), type=mujoco.mjtGeom.mjGEOM_BOX)

    model, _ = _compiled(build.build(robot_spec.load(str(FAKE)), str(FAKE), MODELS.parent, scene))

    assert model.body('table') is not None
    assert model.body('left_gripper/base') is not None


def _gravcomp(model: mujoco.MjModel) -> dict[str, float]:
    return {model.body(i).name: float(model.body_gravcomp[i]) for i in range(model.nbody)}


def test_the_build_compensates_gravity_on_each_arm_and_gripper_body_and_not_on_the_scene_objects():
    scene = mujoco.MjSpec()
    cube = scene.worldbody.add_body(name='cube', pos=(0.3, 0.0, 0.05))
    cube.add_freejoint()
    cube.add_geom(size=(0.02, 0.02, 0.02), type=mujoco.mjtGeom.mjGEOM_BOX, mass=0.05)

    model, _ = _compiled(build.build(robot_spec.load(str(FAKE)), str(FAKE), MODELS.parent, scene))

    gravcomp = _gravcomp(model)
    assert {name: gravcomp.pop(name) for name in ('world', 'cube', 'root')} == {'world': 0.0, 'cube': 0.0, 'root': 0.0}
    assert len(gravcomp) == 12
    assert set(gravcomp.values()) == {1.0}


def test_a_model_that_sets_gravcomp_on_a_body_keeps_its_values(tmp_path):
    _edit_model(
        tmp_path,
        'fake_arm.xml',
        '<body name="link_2" pos="0 0 0.1">',
        '<body name="link_2" pos="0 0 0.1" gravcomp="0.5">',
    )

    model, _ = _compiled(_build(_write_spec(tmp_path)))

    gravcomp = _gravcomp(model)
    assert [gravcomp[f'left_{name}'] for name in ('base', 'link_1', 'link_2', 'link_3')] == [0.0, 0.0, 0.5, 0.0]
    assert [gravcomp[f'left_gripper/{name}'] for name in ('base', 'finger')] == [1.0, 1.0]


def test_the_scene_takes_the_option_values_of_each_model():
    scene = mujoco.MjSpec()
    scene.option.integrator = mujoco.mjtIntegrator.mjINT_RK4

    model, _ = _compiled(build.build(robot_spec.load(str(FAKE)), str(FAKE), MODELS.parent, scene))

    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST  # from the arm model
    assert (model.opt.cone, model.opt.impratio) == (mujoco.mjtCone.mjCONE_ELLIPTIC, 10.0)  # from the gripper model


def test_the_scene_takes_each_kind_of_option_value_that_a_model_gives(tmp_path):
    _edit_model(
        tmp_path,
        'fake_arm.xml',
        '<option integrator="implicitfast"/>',
        '<option integrator="implicitfast" timestep="0.001" gravity="0 0 -1" sdf_iterations="3">'
        '<flag contact="disable"/></option>',
    )

    model, _ = _compiled(_build(_write_spec(tmp_path)))

    assert (model.opt.timestep, model.opt.integrator, model.opt.sdf_iterations) == (0.001, 3, 3)
    np.testing.assert_array_equal(model.opt.gravity, (0.0, 0.0, -1.0))
    assert model.opt.disableflags == mujoco.mjtDisableBit.mjDSBL_CONTACT


_ARM_OPTION = '<option integrator="implicitfast"/>'
_GRIPPER_OPTION = '<option cone="elliptic" impratio="10"/>'


def _scene_with_options(tmp_path: Path, arm_option: str, scene: mujoco.MjSpec | None = None) -> mujoco.MjModel:
    """The compiled scene of the two-arm spec when its arm model gives ``arm_option`` and its gripper model none."""
    _edit_model(tmp_path, 'fake_arm.xml', _ARM_OPTION, arm_option)
    _edit_model(tmp_path, 'fake_gripper.xml', _GRIPPER_OPTION, '')
    path = _write_spec(tmp_path)
    model, _ = _compiled(build.build(robot_spec.load(path), path, spec_source.model_directory(path), scene))
    return model


# A value of each option field that is not a field of bits, as the model file writes it.
_OPTION_VALUES = {
    'timestep': '0.001',
    'impratio': '5',
    'tolerance': '1e-6',
    'ls_tolerance': '0.02',
    'noslip_tolerance': '1e-5',
    'ccd_tolerance': '1e-5',
    'sleep_tolerance': '1e-2',
    'gravity': '0 0 -1',
    'wind': '1 0 0',
    'magnetic': '0 1 0',
    'density': '1',
    'viscosity': '1',
    'o_margin': '0.1',
    'o_solref': '0.03 1',
    'o_solimp': '0.8 0.9 0.01 0.5 2',
    'o_friction': '0.5 0.5 0.01 0.001 0.001',
    'integrator': 'RK4',
    'cone': 'elliptic',
    'jacobian': 'sparse',
    'solver': 'CG',
    'iterations': '5',
    'ls_iterations': '5',
    'noslip_iterations': '3',
    'ccd_iterations': '3',
    'sdf_initpoints': '5',
    'sdf_iterations': '5',
}


@pytest.mark.parametrize('field', list(_OPTION_VALUES))
def test_the_scene_takes_an_option_field_that_a_model_gives_and_keeps_each_other_option(tmp_path, field):
    option = f'<option {field}="{_OPTION_VALUES[field]}"/>'

    model = _scene_with_options(tmp_path, option)

    alone = mujoco.MjSpec.from_string(f'<mujoco>{option}</mujoco>').compile()
    for name in (*_OPTION_VALUES, 'disableflags', 'enableflags', 'disableactuator'):
        np.testing.assert_array_equal(getattr(model.opt, name), getattr(alone.opt, name), err_msg=name)


def test_the_scene_takes_each_flag_and_actuator_group_that_a_model_gives_and_keeps_each_other_bit(tmp_path):
    disable, enable = mujoco.mjtDisableBit, mujoco.mjtEnableBit
    scene = mujoco.MjSpec()
    scene.option.disableflags = disable.mjDSBL_GRAVITY.value | disable.mjDSBL_WARMSTART.value
    scene.option.enableflags = enable.mjENBL_OVERRIDE.value
    scene.option.disableactuator = 1 << 3
    option = '<option actuatorgroupdisable="1 2"><flag contact="disable" gravity="enable" energy="enable"/></option>'

    model = _scene_with_options(tmp_path, option, scene)

    assert model.opt.disableflags == disable.mjDSBL_CONTACT.value | disable.mjDSBL_WARMSTART.value
    assert model.opt.enableflags == enable.mjENBL_OVERRIDE.value | enable.mjENBL_ENERGY.value
    assert model.opt.disableactuator == 1 << 1 | 1 << 2 | 1 << 3


@pytest.mark.parametrize(
    ('arm_option', 'gripper_option', 'problem'),
    [
        pytest.param(
            _ARM_OPTION,
            '<option cone="elliptic" impratio="10" integrator="RK4"/>',
            'the model gives the option integrator RK4, and the model of models.mujoco.arm gives integrator '
            'implicitfast',
            id='enum',
        ),
        pytest.param(
            '<option integrator="implicitfast"><flag contact="disable"/></option>',
            '<option cone="elliptic" impratio="10"><flag contact="enable"/></option>',
            'the model gives the option disableflags mjDSBL_CONTACT = 0, and the model of models.mujoco.arm gives '
            'disableflags mjDSBL_CONTACT = 1',
            id='bit',
        ),
    ],
)
def test_the_model_check_refuses_two_models_that_give_an_option_different_values(
    tmp_path, arm_option, gripper_option, problem
):
    _edit_model(tmp_path, 'fake_arm.xml', _ARM_OPTION, arm_option)
    _edit_model(tmp_path, 'fake_gripper.xml', _GRIPPER_OPTION, gripper_option)

    with pytest.raises(SpecError) as error:
        _build(_write_spec(tmp_path))

    assert error.value.problems == [
        f'models.mujoco.gripper.model: {problem}; the scene has one value of each option, so the two models cannot be '
        'used together'
    ]


# Each value of an option field of an enum, as the model file writes it, in the order of the enum.
_ENUM_WORDS = {
    'integrator': ('Euler', 'RK4', 'implicit', 'implicitfast', 'discrete'),
    'cone': ('pyramidal', 'elliptic'),
    'jacobian': ('dense', 'sparse', 'auto'),
    'solver': ('PGS', 'CG', 'Newton'),
}


@pytest.mark.parametrize(
    ('field', 'enum'),
    [
        ('integrator', mujoco.mjtIntegrator),
        ('cone', mujoco.mjtCone),
        ('jacobian', mujoco.mjtJacobian),
        ('solver', mujoco.mjtSolver),
    ],
)
def test_the_enum_words_of_the_tests_are_every_value_of_the_enum_in_order(field, enum):
    options = [
        mujoco.MjSpec.from_string(f'<mujoco><option {field}="{word}"/></mujoco>').option for word in _ENUM_WORDS[field]
    ]

    assert [getattr(option, field) for option in options] == [member.value for member in enum.__members__.values()]


@pytest.mark.parametrize(('field', 'word'), [(field, word) for field, words in _ENUM_WORDS.items() for word in words])
def test_a_problem_names_the_value_of_an_enum_option_as_the_model_file_writes_it(tmp_path, field, word):
    other = next(each for each in _ENUM_WORDS[field] if each != word)
    _edit_model(tmp_path, 'fake_arm.xml', _ARM_OPTION, f'<option {field}="{other}"/>')
    _edit_model(tmp_path, 'fake_gripper.xml', _GRIPPER_OPTION, f'<option {field}="{word}"/>')

    with pytest.raises(SpecError) as error:
        _build(_write_spec(tmp_path))

    assert error.value.problems == [
        f'models.mujoco.gripper.model: the model gives the option {field} {word}, and the model of models.mujoco.arm '
        f'gives {field} {other}; the scene has one value of each option, so the two models cannot be used together'
    ]


def _set(value: Any, *path: str) -> Callable[[dict[str, Any]], None]:
    def edit(raw: dict[str, Any]) -> None:
        for part in path[:-1]:
            raw = raw[part]
        raw[path[-1]] = value

    return edit


def _drop(*path: str) -> Callable[[dict[str, Any]], None]:
    def edit(raw: dict[str, Any]) -> None:
        for part in path[:-1]:
            raw = raw[part]
        del raw[path[-1]]

    return edit


_ENTRY = ('models', 'mujoco')


def test_the_mujoco_entry_of_the_fake_spec_has_every_part():
    entry = mujoco_spec.entry(robot_spec.load(str(FAKE)), str(FAKE))

    assert entry.base == mujoco_spec.Frame(pos=(0.0, 0.0, 0.01), rot_wxyz=(1.0, 0.0, 0.0, 0.0))
    assert entry.gripper == mujoco_spec.MujocoGripper(model=Path('models/fake_gripper.xml'), attach_to='tip')
    assert entry.arms['left'].prefix == 'left_'
    assert entry.commands['robot_command.left'].actuators == ('joint1', 'joint2', 'joint3')
    assert entry.commands['target_grip.left'].closed == 255


def test_a_code_spec_with_a_mujoco_command_object_loads_the_fields_of_its_kind():
    @dataclass(frozen=True)
    class Joints:
        actuators: tuple[str, ...] = ('joint1', 'joint2', 'joint3')
        actuator: str | None = None
        closed: float | None = None

    @dataclass(frozen=True)
    class Entry:
        arm: str = 'models/fake_arm.xml'
        commands = {'robot_command': Joints()}

    class ObjectEntry(fake_spec.OneArmSpec):
        models = {mujoco_spec.ENGINE: Entry()}
        commands = {'robot_command': robot_spec.Command(kind=CommandKind.JOINTS)}

    entry = mujoco_spec.entry(robot_spec.check(ObjectEntry(), 'ObjectEntry'), 'ObjectEntry')

    assert entry.commands['robot_command'].actuators == ('joint1', 'joint2', 'joint3')


def test_the_fields_of_each_kind_of_command_are_the_fields_of_a_mujoco_command():
    assert sorted(field for fields in mujoco_spec.COMMAND_FIELDS.values() for field in fields) == sorted(
        mujoco_spec.MujocoCommand.model_fields
    )
    assert set(mujoco_spec.COMMAND_FIELDS) == set(CommandKind)


@pytest.mark.parametrize(
    ('edit', 'problems'),
    [
        pytest.param(
            _set(255, *_ENTRY, 'commands', 'robot_command.left', 'closed'),
            "models.mujoco.commands['robot_command.left'].closed: not a field of a joints command; its fields are "
            'actuators',
            id='field of another kind',
        ),
        pytest.param(
            _set({'actuator': 'fingers'}, *_ENTRY, 'commands', 'robot_command.right'),
            "models.mujoco.commands['robot_command.right'].actuator: not a field of a pose command; it takes no field",
            id='field on a pose command',
        ),
        pytest.param(
            _set('tip', *_ENTRY, 'commands', 'robot_command.left', 'site'),
            "models.mujoco.commands['robot_command.left'].site: not a field of MujocoCommand; its fields are "
            'actuators, actuator, closed',
            id='unknown field of a command',
        ),
        pytest.param(
            _drop(*_ENTRY, 'commands', 'robot_command.left', 'actuators'),
            "models.mujoco.commands['robot_command.left']: mujoco needs actuators for a joints command",
            id='mujoco joints without actuators',
        ),
        pytest.param(
            _drop(*_ENTRY, 'commands', 'target_grip.right'),
            "models.mujoco.commands['target_grip.right']: mujoco needs actuator for a grip command",
            id='mujoco grip without actuator',
        ),
        pytest.param(
            _set(['joint1', 'joint2', 'joint1'], *_ENTRY, 'commands', 'robot_command.left', 'actuators'),
            "models.mujoco.commands['robot_command.left'].actuators: 'joint1' is given 2 times; each joint needs its "
            'own actuator',
            id='joint actuator twice',
        ),
        pytest.param(
            _set('joint3', *_ENTRY, 'commands', 'target_grip.left', 'actuator'),
            "models.mujoco.commands['target_grip.left'].actuator: 'joint3' is also an actuator of robot_command.left",
            id='grip actuator that is a joint actuator',
        ),
        pytest.param(
            _set({'prefix': 'middle_'}, *_ENTRY, 'arms', 'middle'),
            'models.mujoco.arms.middle: not an arm of this spec; its arms are left, right',
            id='arm that the spec does not have',
        ),
        pytest.param(
            _set({'actuator': 'fingers'}, *_ENTRY, 'commands', 'target_grip.middle'),
            "models.mujoco.commands['target_grip.middle']: not a command channel of this spec; its channels are "
            'robot_command.left, target_grip.left, robot_command.right, target_grip.right',
            id='command that the spec does not have',
        ),
        pytest.param(
            _set({'terms': 'left_arm'}, *_ENTRY, 'commands', 'robot_command.left'),
            [
                "models.mujoco.commands['robot_command.left'].terms: not a field of MujocoCommand; its fields are "
                'actuators, actuator, closed'
            ],
            id='field of another engine',
        ),
        pytest.param(
            _set('left_', *_ENTRY, 'arms', 'right', 'prefix'),
            "models.mujoco.arms: left and right have the prefix 'left_'; MuJoCo needs a different prefix for each arm",
            id='same prefix',
        ),
        pytest.param(
            lambda raw: [
                raw['models']['mujoco']['arms'].pop('left'),
                raw['models']['mujoco']['arms']['right'].update(prefix='left/'),
            ],
            "models.mujoco.arms: left and right have the prefix 'left/'; MuJoCo needs a different prefix for each arm",
            id='no prefix and a prefix of the name of another arm',
        ),
        pytest.param(
            _set('', *_ENTRY, 'arms', 'left', 'prefix'),
            "models.mujoco.arms.left.prefix: is empty; leave out prefix to use 'left/', or give one that is not empty "
            '(MuJoCo 4 warns at each attach with an empty prefix)',
            id='empty prefix',
        ),
        pytest.param(
            _set({'left': {'prefix': ''}, 'right': {'prefix': ''}}, *_ENTRY, 'arms'),
            [
                "models.mujoco.arms.left.prefix: is empty; leave out prefix to use 'left/', or give one that is not "
                'empty (MuJoCo 4 warns at each attach with an empty prefix)',
                "models.mujoco.arms.right.prefix: is empty; leave out prefix to use 'right/', or give one that is not "
                'empty (MuJoCo 4 warns at each attach with an empty prefix)',
            ],
            id='two empty prefixes',
        ),
        pytest.param(
            _set([1.0, 0.0, 0.0, 1.0], *_ENTRY, 'base', 'rot_wxyz'),
            'models.mujoco.base.rot_wxyz: the length of the quaternion is 1.4142, not 1',
            id='base quaternion not unit',
        ),
        pytest.param(
            _set([1.0, 0.0, 0.0, 1.0], *_ENTRY, 'gripper', 'rot_wxyz'),
            'models.mujoco.gripper.rot_wxyz: the length of the quaternion is 1.4142, not 1',
            id='gripper quaternion not unit',
        ),
        pytest.param(
            _set({'pos': {'mujoco': [0.0, 0.0, 0.01]}}, *_ENTRY, 'base'),
            'models.mujoco.base.pos: needs 3 numbers; it takes no value for each engine',
            id='per-engine base',
        ),
    ],
)
def test_the_mujoco_check_refuses_a_broken_mujoco_entry(tmp_path, edit, problems):
    path = _write_spec(tmp_path, edit)
    spec = robot_spec.load(path)

    with pytest.raises(SpecError) as error:
        mujoco_spec.entry(spec, path)

    assert error.value.problems == ([problems] if isinstance(problems, str) else problems)


def test_a_base_without_rotation_has_the_identity_rotation():
    assert mujoco_spec.Frame(pos=(0.0, 0.0, 0.0095)).rot_wxyz == (1.0, 0.0, 0.0, 0.0)


def test_a_gripper_without_rotation_has_the_identity_rotation():
    assert mujoco_spec.MujocoGripper(model=Path('2f85.xml'), attach_to='flange').rot_wxyz == (1.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    ('edit', 'problems'),
    [
        pytest.param(
            _set({'isaac': 'left_tip', 'mujoco': 'no_site'}, 'arms', 'left', 'site'),
            "arms.left.site: no site 'no_site' in the arm model or the gripper model; the spec gives a name in the "
            'model file, before the prefix',
            id='no site',
        ),
        pytest.param(
            _set(['joint1', 'joint2', 'joint9'], 'models', 'mujoco', 'commands', 'robot_command.left', 'actuators'),
            "models.mujoco.commands['robot_command.left'].actuators: no actuator 'joint9' in the arm model or the "
            'gripper model; '
            'the spec gives a name in the model file, before the prefix',
            id='no joint actuator',
        ),
        pytest.param(
            _set('no_fingers', 'models', 'mujoco', 'commands', 'target_grip.right', 'actuator'),
            "models.mujoco.commands['target_grip.right'].actuator: no actuator 'no_fingers' in the arm model or the "
            'gripper model; the spec gives a name in the model file, before the prefix',
            id='no grip actuator',
        ),
        pytest.param(
            _set(['joint2', 'joint1', 'joint3'], 'models', 'mujoco', 'commands', 'robot_command.left', 'actuators'),
            "models.mujoco.commands['robot_command.left'].actuators: lists joint2, joint1, joint3; the position "
            'actuators of the arm model, less the grip actuator, are joint1, joint2, joint3, in this order',
            id='joints out of model order',
        ),
        pytest.param(
            _set(['joint1', 'joint2'], 'models', 'mujoco', 'commands', 'robot_command.left', 'actuators'),
            "models.mujoco.commands['robot_command.left'].actuators: lists joint1, joint2; the position actuators "
            'of the arm model, less the grip actuator, are joint1, joint2, joint3, in this order',
            id='joint missing',
        ),
        pytest.param(
            _set('no_site', 'models', 'mujoco', 'gripper', 'attach_to'),
            "models.mujoco.gripper.attach_to: no site 'no_site' in the arm model; the spec gives a name in the "
            'model file, before the prefix',
            id='no attach_to site',
        ),
        pytest.param(
            _set('pinch', 'models', 'mujoco', 'gripper', 'attach_to'),
            "models.mujoco.gripper.attach_to: no site 'pinch' in the arm model; the spec gives a name in the model "
            'file, before the prefix',
            id='attach_to site of the gripper',
        ),
        pytest.param(
            _set('models/no_such_arm.xml', 'models', 'mujoco', 'arm'),
            'models.mujoco.arm: MuJoCo cannot load',
            id='no arm model file',
        ),
        pytest.param(
            _set('menagerie/no_such_robot/robot.xml', 'models', 'mujoco', 'arm'),
            "models.mujoco.arm: Unknown robot 'no_such_robot'",
            id='no Menagerie model',
        ),
        pytest.param(
            _set({'isaac': 'left_link3', 'mujoco': 'left_link_9'}, 'cameras', 'left_wrist_cam', 'parent'),
            "cameras.left_wrist_cam.parent: no body 'left_link_9' in the scene with the arms attached; the spec "
            'gives the full name in the built scene, with the prefix',
            id='no camera parent',
        ),
        pytest.param(
            _set({'isaac': 'left_link3', 'mujoco': 'link_3'}, 'cameras', 'left_wrist_cam', 'parent'),
            "cameras.left_wrist_cam.parent: no body 'link_3' in the scene with the arms attached; the spec gives "
            "the full name in the built scene, with the prefix, such as 'left_link_3' or 'right_link_3'",
            id='camera parent without the prefix',
        ),
    ],
)
def test_the_model_check_refuses_a_spec_that_its_models_break(tmp_path, edit, problems):
    path = _write_spec(tmp_path, edit)

    with pytest.raises(SpecError) as error:
        _build(path)

    expected = [problems] if isinstance(problems, str) else problems
    assert len(error.value.problems) == len(expected)
    for problem, start in zip(error.value.problems, expected, strict=True):
        assert problem.startswith(start)
    assert str(error.value).startswith(f'robot spec {path} has {len(expected)} problem(s):')


def test_the_model_check_reports_a_menagerie_model_that_does_not_download(tmp_path, monkeypatch):
    monkeypatch.setenv('MENAGERIE_CACHE_DIR', str(tmp_path / 'cache'))
    monkeypatch.setenv('MENAGERIE_BASE_URL', (tmp_path / 'no_archives').as_uri())
    monkeypatch.delenv('MENAGERIE_ROOT', raising=False)
    path = _write_spec(tmp_path, _set('menagerie/franka_fr3/fr3.xml', 'models', 'mujoco', 'arm'))

    with pytest.raises(SpecError) as error:
        _build(path)

    [problem] = error.value.problems
    assert problem.startswith(f'models.mujoco.arm: {(tmp_path / "no_archives").as_uri()}/franka_fr3-')
    assert problem.endswith(': not found')


def test_the_model_check_refuses_a_site_in_both_models(tmp_path):
    _edit_model(tmp_path, 'fake_arm.xml', '<site name="tip"', '<site name="pinch"/>\n            <site name="tip"')

    with pytest.raises(SpecError) as error:
        _build(_write_spec(tmp_path))

    assert error.value.problems == [
        f"arms.{arm}.site: the site 'pinch' is in the arm model and in the gripper model; it must be in one"
        for arm in ('left', 'right')
    ]


def test_the_model_check_refuses_an_actuator_in_both_models(tmp_path):
    _edit_model(tmp_path, 'fake_arm.xml', '</actuator>', '  <motor name="fingers" joint="joint3"/>\n  </actuator>')

    with pytest.raises(SpecError) as error:
        _build(_write_spec(tmp_path))

    assert error.value.problems == [
        f"models.mujoco.commands['target_grip.{arm}'].actuator: the actuator 'fingers' is in the arm model and in "
        'the gripper model; it must be in one'
        for arm in ('left', 'right')
    ]


def test_the_model_check_refuses_a_grip_actuator_without_an_affine_bias(tmp_path):
    _edit_model(tmp_path, 'fake_gripper.xml', 'biastype="affine"', 'biastype="none"')

    with pytest.raises(SpecError) as error:
        _build(_write_spec(tmp_path))

    assert error.value.problems == [
        f"models.mujoco.commands['target_grip.{arm}'].actuator: the actuator 'fingers' has no affine bias"
        for arm in ('left', 'right')
    ]


def test_the_model_check_refuses_a_grip_actuator_without_a_control_range(tmp_path):
    _edit_model(tmp_path, 'fake_gripper.xml', 'ctrlrange="0 255" ', '')

    with pytest.raises(SpecError) as error:
        _build(_write_spec(tmp_path))

    assert error.value.problems == [
        f"models.mujoco.commands['target_grip.{arm}'].actuator: the actuator 'fingers' has no control range, and a "
        'grip scales onto that range'
        for arm in ('left', 'right')
    ]


def test_the_joints_of_an_arm_are_its_position_actuators_and_not_a_motor(tmp_path):
    _edit_model(
        tmp_path, 'fake_arm.xml', '</actuator>', '  <motor name="joint3_torque" joint="joint3"/>\n  </actuator>'
    )

    robot = _build(_write_spec(tmp_path))

    assert robot.bindings['robot_command.right'].actuators == ('right_joint1', 'right_joint2', 'right_joint3')


@pytest.mark.parametrize(
    'actuator',
    [
        '<intvelocity name="joint3_integral" joint="joint3" kp="50" actrange="-1 1"/>',
        '<general name="joint3_damper" joint="joint3" gainprm="0" biastype="affine" biasprm="0 0 -5"/>',
    ],
    ids=['integrator', 'no_gain'],
)
def test_an_actuator_whose_control_value_sets_no_position_of_its_joint_is_not_a_joint_of_the_arm(tmp_path, actuator):
    _edit_model(tmp_path, 'fake_arm.xml', '</actuator>', f'  {actuator}\n  </actuator>')

    robot = _build(_write_spec(tmp_path))

    assert robot.bindings['robot_command.right'].actuators == ('right_joint1', 'right_joint2', 'right_joint3')


@pytest.mark.parametrize(
    'actuator',
    [
        '<position name="joint3" joint="joint3" kp="50" kv="5" ctrlrange="-2 2" timeconst="0.01"/>',
        '<position name="joint3" joint="joint3" kp="50" kv="5" ctrlrange="-4 4" gear="2"/>',
        '<general name="joint3" joint="joint3" gainprm="50" biastype="affine" biasprm="0.1 -50 -5" ctrlrange="-2 2"/>',
    ],
    ids=['time_constant', 'gear', 'bias_offset'],
)
def test_a_position_actuator_with_a_filter_a_gear_or_a_bias_offset_is_a_joint_of_the_arm(tmp_path, actuator):
    joint3 = '<position name="joint3" joint="joint3" kp="50" kv="5" ctrlrange="-2 2"/>'
    _edit_model(tmp_path, 'fake_arm.xml', joint3, actuator)

    robot = _build(_write_spec(tmp_path))

    assert robot.bindings['robot_command.right'].actuators == ('right_joint1', 'right_joint2', 'right_joint3')


def test_a_pose_arm_drives_its_arm_actuators_when_the_gripper_model_has_an_actuator_of_the_same_name(tmp_path):
    _edit_model(
        tmp_path, 'fake_gripper.xml', '</actuator>', '  <position name="joint1" joint="finger" kp="10"/>\n  </actuator>'
    )

    def edit(raw: dict[str, Any]) -> None:
        raw['commands']['robot_command.left'] = {'kind': 'pose'}
        del raw['models']['mujoco']['commands']['robot_command.left']

    robot = _build(_write_spec(tmp_path, edit))

    for arm in ('left', 'right'):
        binding = robot.bindings[f'robot_command.{arm}']
        assert binding.actuators == tuple(f'{arm}_joint{i}' for i in (1, 2, 3))
        assert binding.joints == binding.actuators


def test_the_model_check_refuses_a_pose_arm_with_a_position_actuator_that_has_no_name(tmp_path):
    _edit_model(tmp_path, 'fake_arm.xml', '</actuator>', '  <position joint="joint3" kp="50"/>\n  </actuator>')

    def edit(raw: dict[str, Any]) -> None:
        raw['commands']['robot_command.left'] = {'kind': 'pose'}
        del raw['models']['mujoco']['commands']['robot_command.left']

    with pytest.raises(SpecError) as error:
        _build(_write_spec(tmp_path, edit))

    assert error.value.problems == [
        f"commands['robot_command.{arm}']: a pose command drives the position actuators of the arm model, and one of "
        'them has no name; name it in the arm model'
        for arm in ('left', 'right')
    ]


def test_the_model_check_refuses_a_pose_arm_without_a_position_actuator(tmp_path):
    _edit_model(tmp_path, 'fake_arm.xml', '<position', '<motor')
    _edit_model(tmp_path, 'fake_arm.xml', ' kp="50" kv="5"', '')

    def edit(raw: dict[str, Any]) -> None:
        raw['commands']['robot_command.left'] = {'kind': 'pose'}
        del raw['models']['mujoco']['commands']['robot_command.left']

    path = _write_spec(tmp_path, edit)

    with pytest.raises(SpecError) as error:
        _build(path)

    assert error.value.problems == [
        f"commands['robot_command.{arm}']: a pose command drives the position actuators of the arm model, less the "
        'grip actuator, and the arm model has none'
        for arm in ('left', 'right')
    ]


def test_the_build_refuses_a_spec_without_a_mujoco_model():
    class NoModels(fake_spec.OneArmSpec):
        models = {}

    spec = robot_spec.check(NoModels(), 'NoModels')

    with pytest.raises(SpecError) as error:
        build.build(spec, 'NoModels', MODELS.parent)

    assert error.value.problems == ['models: no mujoco entry; the MuJoCo env server needs one']


def test_a_relative_model_path_starts_at_the_directory_of_the_spec():
    assert build.model_path(Path('models/fake_arm.xml'), FAKE.parent) == MODELS / 'fake_arm.xml'


def test_a_menagerie_model_path_is_a_file_of_the_menagerie_model(tmp_path, monkeypatch):
    monkeypatch.setenv('MENAGERIE_ROOT', str(tmp_path))
    (tmp_path / 'i2rt_yam').mkdir()

    path = build.model_path(Path('menagerie/i2rt_yam/yam_linear_4310.xml'), MODELS)

    assert path == tmp_path / 'i2rt_yam' / 'yam_linear_4310.xml'


def test_the_mujoco_env_server_builds_a_spec_without_positronic():
    path = os.pathsep.join(str(Path(inspect.getfile(module)).parent) for module in (spec_module, protocol, build))
    result = subprocess.run(
        [sys.executable, '-c', _BUILD_WITHOUT_POSITRONIC, str(FAKE)],
        env={**os.environ, 'PYTHONPATH': path},
        cwd=MODELS,
        capture_output=True,
        text=True,
        check=True,
    )

    assert json.loads(result.stdout) == {
        'actuators': ['left_joint1', 'left_joint2', 'left_joint3', 'left_gripper/fingers']
        + ['right_joint1', 'right_joint2', 'right_joint3', 'right_gripper/fingers'],
        'positronic': [],
    }


def _in_cache(*names: str) -> bool:
    cache = mujoco_menagerie.Cache()
    return bool(os.environ.get('MENAGERIE_ROOT')) or all(cache.is_cached(mujoco_menagerie.get(name)) for name in names)


# The MuJoCo part of a spec of the bimanual YAM.
_YAM = """
descriptor: test.yam_bimanual
models:
  mujoco:
    arm: menagerie/i2rt_yam/yam_linear_4310.xml
    base: {pos: [0.0, 0.0, 0.0095]}
    arms: {left: {prefix: left_}, right: {prefix: right_}}
    commands:
      robot_command.left: {actuators: [joint1, joint2, joint3, joint4, joint5, joint6]}
      target_grip.left: {actuator: gripper, closed: 0}
      target_grip.right: {actuator: gripper, closed: 0}
root_in_rig_world: [0.30, 0.0, 0.2905]
arms:
  left: {mount: [0.0, 0.305, 0.022], site: grasp_site}
  right: {mount: [0.0, -0.305, 0.022], site: grasp_site}
commands:
  robot_command.left: {kind: joints}
  target_grip.left: {kind: grip}
  robot_command.right: {kind: pose}
  target_grip.right: {kind: grip}
cameras:
  top_cam: {wire: image.exterior, parent: root, pos: [-0.1274, 0.049, 0.915],
            rot_wxyz: [0.658569, 0.25417, -0.22937, -0.670129], size: [960, 600], focal_px: 364.8}
  left_wrist_cam: {wire: image.wrist_left, parent: left_link_6, pos: [-0.0035, 0.0624, 0.1163],
                   rot_wxyz: [0.013562, 0.014213, -0.948384, -0.316515], size: [960, 600], focal_px: 322.5}
"""


@pytest.mark.skipif(
    not _in_cache('i2rt_yam'), reason='needs the Menagerie YAM: run `python -m mujoco_menagerie prefetch i2rt_yam`'
)
def test_the_menagerie_yam_builds_from_its_spec(tmp_path):
    path = tmp_path / 'yam.robot.yaml'
    path.write_text(_YAM)

    robot = build.build(robot_spec.load(str(path)), str(path), tmp_path)
    model = robot.scene.compile()

    joints = tuple(f'left_joint{i}' for i in range(1, 7))
    assert robot.bindings['robot_command.left'] == build.Binding(CommandKind.JOINTS, 'left_grasp_site', joints, joints)
    assert robot.bindings['target_grip.left'] == build.Binding(
        CommandKind.GRIP, 'left_grasp_site', ('left_gripper',), ('left_left_finger',)
    )
    assert robot.bindings['robot_command.right'].actuators == tuple(f'right_joint{i}' for i in range(1, 7))
    assert model.body(model.camera('camera/left_wrist_cam').bodyid[0]).name == 'left_link_6'
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # The YAM model sets `gravcomp`, so it keeps its values, and its wrist camera keeps its weight.
    yam = mujoco.MjSpec.from_file(
        str(build.model_path(Path('menagerie/i2rt_yam/yam_linear_4310.xml'), tmp_path))
    ).compile()
    gravcomp, own = _gravcomp(model), _gravcomp(yam)
    del own['world']
    for prefix in ('left_', 'right_'):
        assert {name: gravcomp[prefix + name] for name in own} == own
        assert (gravcomp[f'{prefix}link_6'], gravcomp[f'{prefix}wrist_camera']) == (1.0, 0.0)


# The MuJoCo part of a spec of the DROID robot: the Franka FR3 with the Robotiq 2F-85.
_DROID = """
descriptor: test.droid
models:
  mujoco:
    arm: menagerie/franka_fr3/fr3.xml
    gripper: {model: menagerie/robotiq_2f85/2f85.xml, attach_to: attachment_site}
    commands: {target_grip: {actuator: fingers_actuator, closed: 255}}
arms:
  main: {mount: [0.0, 0.0, 0.0], site: pinch}
commands:
  robot_command: {kind: pose}
  target_grip: {kind: grip}
"""


@pytest.mark.skipif(
    not _in_cache('franka_fr3', 'robotiq_2f85'),
    reason='needs the Menagerie FR3 and 2F-85: run `python -m mujoco_menagerie prefetch franka_fr3 robotiq_2f85`',
)
def test_the_menagerie_fr3_with_the_2f85_builds_from_its_spec(tmp_path):
    path = tmp_path / 'droid.robot.yaml'
    path.write_text(_DROID)

    robot = build.build(robot_spec.load(str(path)), str(path), tmp_path)
    model, data = _compiled(robot)

    joints = tuple(f'main/fr3_joint{i}' for i in range(1, 8))
    assert robot.bindings == {
        'robot_command': build.Binding(CommandKind.POSE, 'main/gripper/pinch', joints, joints),
        'target_grip': build.Binding(
            CommandKind.GRIP, 'main/gripper/pinch', ('main/gripper/fingers_actuator',), (None,)
        ),
    }
    site = data.site('main/attachment_site')
    mount_in_site = (0.0, 0.0, 0.007)  # the pos of the 2F-85 body `base_mount` in its model
    np.testing.assert_allclose(
        data.body('main/gripper/base_mount').xpos, site.xpos + site.xmat.reshape(3, 3) @ mount_in_site, atol=1e-9
    )
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST  # from the FR3
    assert (model.opt.cone, model.opt.impratio) == (mujoco.mjtCone.mjCONE_ELLIPTIC, 10.0)  # from the 2F-85
