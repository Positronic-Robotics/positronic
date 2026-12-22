import ast
from pathlib import Path

import eval_vocabulary
import pytest

from positronic import keys
from positronic.eval import keys as eval_keys
from positronic.simulator.libero import keys as libero_keys
from positronic.simulator.molmo_spaces import keys as molmo_keys
from positronic.simulator.robolab import keys as robolab_keys

# Namespaced raw wire keys that denote an observation signal, and the keys a trial records — the params it
# runs under and the verdict it ends on — wherever they appear as a string literal. Writing any of these as a
# bare literal instead of importing the constant is what this guard forbids — the value must live once, in
# the module that owns it, so a rename stays a single-site change.
_GUARDED = {
    keys.JOINTS,
    keys.JOINT_VEL,
    keys.EE_POSE,
    keys.WRIST_IMAGE,
    keys.EXTERIOR_IMAGE,
    eval_keys.SUCCESS,
    eval_keys.TERMINATED,
    eval_keys.INFERENCE_CHARGE,
    eval_keys.MAX_REAL_TIME_FACTOR,
    eval_keys.UNIVERSE,
    eval_keys.EMBODIMENT,
    eval_keys.TIMEOUT,
    robolab_keys.EPISODE_LENGTH,
    robolab_keys.EPISODE_LENGTH_OVERRIDE,
    eval_keys.SEED,
    eval_keys.TRIAL_INDEX,
    eval_keys.TRIAL_COUNT,
    libero_keys.SUITE,
    libero_keys.TASK_ID,
    libero_keys.CAMERA_RESOLUTION,
    libero_keys.CONTROL_MODE,
    libero_keys.SETTLE_STEPS,
    eval_keys.TASK,
    robolab_keys.INSTRUCTION_TYPE,
    molmo_keys.SUITE,
    molmo_keys.SCENE_DATASET,
    molmo_keys.TASK_CONFIG,
    molmo_keys.BENCHMARK,
    molmo_keys.EPISODE_INDEX,
    molmo_keys.TASK_HORIZON,
    molmo_keys.TASK_HORIZON_OVERRIDE,
    molmo_keys.EXTERIOR_SIDES,
}
# keys.GRIP and keys.TASK are deliberately not guarded: their values are bare tokens the wire reuses
# across unrelated namespaces (action-command grip, vendor state-vectors, scene/reset tokens), so a
# literal-value match cannot tell the observation key from those and would fire on legitimate code.

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_REPO_ROOT = _PACKAGE_ROOT.parent
# Every ``keys.py`` defines the keys of its package; it is the one place a value is spelled.
_KEY_MODULES = sorted(_PACKAGE_ROOT.rglob('keys.py'))
# First-party trees whose Python consumes the wire and must import the constants rather than
# re-spell the literals — the package itself and the repo's `utilities/` scripts.
_GUARDED_ROOTS = (_PACKAGE_ROOT, _REPO_ROOT / 'utilities')


def _str_literals(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value, node.lineno


def test_no_guarded_key_literals():
    offenders = []
    for root in _GUARDED_ROOTS:
        for path in sorted(root.rglob('*.py')):
            if path in _KEY_MODULES:
                continue
            tree = ast.parse(path.read_text(), filename=str(path))
            for value, lineno in _str_literals(tree):
                if value in _GUARDED:
                    offenders.append(f'{path.relative_to(_REPO_ROOT)}:{lineno}: {value!r}')
    listing = '\n'.join(offenders)
    assert not offenders, f'Guarded key literals found — import the constant from its module:\n{listing}'


def _lines_importing_outside_the_vocabulary(source: str) -> list[int]:
    lines = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or '']
        else:
            continue
        if any(module.split('.')[0] != eval_vocabulary.__name__ for module in modules):
            lines.append(node.lineno)
    return lines


def test_keys_modules_import_only_from_the_vocabulary():
    # A keys module may import only from `eval_vocabulary`, which depends on nothing. So an out-of-repo
    # consumer can depend on it without the rest of positronic or its optional torch/lerobot deps.
    imports = [
        f'{path.relative_to(_REPO_ROOT)}:{line}'
        for path in _KEY_MODULES
        for line in _lines_importing_outside_the_vocabulary(path.read_text())
    ]
    assert not imports, 'A keys module may import only from eval_vocabulary:\n' + '\n'.join(imports)


def test_an_import_from_outside_the_vocabulary_is_found():
    source = 'from eval_vocabulary.episode import TASK\nimport os\nfrom eval_vocabulary_x import a\nfrom . import b\n'
    assert _lines_importing_outside_the_vocabulary(source) == [2, 3, 4]


def test_a_control_mode_follows_the_command_channel_or_its_arm():
    mode = keys.CONTROL_MODE_SUFFIX
    command_of_left_arm = keys.arm_channel(keys.ROBOT_COMMAND, keys.LEFT_ARM)

    assert keys.is_control_mode(f'{keys.ROBOT_COMMAND}{mode}.impedance.kq')
    assert keys.is_control_mode(f'{command_of_left_arm}{mode}.position_control')
    assert not keys.is_control_mode(keys.TARGET_JOINTS)
    assert not keys.is_control_mode(f'{keys.ROBOT_STATE}{mode}.impedance.kq')
    assert not keys.is_control_mode(f'{command_of_left_arm}.joints{mode}')


def test_a_recorded_command_names_the_channel_it_unfolds_from():
    left = keys.arm_channel(keys.ROBOT_COMMAND, keys.LEFT_ARM)
    grip_of_left_arm = keys.arm_channel(keys.TARGET_GRIP, keys.LEFT_ARM)

    assert keys.command_channel(keys.TARGET_JOINTS) == keys.ROBOT_COMMAND
    assert keys.command_channel(keys.TARGET_EE_POSE_DELTA_FRAME) == keys.ROBOT_COMMAND
    assert keys.command_channel(f'{left}{keys.JOINT_TARGETS_SUFFIX}') == left
    assert keys.command_channel(f'{left}{keys.CONTROL_MODE_SUFFIX}.impedance.kq') == left
    assert keys.command_channel(keys.TARGET_GRIP) == keys.TARGET_GRIP
    assert keys.command_channel(grip_of_left_arm) == grip_of_left_arm
    assert keys.command_channel(keys.GRIP) is None
    assert keys.command_channel(f'{keys.TARGET_GRIP}_speed') is None
    assert keys.command_channel(f'{keys.ROBOT_COMMAND}.unknown') is None
    assert keys.command_channel(f'{keys.ROBOT_SETPOINT}{keys.JOINTS_SUFFIX}') is None


def test_an_observation_is_an_arm_state_an_arm_setpoint_a_grip_a_camera_or_an_output_of_a_camera():
    assert keys.is_observation(keys.EE_POSE)
    assert keys.is_observation(f'{keys.arm_channel(keys.ROBOT_SETPOINT, keys.LEFT_ARM)}{keys.GRIP_SUFFIX}')
    assert keys.is_observation(keys.arm_channel(keys.GRIP, keys.RIGHT_ARM))
    assert keys.is_observation(keys.EXTERIOR_IMAGE_2)
    assert keys.is_observation(keys.camera_output(keys.EXTERIOR_IMAGE_2, keys.DEPTH))
    assert not keys.is_observation(keys.TARGET_GRIP)
    assert not keys.is_observation(keys.TASK)


# An output name that no camera of positronic sends, so the tests show that no code knows the names of the outputs.
OUTPUT = 'test_output'


def test_the_key_of_an_output_of_a_camera_is_the_camera_key_and_the_output_name():
    assert keys.camera_output(keys.EXTERIOR_IMAGE, keys.DEPTH) == 'image.exterior.depth'
    assert keys.camera_output(keys.WRIST_IMAGE, OUTPUT) == f'{keys.WRIST_IMAGE}.{OUTPUT}'


def test_the_suffix_of_an_output_follows_the_camera_key_in_the_key_of_the_output():
    assert keys.WRIST_IMAGE + keys.output_suffix(OUTPUT) == keys.camera_output(keys.WRIST_IMAGE, OUTPUT)


@pytest.mark.parametrize(
    'output', ['', f'{OUTPUT}.{OUTPUT}', keys.FRAMES_INDEX_SUFFIX.removeprefix('.')], ids=['empty', 'dotted', 'frames']
)
def test_the_suffix_of_an_output_needs_an_output_name_of_one_segment(output: str):
    with pytest.raises(ValueError, match='is not the name of an output'):
        keys.output_suffix(output)


@pytest.mark.parametrize(
    'camera, output',
    [
        (keys.EXTERIOR_IMAGE, ''),
        (keys.EXTERIOR_IMAGE, f'{OUTPUT}.{OUTPUT}'),
        (keys.EXTERIOR_IMAGE, keys.FRAMES_INDEX_SUFFIX.removeprefix('.')),
        (keys.camera_output(keys.EXTERIOR_IMAGE, OUTPUT), OUTPUT),
        (keys.IMAGE_PREFIX, OUTPUT),
        (keys.GRIP, OUTPUT),
    ],
    ids=['empty-output', 'dotted-output', 'frames-index', 'output-as-camera', 'empty-camera', 'not-a-camera'],
)
def test_an_output_key_needs_a_camera_key_and_an_output_name_of_one_segment(camera: str, output: str):
    with pytest.raises(ValueError, match='is not the'):
        keys.camera_output(camera, output)


def test_a_camera_key_has_one_segment_after_the_image_prefix():
    output = keys.camera_output(keys.EXTERIOR_IMAGE, OUTPUT)

    assert keys.is_camera(keys.EXTERIOR_IMAGE)
    assert not keys.is_camera(output)
    assert not keys.is_camera(keys.IMAGE_PREFIX)
    assert not keys.is_camera(keys.JOINTS)


def test_the_camera_of_a_camera_key_or_an_output_key_is_the_camera_key():
    assert keys.camera_of(keys.EXTERIOR_IMAGE) == keys.EXTERIOR_IMAGE
    assert keys.camera_of(keys.camera_output(keys.EXTERIOR_IMAGE, OUTPUT)) == keys.EXTERIOR_IMAGE
    assert keys.camera_of(f'{keys.camera_output(keys.EXTERIOR_IMAGE, OUTPUT)}.{OUTPUT}') is None
    assert keys.camera_of(f'{keys.EXTERIOR_IMAGE}{keys.FRAMES_INDEX_SUFFIX}') is None
    assert keys.camera_of(keys.IMAGE_PREFIX) is None
    assert keys.camera_of(keys.JOINTS) is None


def test_the_meta_key_of_a_camera_follows_its_camera_key():
    assert keys.camera_meta_of(keys.EXTERIOR_IMAGE) == 'camera_meta.exterior'
    assert keys.camera_meta_of(keys.EXTERIOR_IMAGE_2) == 'camera_meta.exterior_2'


@pytest.mark.parametrize(
    'name', [keys.camera_output(keys.EXTERIOR_IMAGE, OUTPUT), keys.JOINTS], ids=['output', 'not-a-camera']
)
def test_only_a_camera_has_a_meta_key(name: str):
    with pytest.raises(ValueError, match='is not the key of a camera'):
        keys.camera_meta_of(name)


def test_only_an_output_and_the_meta_of_a_camera_travel_on_ask():
    assert keys.travels_on_ask(keys.camera_output(keys.EXTERIOR_IMAGE, keys.DEPTH))
    assert keys.travels_on_ask(keys.camera_output(keys.EXTERIOR_IMAGE, OUTPUT))
    assert keys.travels_on_ask(keys.camera_meta_of(keys.EXTERIOR_IMAGE))
    assert not keys.travels_on_ask(keys.EXTERIOR_IMAGE)
    assert not keys.travels_on_ask(keys.JOINTS)


def test_a_signal_of_a_named_arm_carries_the_arm_after_its_channel():
    assert keys.arm_signal(keys.JOINTS, None) == keys.JOINTS
    assert keys.arm_signal(keys.JOINTS, keys.LEFT_ARM) == 'robot_state.left.q'
    assert keys.arm_signal(keys.TARGET_EE_POSE, keys.RIGHT_ARM) == 'robot_command.right.pose'
    assert keys.arm_signal(keys.GRIP, keys.LEFT_ARM) == keys.arm_channel(keys.GRIP, keys.LEFT_ARM)
