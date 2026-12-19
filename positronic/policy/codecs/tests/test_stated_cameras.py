import ast
from pathlib import Path
from types import ModuleType

import configuronic as cfn
import pytest

from positronic import keys
from positronic.policy.codecs import SelectObservationFields
from positronic.policy.codecs.image import image_observation

from .stated_cameras import check_presets

PACKAGE_ROOT = Path(__file__).resolve().parents[3]


def _module(**configs: cfn.Config) -> ModuleType:
    module = ModuleType('presets')
    vars(module).update(configs)
    return module


def test_the_check_names_a_preset_that_reads_a_camera_that_it_does_not_state():
    module = _module(
        stated=cfn.Config(image_observation, images={'wrist': (keys.WRIST_IMAGE, (8, 8))}),
        unstated=cfn.Config(SelectObservationFields, mapping={'top': keys.EXTERIOR_IMAGE}),
    )

    with pytest.raises(AssertionError, match=r"\{'unstated': \['image\.exterior'\]\}"):
        check_presets(module)


def test_the_check_passes_a_preset_that_states_each_camera_that_it_reads():
    check_presets(_module(stated=cfn.Config(image_observation, images={'wrist': (keys.WRIST_IMAGE, (8, 8))})))


def _calls_the_check(path: Path) -> bool:
    tree = ast.parse(path.read_text(), filename=str(path))
    return any(isinstance(node, ast.Name) and node.id == check_presets.__name__ for node in ast.walk(tree))


CODEC_MODULES = sorted(path for path in PACKAGE_ROOT.rglob('codecs.py') if 'tests' not in path.parts)


@pytest.mark.parametrize('codecs', CODEC_MODULES, ids=lambda path: str(path.relative_to(PACKAGE_ROOT)))
def test_the_tests_of_each_module_of_codec_presets_run_the_check(codecs: Path):
    tests = codecs.parent / 'tests'

    assert any(_calls_the_check(path) for path in tests.glob('test_*.py')), f'no test in {tests} runs the check'
