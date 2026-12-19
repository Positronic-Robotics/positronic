from types import ModuleType

import configuronic as cfn
import pytest

from positronic import keys
from positronic.policy.codecs import SelectObservationFields
from positronic.policy.codecs.image import image_observation

from .stated_cameras import check_presets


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
