from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from typing import Any

import configuronic as cfn

from positronic import keys
from positronic.cfg.embodiment import yam_bimanual, yam_bimanual_yambox_d405
from positronic.cfg.eval.real.bimanual import bimanual_trials
from positronic.cfg.hardware.camera import yam_d405_fourth
from positronic.cfg.hardware.roboarm import YAM_NOMINAL_JOINTS
from positronic.drivers.camera import CAMERAS, camera_meta_sources, cameras_entry
from positronic.eval import Embodiment, Eval


@cfn.config(
    embodiment=yam_bimanual,
    recorded_cameras={},
    instruction='put the plastic bottles in the bin',
    timeout=60,
    trial_count=1,
)
def bimanual(
    embodiment: Embodiment,
    recorded_cameras: Mapping[str, Any],
    instruction: str,
    timeout: float | None,
    trial_count: int,
):
    """A real bimanual YAM eval: the operator sets the scene and annotates the outcome.

    The episode records each camera of ``recorded_cameras`` under its image signal, and the policy does not see it.
    """
    if observed := recorded_cameras.keys() & embodiment.observations.keys():
        raise ValueError(f'The policy already observes {sorted(observed)}, so a recorded camera cannot use the name')
    embodiment = replace(
        embodiment,
        static_meta={
            **embodiment.static_meta,
            CAMERAS: {**embodiment.static_meta.get(CAMERAS, {}), **cameras_entry(recorded_cameras)[CAMERAS]},
        },
        camera_meta_sources={**embodiment.camera_meta_sources, **camera_meta_sources(recorded_cameras)},
        ready_handlers={
            **embodiment.ready_handlers,
            **{name: camera.ready for name, camera in recorded_cameras.items()},
        },
        control_systems=(*recorded_cameras.values(), *embodiment.control_systems),
    )
    return Eval(
        embodiment,
        partial(bimanual_trials, YAM_NOMINAL_JOINTS, instruction, timeout, trial_count),
        privileged={name: camera.frame for name, camera in recorded_cameras.items()},
    )


# The yambox station with its three D405 cameras, and a fourth D405 that is only recorded.
bimanual_yambox_d405_4cam = bimanual.override(
    embodiment=yam_bimanual_yambox_d405, recorded_cameras={keys.EXTERIOR_IMAGE_2: yam_d405_fourth}
)
