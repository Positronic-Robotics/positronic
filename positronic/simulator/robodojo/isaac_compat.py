"""Lets RoboDojo and its Isaac Lab fork, written for Isaac Sim 5.1, run on Isaac Sim 6.0.

Isaac Sim 6.0 renamed or removed a few names of its Python API. This module puts each one back at runtime, so the
pinned checkouts stay unedited. It runs in RoboDojo's own interpreter: ``alias_tensor_api`` before the Isaac app
starts, and ``restore_app_names`` once it runs, before the first import of a RoboDojo module that needs the app.
"""

import functools
import importlib
import importlib.abc
import importlib.machinery
import sys
import types
from collections.abc import Sequence
from typing import Any


class _TensorApiAlias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serves ``omni.physics.tensors.api`` at its Isaac Sim 5.1 path, ``omni.physics.tensors.impl.api``.

    Isaac Lab's extensions import the 5.1 path while the app starts, before any code can run after the app.
    """

    _PACKAGE = 'omni.physics.tensors.impl'
    _MODULE = f'{_PACKAGE}.api'
    _NEW_MODULE = 'omni.physics.tensors.api'
    # The views that Isaac Lab names in annotations, and the views that took their place.
    _RENAMED_VIEWS = {'SoftBodyView': 'DeformableBodyView', 'SoftBodyMaterialView': 'DeformableMaterialView'}

    def find_spec(
        self, fullname: str, path: Sequence[str] | None, target: types.ModuleType | None = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname not in (self._PACKAGE, self._MODULE):
            return None
        return importlib.machinery.ModuleSpec(fullname, self, is_package=fullname == self._PACKAGE)

    def exec_module(self, module: types.ModuleType) -> None:
        if module.__name__ == self._PACKAGE:
            return
        api = importlib.import_module(self._NEW_MODULE)
        module.__dict__.update({name: value for name, value in vars(api).items() if not name.startswith('__')})
        for old, new in self._RENAMED_VIEWS.items():
            setattr(module, old, getattr(api, new))


def alias_tensor_api() -> None:
    """Put back the names that Isaac Lab's extensions import while the Isaac app starts."""
    sys.meta_path.insert(0, _TensorApiAlias())


# The particle material parameters that PhysX removed.
_REMOVED_PARTICLE_PARAMETERS = ('drag', 'lift')


def _without_removed_parameters(add_material: Any) -> Any:
    """``add_material``, which also takes the removed parameters while they ask for no force."""

    @functools.wraps(add_material)
    def add(*args: Any, **kwargs: Any) -> Any:
        for name in _REMOVED_PARTICLE_PARAMETERS:
            if value := kwargs.pop(name, None):
                raise ValueError(f'PhysX has no particle {name}, and the material asks for {name}={value}')
        return add_material(*args, **kwargs)

    return add


def restore_app_names() -> None:
    """Put back the names that Isaac Lab and RoboDojo use once the Isaac app runs."""
    # These modules import only while the app runs.
    import omni.physx  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
    import surface_garment  # noqa: PLC0415
    from omni.physx.scripts import particleUtils  # noqa: PLC0415  # pyright: ignore[reportMissingImports]
    from pxr import PhysxSchema  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    omni.physx.acquire_physx_interface = omni.physx.get_physx_interface
    particleUtils.add_pbd_particle_material = _without_removed_parameters(particleUtils.add_pbd_particle_material)
    # Isaac Lab passes it to ``Usd.Prim.HasAPI``, which also takes the name of a schema.
    PhysxSchema.PhysxDeformableBodyAPI = 'OmniPhysicsDeformableBodyAPI'
    surface_garment.install()
