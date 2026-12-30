"""The names that ``isaac_compat`` puts back, on stand-ins for Isaac Sim's modules."""

import importlib
import sys
import types
from collections.abc import Callable
from typing import Any

import pytest

from positronic.simulator.robodojo import isaac_compat


class _DeformableBodyView:
    pass


class _RigidBodyView:
    pass


@pytest.fixture
def tensor_api(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Isaac Sim 6.0's tensor API: ``omni.physics.tensors`` with ``api`` and no ``impl``."""
    for name in ('omni', 'omni.physics', 'omni.physics.tensors'):
        package = types.ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    api = types.ModuleType('omni.physics.tensors.api')
    api.RigidBodyView = _RigidBodyView  # pyright: ignore[reportAttributeAccessIssue]
    api.DeformableBodyView = _DeformableBodyView  # pyright: ignore[reportAttributeAccessIssue]
    api.DeformableMaterialView = object  # pyright: ignore[reportAttributeAccessIssue]
    monkeypatch.setitem(sys.modules, api.__name__, api)
    monkeypatch.setattr(sys, 'meta_path', list(sys.meta_path))
    for name in ('omni.physics.tensors.impl', 'omni.physics.tensors.impl.api'):
        # ``monkeypatch`` removes what the test imports only for a key that it set.
        monkeypatch.setitem(sys.modules, name, api)
        monkeypatch.delitem(sys.modules, name)
    return api


def test_the_old_path_of_the_tensor_api_gives_the_new_module(tensor_api: types.ModuleType):
    isaac_compat.before_app()

    old = importlib.import_module('omni.physics.tensors.impl.api')

    assert old.RigidBodyView is tensor_api.RigidBodyView
    assert old.SoftBodyView is tensor_api.DeformableBodyView


def test_only_the_old_path_changes(tensor_api: types.ModuleType):
    isaac_compat.before_app()

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module('omni.physics.tensors.other')


def _material_call() -> tuple[Callable[..., Any], dict[str, Any]]:
    taken: dict[str, Any] = {}
    return isaac_compat._without_removed_parameters(lambda **kwargs: taken.update(kwargs)), taken


# rules-allow: hardcoded-keys — these are the parameters that RoboDojo passes to PhysX.
@pytest.mark.parametrize('unused', [None, 0.0])
def test_a_fluid_material_without_drag_and_lift_keeps_its_other_parameters(unused: float | None):
    add_material, taken = _material_call()

    add_material(friction=0.1, drag=unused, lift=unused)

    assert taken == {'friction': 0.1}


# rules-allow: hardcoded-keys — these are the parameters that RoboDojo passes to PhysX.
def test_a_fluid_material_that_asks_for_drag_fails():
    add_material, taken = _material_call()

    with pytest.raises(ValueError, match='drag'):
        add_material(friction=0.1, drag=0.5)
    assert taken == {}
