"""Simulates RoboDojo's garments as PhysX surface deformables, on an Isaac Sim that has no particle cloth.

RoboDojo's ``GarmentObject`` extends Isaac Sim's particle cloth, which Isaac Sim 6.0 removed. Here the garment stays a
plain mesh until RoboDojo puts the objects of a scene at their saved poses, and it joins the simulation there. RoboDojo
still reads the garment by the vertices of the same mesh, so its rewards keep their landmarks.

The cloth model is another one: a fold does not move as particle cloth does, and the scores of the garment tasks do not
compare with scores from Isaac Sim 5.1.
"""

from typing import Any

import isaacsim.core.prims  # pyright: ignore[reportMissingImports]
import numpy as np
import torch  # pyright: ignore[reportMissingImports]
from isaacsim.core.prims import SingleXFormPrim  # pyright: ignore[reportMissingImports]
from omni.physx import get_physx_cooking_interface  # pyright: ignore[reportMissingImports]
from omni.physx.scripts import deformableUtils, physicsUtils  # pyright: ignore[reportMissingImports]
from pxr import PhysxSchema, UsdGeom  # pyright: ignore[reportMissingImports]


class _ClothMesh(SingleXFormPrim):
    """Takes the place of ``SingleClothPrim``, the base of ``GarmentObject``: the mesh, with no cloth on it."""

    def __init__(self, prim_path: str, name: str, scale: Any, **_particle_cloth: Any):
        super().__init__(prim_path=prim_path, name=name, scale=scale)

    def _get_points_pose(self) -> torch.Tensor:
        """The vertices in the frame of the mesh, where PhysX writes them after each step."""
        return torch.from_numpy(np.array(UsdGeom.Mesh(self.prim).GetPointsAttr().Get(), dtype=np.float32))


# The cloth in SI units. The values are those of RoboDojo pull request 74, which ran whole garment episodes with them.
_MATERIAL = {
    'surface_thickness': 0.001,
    'surface_stretch_stiffness': 1000.0,
    'surface_shear_stiffness': 100.0,
    'surface_bend_stiffness': 0.001,
    'density': 500.0,
    'static_friction': 0.5,
    'dynamic_friction': 0.5,
}
_MATERIAL_DAMPING = {'physxDeformableMaterial:elasticityDamping': 0.05, 'physxDeformableMaterial:bendDamping': 0.05}
_BODY = {
    'physxDeformableBody:selfCollision': True,
    'physxDeformableBody:selfCollisionFilterDistance': 0.004,
    'physxDeformableBody:enableSpeculativeCCD': True,
    'physxDeformableBody:solverPositionIterationCount': 64,
    'physxDeformableBody:collisionIterationMultiplier': 4,
    'physxDeformableBody:collisionPairUpdateFrequency': 4,
    'physxDeformableBody:maxLinearVelocity': 5.0,
}
_CONTACT_OFFSET = 0.002
_REST_OFFSET = 0.0005


def _apply(prim: Any, schema: str, values: dict[str, Any]) -> None:
    if not prim.ApplyAPI(schema):
        raise RuntimeError(f'{prim.GetPath()} does not take {schema}')
    for name, value in values.items():
        prim.GetAttribute(name).Set(value)


def _simulate(garment: Any) -> None:
    """Add the cloth to the simulation, in the shape and at the pose that its mesh has now."""
    stage, root_path = garment.stage, garment.usd_prim_path
    # PhysX moves a simplified mesh, and the mesh that RoboDojo renders and reads follows it.
    simulation_mesh = f'{root_path}/simulation_mesh'
    if not deformableUtils.create_auto_surface_deformable_hierarchy(
        stage,
        root_prim_path=root_path,
        simulation_mesh_path=simulation_mesh,
        cooking_src_mesh_path=garment.mesh_prim_path,
        cooking_src_simplification_enabled=True,
        set_visibility_with_guide_purpose=True,
    ):
        raise RuntimeError(f'PhysX makes no surface deformable of the garment {root_path}')
    root = stage.GetPrimAtPath(root_path)
    _apply(root, 'PhysxSurfaceDeformableBodyAPI', _BODY)
    collision = PhysxSchema.PhysxCollisionAPI.Apply(stage.GetPrimAtPath(simulation_mesh))
    collision.CreateContactOffsetAttr().Set(_CONTACT_OFFSET)
    collision.CreateRestOffsetAttr().Set(_REST_OFFSET)
    material = f'{root_path}/surface_material'
    if not deformableUtils.add_surface_deformable_material(stage, material, **_MATERIAL):
        raise RuntimeError(f'PhysX makes no surface material for the garment {root_path}')
    _apply(stage.GetPrimAtPath(material), 'PhysxSurfaceDeformableMaterialAPI', _MATERIAL_DAMPING)
    physicsUtils.add_physics_material_to_prim(stage, root, material)
    # Without it the first steps run before PhysX has the simulation mesh.
    get_physx_cooking_interface().cook_auto_deformable_body(root_path)


def install() -> None:
    """Make every garment that RoboDojo spawns from here on a surface deformable."""
    isaacsim.core.prims.SingleClothPrim = _ClothMesh
    # The class takes its base from ``isaacsim.core.prims`` at import.
    from env.scene_manager.objects import garment  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    restore_pose = garment.GarmentObject.apply_saved_pose

    def apply_saved_pose(self: Any) -> None:
        restore_pose(self)
        _simulate(self)

    garment.GarmentObject.apply_saved_pose = apply_saved_pose
