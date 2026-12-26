"""The Isaac Lab and RoboLab configs of the two-arm YAM robot, made from ``yam_spec``.

Import it only after the Isaac app starts. It runs in RoboLab's interpreter and imports nothing from positronic.
"""

import copy
import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# Isaac Lab, its USD libraries and robolab resolve from RoboLab's own uv project at run time, so the checker cannot see
# these modules.
import carb  # pyright: ignore[reportMissingImports]
import isaaclab.envs.mdp as mdp  # pyright: ignore[reportMissingImports]
import isaaclab.sim as sim_utils  # pyright: ignore[reportMissingImports]
import yam_spec as spec
from isaaclab.actuators import ImplicitActuatorCfg  # pyright: ignore[reportMissingImports]
from isaaclab.assets import ArticulationCfg, AssetBaseCfg  # pyright: ignore[reportMissingImports]
from isaaclab.envs import ManagerBasedRLEnv  # pyright: ignore[reportMissingImports]
from isaaclab.managers import ObservationGroupCfg as ObsGroup  # pyright: ignore[reportMissingImports]
from isaaclab.managers import ObservationTermCfg as ObsTerm  # pyright: ignore[reportMissingImports]
from isaaclab.sensors import TiledCameraCfg  # pyright: ignore[reportMissingImports]
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # pyright: ignore[reportMissingImports]
from isaaclab.utils import configclass  # pyright: ignore[reportMissingImports]
from isaaclab.utils.math import subtract_frame_transforms  # pyright: ignore[reportMissingImports]
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # pyright: ignore[reportMissingImports]

from robolab.constants import DEFAULT_TASK_SUBFOLDERS, TASK_DIR  # pyright: ignore[reportMissingImports]
from robolab.core.environments.factory import auto_discover_and_create_cfgs  # pyright: ignore[reportMissingImports]
from robolab.core.environments.scene_fixture import TableFixtureCfg  # pyright: ignore[reportMissingImports]
from robolab.core.observations.observation_utils import (  # pyright: ignore[reportMissingImports]
    generate_image_obs_from_cameras,
    generate_obs_cfg,
)
from robolab.core.utils.isaaclab_compat import (  # pyright: ignore[reportMissingImports]
    ISAACLAB_USES_XYZW,
    as_torch,
    quat_isaaclab_to_wxyz,
)
from robolab.variations.backgrounds import HomeOfficeBackgroundCfg  # pyright: ignore[reportMissingImports]
from robolab.variations.camera import EgocentricMirroredWideAngleHighCameraCfg  # pyright: ignore[reportMissingImports]
from robolab.variations.lighting import SphereLightCfg  # pyright: ignore[reportMissingImports]

_MIMIC_SCHEMA = 'PhysxMimicJointAPI:'


def _make_mimic_rigid(stage: Any) -> None:
    """Couple each finger mimic joint rigidly, inside the finger limits.

    The importer writes each mimic joint with ``physxMimicJoint:<axis>:naturalFrequency`` 25 and widens its limits to
    [-0.0095, 0.057]. With these values joint8 does not follow joint7 in a grasp.
    """
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        schemas = [str(s) for s in prim.GetAppliedSchemas() if str(s).startswith(_MIMIC_SCHEMA)]
        for axis in (s[len(_MIMIC_SCHEMA) :] for s in schemas):
            prim.CreateAttribute(f'physxMimicJoint:{axis}:naturalFrequency', Sdf.ValueTypeNames.Float).Set(0.0)
            joint = UsdPhysics.PrismaticJoint(prim)
            joint.GetLowerLimitAttr().Set(spec.FINGER_CLOSED)
            joint.GetUpperLimitAttr().Set(spec.FINGER_OPEN)
    stage.GetRootLayer().Save()


_ARM_LOOK = 'look_arm'
_CASE_LOOK = 'look_case'
_DARK_LOOK = 'look_dark'
_LOOKS = (_ARM_LOOK, _CASE_LOOK, _DARK_LOOK)


def _paint(stage: Any, roots: list[Any], name: str, rgb: tuple[float, float, float]) -> None:
    """Bind one diffuse material ``name`` of colour ``rgb`` to every visual under ``roots``, stronger than the import's
    own."""
    material = UsdShade.Material.Define(stage, stage.GetDefaultPrim().GetPath().AppendChild(name))
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('Shader'))
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Int).Set(1)
    shader.CreateInput('specularColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    for prim in (prim for root in roots for prim in Usd.PrimRange(root)):
        if prim.IsInstanceProxy() or not prim.IsA(UsdGeom.Imageable) or prim.GetName() in _LOOKS:
            continue
        if prim.IsInstance() or prim.IsA(UsdGeom.Gprim) or prim.GetName() == 'visuals':
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                material, bindingStrength=UsdShade.Tokens.strongerThanDescendants
            )
    stage.GetRootLayer().Save()


def _paint_robot(stage: Any, look: spec.Look, case: spec.WristCase | None) -> None:
    """Paint every robot visual ``look.arm_rgb``, then each wrist case its own colour."""
    root = stage.GetDefaultPrim()
    _paint(stage, [root], _ARM_LOOK, look.arm_rgb)
    if case is not None:
        links = {spec.case_link(side) for side in spec.SIDES}
        _paint(stage, _links(root, links), _CASE_LOOK, case.rgb)


def _paint_plain(stage: Any) -> None:
    """Paint the robot as the rig's: ``spec.DARK_LINKS`` of each arm black, the rest white."""
    root = stage.GetDefaultPrim()
    _paint(stage, [root], _ARM_LOOK, spec.PLAIN_RGB)
    _paint(
        stage, _links(root, {f'{s}_{link}' for s in spec.SIDES for link in spec.DARK_LINKS}), _DARK_LOOK, spec.DARK_RGB
    )


def _links(root: Any, names: set[str]) -> list[Any]:
    prims = [prim for prim in Usd.PrimRange(root) if prim.GetName() in names]
    if missing := names - {prim.GetName() for prim in prims}:
        raise RuntimeError(f'the robot USD lacks the links {sorted(missing)}')
    return prims


def _collider_edges(prim: Any, cache: Any) -> tuple[float, ...]:
    """The edge lengths of the box of a collider prim, with its own transform and without its parents'."""
    bound = cache.ComputeLocalBound(prim)
    size, matrix = bound.GetRange().GetSize(), bound.GetMatrix()
    return tuple(float(size[i] * matrix.GetRow3(i).GetLength()) for i in range(3))


def _bind_finger_friction(stage: Any, fingers: spec.Fingers) -> None:
    """Bind a material of ``fingers.pad_friction`` to each pad collider and of ``fingers.carriage_friction`` to each
    carriage collider, the boxes of ``spec.FINGER_BOXES``. A friction of None binds nothing to its boxes.

    The importer can write the colliders of a link as an instance, which takes no binding, so each finger instance
    becomes a plain prim first. The importer drops the collision names, so ``spec.finger_box`` tells the boxes apart by
    their size.
    """
    if fingers.pad_friction is None and fingers.carriage_friction is None:
        return
    root = stage.GetDefaultPrim()
    links = {spec.finger_label(side, finger) for side in spec.SIDES for finger in spec.FINGER_LINKS}
    finger_prims = [prim for prim in Usd.PrimRange(root) if prim.GetName() in links]
    for instance in [part for prim in finger_prims for part in Usd.PrimRange(prim) if part.IsInstance()]:
        instance.SetInstanceable(False)
    purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide]
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes)
    colliders = {
        part: _collider_edges(part, cache)
        for prim in finger_prims
        for part in Usd.PrimRange(prim)
        if part.HasAPI(UsdPhysics.CollisionAPI)
    }
    for box, friction in ((spec.PAD_BOX, fingers.pad_friction), (spec.CARRIAGE_BOX, fingers.carriage_friction)):
        if friction is None:
            continue
        material = UsdShade.Material.Define(stage, root.GetPath().AppendPath(f'PhysicsMaterials/finger_{box}'))
        physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics.CreateStaticFrictionAttr(friction)
        physics.CreateDynamicFrictionAttr(friction)
        PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr(
            spec.FINGER_FRICTION_COMBINE
        )
        bound = set()
        for prim in finger_prims:
            for part in Usd.PrimRange(prim):
                if part in colliders and spec.finger_box(colliders[part]) == box:
                    binding = UsdShade.MaterialBindingAPI.Apply(part)
                    binding.Bind(material, UsdShade.Tokens.strongerThanDescendants, 'physics')
                    bound.add(prim.GetName())
        if bound != links:
            found = {str(part.GetPath()): tuple(round(e, 4) for e in edges) for part, edges in colliders.items()}
            raise RuntimeError(f'no {box} collider found under the finger links {sorted(links - bound)}; {found}')
    stage.GetRootLayer().Save()


def _importer_args() -> dict[str, Any]:
    """The converter settings that Isaac Lab 2.2 and Isaac Lab 3 name in different ways, for one result: convex hull
    colliders, mimic joints kept, and one flat USD."""
    if ISAACLAB_USES_XYZW:  # Isaac Lab 3: the importer always keeps the mimic joints
        return {'collision_type': 'Convex Hull', 'run_asset_transformer': False, 'run_multi_physics_conversion': False}
    # Isaac Lab 2.2 passes the mimic flag to the importer's ``set_parse_mimic``, so True keeps the mimic joints.
    return {'collider_type': 'convex_hull', 'convert_mimic_joints_to_normal_joints': True}


def _flatten_links(stage: Any) -> None:
    """Put the links side by side under the robot's own prim, with the articulation root on that prim.

    The importer of Isaac Sim 5 writes this layout. The one of Isaac Sim 6 nests each link in its parent link, under a
    ``Geometry`` scope that is the articulation root. Isaac Lab applies the rigid body properties (gravity off among
    them) and the contact sensors to the outermost rigid body of a branch only, so in a nested robot every link but the
    base plate goes without them. The joints hold their frames relative to their bodies, so the move leaves them as
    they are.
    """
    root = stage.GetDefaultPrim()
    top = root.GetPath()
    links = [prim for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    if all(prim.GetParent() == root for prim in links):
        return
    cache = UsdGeom.XformCache()
    poses = {prim.GetName(): cache.ComputeRelativeTransform(prim, root)[0] for prim in links}
    moves = {prim.GetPath(): top.AppendChild(prim.GetName()) for prim in links}
    if len(poses) != len(links):
        raise RuntimeError(f'two links of the robot USD share a name: {sorted(str(path) for path in moves)}')
    scopes = {path.GetPrefixes()[len(top.GetPrefixes())] for path in moves} - set(moves)

    layer = stage.GetRootLayer()
    deepest_first = sorted(moves, key=lambda path: path.pathElementCount, reverse=True)
    for old in deepest_first:
        if not Sdf.CopySpec(layer, old, layer, moves[old]):
            raise RuntimeError(f'the link {old} of the robot USD did not move to {moves[old]}')
        parent = layer.GetPrimAtPath(old.GetParentPath())
        del parent.nameChildren[old.name]

    # The emptied scope goes: its Newton schema would keep it an articulation root.
    for scope in scopes:
        if layer.GetPrimAtPath(scope).nameChildren:
            raise RuntimeError(f'{scope} of the robot USD holds more than links')
        del layer.GetPrimAtPath(top).nameChildren[scope.name]
    UsdPhysics.ArticulationRootAPI.Apply(root)

    def moved(target: Any) -> Any:
        link = next((old for old in deepest_first if target.HasPrefix(old)), None)
        return target if link is None else target.ReplacePrefix(link, moves[link])

    for prim in stage.TraverseAll():
        for relationship in prim.GetRelationships():
            targets = relationship.GetTargets()
            if targets != [moved(target) for target in targets]:
                relationship.SetTargets([moved(target) for target in targets])
    for name, pose in poses.items():
        xform = UsdGeom.Xformable(stage.GetPrimAtPath(top.AppendChild(name)))
        xform.ClearXformOpOrder()
        rotation = pose.ExtractRotationQuat()
        for op, value in (
            (xform.AddTranslateOp, pose.ExtractTranslation()),
            (xform.AddOrientOp, rotation),
            (xform.AddScaleOp, Gf.Vec3d(1.0, 1.0, 1.0)),
        ):
            attr_name = f'xformOp:{op.__name__[3:-2].lower()}'
            xform.GetPrim().RemoveProperty(attr_name)
            op(UsdGeom.XformOp.PrecisionDouble).Set(value)
    layer.Save()


def convert(out_dir: Path, station: spec.Station) -> tuple[Path, Path]:
    """The robot USD and the stand USD of ``station``, written into ``out_dir``.

    The fixed joints stay, so the ``gripper`` links keep prims of their own. The mesh colliders become convex hulls.
    A station with a look paints every robot visual its ``arm_rgb``, and each wrist case the case colour. Without a
    look, Isaac Sim 6 paints the robot in the rig's white and black, and Isaac Sim 5 shows it near white. The finger
    colliders get the friction of ``station.fingers``.
    """
    urdf = out_dir / 'yam_bimanual.urdf'
    urdf.write_text(spec.bimanual_urdf(station))
    stand = out_dir / 'yam_stand.usda'
    plain = ISAACLAB_USES_XYZW and station.look is None
    stand.write_text(spec.stand_usda(station, spec.PLAIN_RGB) if plain else spec.stand_usda(station))
    converter = UrdfConverter(
        UrdfConverterCfg(
            asset_path=str(urdf),
            usd_dir=str(out_dir),
            usd_file_name='yam_bimanual.usd',
            fix_base=True,
            merge_fixed_joints=False,
            self_collision=False,
            make_instanceable=False,
            force_usd_conversion=True,
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=100.0, damping=1.0)
            ),
            **_importer_args(),
        )
    )
    _flatten_links(Usd.Stage.Open(converter.usd_path))
    _make_mimic_rigid(Usd.Stage.Open(converter.usd_path))
    if station.look is not None:
        _paint_robot(Usd.Stage.Open(converter.usd_path), station.look, station.wrist_case)
    elif plain:
        _paint_plain(Usd.Stage.Open(converter.usd_path))
    _bind_finger_friction(Usd.Stage.Open(converter.usd_path), station.fingers)
    return Path(converter.usd_path), stand


def apply_look(station: spec.Station) -> None:
    """Set the render settings of ``station``'s look, if it has one. A new env sets RTX's defaults again, so this runs
    after each build."""
    if station.look is None:
        return
    settings = carb.settings.get_settings()
    for key, value in station.look.settings().items():
        settings.set(key, list(value) if isinstance(value, tuple) else value)


def _per_joint(values: Any) -> dict[str, float]:
    return {f'.*_{joint}': float(v) for joint, v in zip(spec.ARM_JOINTS, values, strict=True)}


def _camera(name: str, station: spec.Station) -> TiledCameraCfg:
    cam = station.cameras[name]
    width, height = station.camera_size
    return TiledCameraCfg(
        prim_path=f'{{ENV_REGEX_NS}}/robot/{cam.parent}/{name}',
        height=height,
        width=width,
        data_types=['rgb'],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=spec.CAMERA_FOCAL_LENGTH,
            focus_distance=28.0,
            horizontal_aperture=cam.horizontal_aperture,
            vertical_aperture=cam.vertical_aperture,
            clipping_range=(0.01, 20.0),
        ),
        offset=TiledCameraCfg.OffsetCfg(pos=cam.pos, rot=cam.rot_wxyz, convention='opengl'),
    )


def _cameras(station: spec.Station) -> dict[str, TiledCameraCfg]:
    return {name: _camera(name, station) for name in station.cameras}


def _robot_cfg(robot_usd: Path, stand_usd: Path, station: spec.Station) -> type:
    """The robot cfg class at ``station``: the two arms on one base plate as one fixed-base articulation, and the three
    cameras.

    Gravity is off on the robot, as the real arms compensate it.
    """

    class YamCfg:
        robot = ArticulationCfg(
            prim_path='{ENV_REGEX_NS}/robot',
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(robot_usd),
                activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=5.0),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=False,
                    solver_position_iteration_count=64,
                    solver_velocity_iteration_count=4,
                    # The importer of Isaac Sim 6 fixes the base plate to the robot's own prim, a joint that Isaac Lab 3
                    # does not take for one to the world. It would fail to add a second one.
                    fix_root_link=None if ISAACLAB_USES_XYZW else True,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.0),
                rot=(1.0, 0.0, 0.0, 0.0),
                joint_pos={
                    **{
                        f'{side}_{joint}': q
                        for side in spec.SIDES
                        for joint, q in zip(spec.ARM_JOINTS, station.home_joints[side], strict=True)
                    },
                    f'.*_{spec.FINGER_JOINT}': spec.FINGER_OPEN,
                    f'.*_{spec.FINGER_MIMIC_JOINT}': spec.FINGER_OPEN,
                },
                joint_vel={'.*': 0.0},
            ),
            soft_joint_pos_limit_factor=1.0,
            actuators={
                'arms': ImplicitActuatorCfg(
                    joint_names_expr=[f'.*_{joint}' for joint in spec.ARM_JOINTS],
                    stiffness=_per_joint(spec.ARM_STIFFNESS),
                    damping=_per_joint(spec.ARM_DAMPING),
                    effort_limit_sim=_per_joint(spec.ARM_EFFORT),
                    velocity_limit_sim=_per_joint(spec.ARM_VELOCITY),
                    armature=_per_joint(spec.ARM_ARMATURE),
                ),
                'fingers': ImplicitActuatorCfg(
                    joint_names_expr=[f'.*_{spec.FINGER_JOINT}'],
                    stiffness=station.fingers.stiffness,
                    damping=station.fingers.damping,
                    effort_limit_sim=station.fingers.effort,
                    velocity_limit_sim=station.fingers.velocity,
                    armature=station.fingers.armature,
                ),
                # The mimic joint follows joint7, so it gets no drive of its own.
                'finger_mimic': ImplicitActuatorCfg(
                    joint_names_expr=[f'.*_{spec.FINGER_MIMIC_JOINT}'],
                    stiffness=0.0,
                    damping=0.0,
                    armature=station.fingers.armature,
                ),
            },
        )

    # The cameras go on before configclass, as fields named for their image obs keys. The labels go on after it, so
    # that configclass does not make them fields.
    for name, camera in _cameras(station).items():
        setattr(YamCfg, name, camera)
    YamCfg = configclass(YamCfg)
    # Isaac Lab 3 sets each field of every dataclass that a config instance carries, and ``TableFixtureCfg`` is frozen.
    # RoboLab only reads the label, so it goes on as a plain namespace of the same fields.
    stand = TableFixtureCfg(usd_path=str(stand_usd), frame='robot')
    YamCfg.table_fixture = SimpleNamespace(**dataclasses.asdict(stand))  # pyright: ignore[reportAttributeAccessIssue]
    YamCfg.ee_recorder_bodies = dict(spec.EE_RECORDER_BODIES)  # pyright: ignore[reportAttributeAccessIssue]
    return YamCfg


def _joint_ids(robot: Any, names: list[str]) -> list[int]:
    return [robot.data.joint_names.index(name) for name in names]


def arm_joint_pos(env: ManagerBasedRLEnv, side: str) -> Any:
    robot = env.scene['robot']
    return as_torch(robot.data.joint_pos)[:, _joint_ids(robot, [f'{side}_{j}' for j in spec.ARM_JOINTS])]


def gripper_pos(env: ManagerBasedRLEnv, side: str) -> Any:
    """The grip of ``side``: 0 open, 1 closed."""
    robot = env.scene['robot']
    q = as_torch(robot.data.joint_pos)[:, _joint_ids(robot, [f'{side}_{spec.FINGER_JOINT}'])]
    return (spec.FINGER_OPEN - q) / (spec.FINGER_OPEN - spec.FINGER_CLOSED)


def _ee_in_root(env: ManagerBasedRLEnv, side: str) -> Any:
    robot = env.scene['robot']
    body = robot.data.body_names.index(f'{side}_{spec.GRIPPER_SITE}')
    return subtract_frame_transforms(
        as_torch(robot.data.root_pos_w),
        as_torch(robot.data.root_quat_w),
        as_torch(robot.data.body_pos_w)[:, body, :],
        as_torch(robot.data.body_quat_w)[:, body, :],
    )


def ee_pos(env: ManagerBasedRLEnv, side: str) -> Any:
    """The ``gripper`` link position of ``side`` in the robot root frame."""
    return _ee_in_root(env, side)[0]


def ee_quat(env: ManagerBasedRLEnv, side: str) -> Any:
    """The ``gripper`` link orientation of ``side`` in the robot root frame, wxyz."""
    return quat_isaaclab_to_wxyz(_ee_in_root(env, side)[1])


def _proprio_post_init(self: Any) -> None:
    self.enable_corruption = False
    self.concatenate_terms = False


# The terms of each arm, named by ``yam_spec.proprio_term``.
_PROPRIO_TERMS = {
    spec.PROPRIO_JOINT_POS: (arm_joint_pos, None),
    spec.PROPRIO_GRIP: (gripper_pos, (0.0, 1.0)),
    spec.PROPRIO_EE_POS: (ee_pos, None),
    spec.PROPRIO_EE_QUAT: (ee_quat, None),
}
YamProprioceptionObservationCfg = configclass(
    type(
        'YamProprioceptionObservationCfg',
        (ObsGroup,),
        {
            **{
                spec.proprio_term(side, term): ObsTerm(func=func, params={'side': side}, clip=clip)
                for side in spec.SIDES
                for term, (func, clip) in _PROPRIO_TERMS.items()
            },
            '__post_init__': _proprio_post_init,
        },
    )
)


def _action_term(joints: tuple[str, ...]) -> Any:
    """The joint targets of ``joints``. A grip in [0, 1] maps linearly from the open finger to the closed finger."""
    grip = joints[0].endswith(spec.FINGER_JOINT)
    return mdp.JointPositionActionCfg(
        asset_name='robot',
        joint_names=list(joints),
        preserve_order=True,
        use_default_offset=False,
        scale=spec.FINGER_CLOSED - spec.FINGER_OPEN if grip else 1.0,
        offset=spec.FINGER_OPEN if grip else 0.0,
    )


# The 14 action values, one term per ``yam_spec.ACTION_TERMS`` entry, in its order.
YamJointPositionActionCfg = configclass(
    type('YamJointPositionActionCfg', (), {name: _action_term(joints) for name, joints in spec.ACTION_TERMS})
)


def _camera_names_cfg(station: spec.Station) -> type:
    """Names the three robot cameras for ``generate_image_obs_from_cameras``. The robot cfg spawns them."""
    return configclass(type('_YamCameraCfg', (), _cameras(station)))


def _look_light_cfg(look: spec.Look) -> type:
    """The light cfg of ``look``: one distant light pointing straight down. The ambient light is a render setting."""
    sun = AssetBaseCfg(
        prim_path='/World/look_sun',
        spawn=sim_utils.DistantLightCfg(intensity=look.sun, color=(1.0, 1.0, 1.0), angle=0.53),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 5.0), rot=(1.0, 0.0, 0.0, 0.0)),
    )
    return configclass(type('_LookLightCfg', (), {'look_sun': sun}))


@configclass
class _NoBackgroundCfg:
    """No background: the scene's own walls bound the views of a station with a look."""


def register_envs(task: list[str], robot_usd: Path, stand_usd: Path, station: spec.Station) -> Any:
    """Register the RoboLab task envs of ``task`` with the YAM robot at ``station``, its three cameras and joint
    position actions.

    The envs step physics every ``station.physics_dt`` and the policy every ``station.decimation`` physics steps: at
    the rig, 120 Hz and 15 Hz.
    """
    viewport_cam_cfg = generate_image_obs_from_cameras([EgocentricMirroredWideAngleHighCameraCfg])
    image_obs_cfg = generate_image_obs_from_cameras([_camera_names_cfg(station)])
    observation_cfg = generate_obs_cfg({
        'image_obs': image_obs_cfg(),
        'proprio_obs': YamProprioceptionObservationCfg(),
        'viewport_cam': viewport_cam_cfg(),
    })
    return auto_discover_and_create_cfgs(
        task_dir=TASK_DIR,
        task_subdirs=DEFAULT_TASK_SUBFOLDERS,
        tasks=task,
        pattern='*.py',
        env_postfix='YamJointPosition',
        observations_cfg=observation_cfg(),
        actions_cfg=YamJointPositionActionCfg(),
        robot_cfg=_robot_cfg(robot_usd, stand_usd, station),
        # The robot cfg spawns the three cameras. Listing them here spawns them before the robot.
        camera_cfg=[EgocentricMirroredWideAngleHighCameraCfg],
        lighting_cfg=SphereLightCfg if station.look is None else _look_light_cfg(station.look),
        background_cfg=HomeOfficeBackgroundCfg if station.look is None else _NoBackgroundCfg,
        contact_gripper=copy.deepcopy(spec.CONTACT_GRIPPER),
        gripper_closure_cfg=copy.deepcopy(spec.GRIPPER_CLOSURE),
        dt=station.physics_dt,
        render_interval=station.decimation,
        decimation=station.decimation,
        seed=1,
    )
