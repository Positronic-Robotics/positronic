"""Stand-ins for the vendor packages that the drivers and the GUI import, for a sync that leaves a package out.

The Python-side logic of a driver needs no vendor behaviour, so a stub binds only the names that the driver binds at
import. A test that needs a vendor to compute something replaces the class that wraps it.
"""

import importlib.machinery
import importlib.util
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

FRANKA = 'positronic_franka'
I2RT = 'i2rt'
RCTLSTD = 'rctlstd'
PYMODBUS = 'pymodbus'
PYZED = 'pyzed'
LINUXPY = 'linuxpy'
DEARPYGUI = 'dearpygui'
TROSSEN = 'trossen_arm'


def _module(name: str, **names) -> types.ModuleType:
    module = types.ModuleType(name)
    # `importlib.util.find_spec` raises on a module in `sys.modules` whose spec is None
    module.__spec__ = importlib.machinery.ModuleSpec(name, None)
    module.__dict__.update(names)
    return module


def _franka() -> list[types.ModuleType]:
    """The names ``positronic_franka`` gives the Franka driver. Reached as ``franka.pf.*``, never imported."""

    class GoalStatus(Enum):
        REACHED = 'reached'
        IN_FLIGHT = 'in_flight'
        ABORTED = 'aborted'
        BOUNDED = 'bounded'

    class RobotMode(Enum):
        Other = 0
        Idle = 1
        Move = 2
        Guiding = 3
        Reflex = 4
        UserStopped = 5
        AutomaticErrorRecovery = 6

    class InternalImpedance:
        def __init__(self, k_theta=(3000.0, 3000.0, 3000.0, 2500.0, 2500.0, 2000.0, 2000.0)):
            self.k_theta = list(k_theta)

    class SoftwareImpedance:
        def __init__(
            self,
            kq=(40.0, 30.0, 50.0, 25.0, 35.0, 25.0, 10.0),
            kqd=(4.0, 6.0, 5.0, 5.0, 3.0, 2.0, 1.0),
            kx=(750.0, 750.0, 750.0, 15.0, 15.0, 15.0),
            kxd=(37.0, 37.0, 37.0, 2.0, 2.0, 2.0),
            *,
            stiffness_point=(0.0, 0.0, 0.0),
            max_reference_speed=(1.5,) * 7,
            max_tool_point_speed=None,
            tool_point=(0.0, 0.0, 0.0),
        ):
            self.kq, self.kqd, self.kx, self.kxd = list(kq), list(kqd), list(kx), list(kxd)
            self.stiffness_point = list(stiffness_point)
            self.max_reference_speed = list(max_reference_speed)
            self.max_tool_point_speed = max_tool_point_speed
            self.tool_point = list(tool_point)

    class SideKind:
        """As the pybind11 enum of the binding: not an ``Enum``, and ``SideKind[name]`` raises TypeError."""

        SURFACE: 'SideKind'
        VIRTUAL: 'SideKind'
        __members__: dict[str, 'SideKind']

        def __init__(self, name: str, value: int):
            self.name, self.value = name, value

        def __repr__(self) -> str:
            return f'<SideKind.{self.name}: {self.value}>'

    SideKind.__members__ = {name: SideKind(name, value) for value, name in enumerate(('SURFACE', 'VIRTUAL'))}
    SideKind.SURFACE, SideKind.VIRTUAL = SideKind.__members__.values()

    @dataclass(frozen=True)
    class Side:
        name: str
        kind: SideKind
        n: np.ndarray
        d: float
        pad_allowance: float = field(kw_only=True)
        rigid_allowance: float = field(kw_only=True)

    @dataclass(frozen=True)
    class WorkspaceBounds:
        sides: list[Side]
        base_pose: np.ndarray = field(default_factory=lambda: np.eye(4))
        touch_speed: float = field(default=0.05, kw_only=True)
        press_cap: float = field(default=10.0, kw_only=True)

    class ControlHeldElsewhere(RuntimeError):
        def __init__(self, host: str, holder: str | None):
            super().__init__(host, holder)
            self.host = host
            self.holder = holder

    class ProgrammingModeError(RuntimeError):
        def __str__(self) -> str:
            return 'Desk is in Programming mode, so it refuses FCI.'

    class JointRecoveryRequired(RuntimeError):
        def __init__(self, joints: dict[str, tuple[int, ...]]):
            super().__init__(joints)
            self.joints = joints

        def __str__(self) -> str:
            return f'Desk demands a recovery at the robot: {self.joints}'

    vendor = _module(
        f'{FRANKA}._franka',
        GoalStatus=GoalStatus,
        RobotMode=RobotMode,
        SideKind=SideKind,
        Side=Side,
        WorkspaceBounds=WorkspaceBounds,
        Goal=object,
        State=object,
        Robot=object,
        RealtimeConfig=types.SimpleNamespace(Ignore=object()),
        InternalImpedance=InternalImpedance,
        SoftwareImpedance=SoftwareImpedance,
        ReferenceEnvelopeError=type('ReferenceEnvelopeError', (Exception,), {}),
    )
    desk = _module(
        f'{FRANKA}.desk',
        Desk=object,
        SafetyControllerError=type('SafetyControllerError', (RuntimeError,), {}),
        ProgrammingModeError=ProgrammingModeError,
        ControlHeldElsewhere=ControlHeldElsewhere,
        JointRecoveryRequired=JointRecoveryRequired,
        SELF_TEST_LEAD_SEC=3600,
    )
    return [_module(FRANKA, _franka=vendor, desk=desk), vendor, desk]


def _i2rt() -> list[types.ModuleType]:
    """The names the YAM driver imports."""

    def get_yam_robot(*_args, **_kwargs):
        raise RuntimeError('no YAM chain here; a test replaces this factory')

    def motor_interface(*_args, **_kwargs):
        raise RuntimeError('no CAN interface here; a test replaces this class')

    get_robot = _module(f'{I2RT}.robots.get_robot', get_yam_robot=get_yam_robot)
    utils = _module(f'{I2RT}.robots.utils', GripperType=Enum('GripperType', ['LINEAR_4310']))
    robots = _module(f'{I2RT}.robots', get_robot=get_robot, utils=utils)

    class DMChainCanInterface:
        """i2rt's CAN motor chain. The driver hooks its class at each open; a test replaces the chain itself."""

    dm_driver = _module(
        f'{I2RT}.motor_drivers.dm_driver',
        DMSingleMotorCanInterface=motor_interface,
        DMChainCanInterface=DMChainCanInterface,
    )
    motor_drivers = _module(f'{I2RT}.motor_drivers', dm_driver=dm_driver)
    package = _module(I2RT, robots=robots, motor_drivers=motor_drivers)
    return [package, robots, get_robot, utils, motor_drivers, dm_driver]


def _rctlstd() -> list[types.ModuleType]:
    """The module the CRON controller imports."""
    rctlext = _module(f'{RCTLSTD}.rctlext')
    return [_module(RCTLSTD, rctlext=rctlext), rctlext]


def _pymodbus() -> list[types.ModuleType]:
    """The names the gripper drivers import."""
    client = _module(f'{PYMODBUS}.client')
    modbus_exception = type('ModbusException', (Exception,), {})
    exceptions = _module(
        f'{PYMODBUS}.exceptions',
        ModbusException=modbus_exception,
        ModbusIOException=type('ModbusIOException', (modbus_exception,), {}),
        ConnectionException=type('ConnectionException', (modbus_exception,), {}),
    )
    return [_module(PYMODBUS, client=client, exceptions=exceptions), client, exceptions]


def _pyzed() -> list[types.ModuleType]:
    """``pyzed.sl``. The ZED driver reaches into it only inside ``run``."""
    sl = _module(f'{PYZED}.sl')
    return [_module(PYZED, sl=sl), sl]


def _linuxpy() -> list[types.ModuleType]:
    """The names the Linux video driver and the pedal reader import. They reach them only inside ``run``."""
    device = _module(
        f'{LINUXPY}.video.device',
        BufferFlag=object,
        Device=object,
        Frame=object,
        PixelFormat=object,
        V4L2Error=type('V4L2Error', (Exception,), {}),
        VideoCapture=object,
    )
    video = _module(f'{LINUXPY}.video', device=device)
    input_device = _module(f'{LINUXPY}.input.device', Device=object)
    input_ = _module(f'{LINUXPY}.input', device=input_device)
    return [_module(LINUXPY, video=video, input=input_), video, device, input_, input_device]


def _dearpygui() -> list[types.ModuleType]:
    """``dearpygui.dearpygui``, which an aarch64 sync leaves out. The GUI reaches into it only outside ``__init__``."""
    dpg = _module(f'{DEARPYGUI}.dearpygui')
    return [_module(DEARPYGUI, dearpygui=dpg), dpg]


def _trossen() -> list[types.ModuleType]:
    """The names ``trossen_arm`` gives the Trossen driver, which reaches them as ``trossen_arm.*``."""

    class Mode(Enum):
        idle = 'idle'
        position = 'position'
        external_effort = 'external_effort'

    class Model(Enum):
        wxai_v0 = 'wxai_v0'

    return [
        _module(
            TROSSEN,
            Mode=Mode,
            Model=Model,
            StandardEndEffector=types.SimpleNamespace(wxai_v0_follower=object(), wxai_v0_leader=object()),
            TrossenArmDriver=object,
            RobotOutput=object,
            RuntimeError=type('RuntimeError', (RuntimeError,), {}),
        )
    ]


_STUBS: dict[str, Callable[[], list[types.ModuleType]]] = {
    FRANKA: _franka,
    I2RT: _i2rt,
    RCTLSTD: _rctlstd,
    PYMODBUS: _pymodbus,
    PYZED: _pyzed,
    LINUXPY: _linuxpy,
    DEARPYGUI: _dearpygui,
    TROSSEN: _trossen,
}
# Each driver reaches into these only inside the functions that use them, so an empty module carries the import
_EMPTY = ('scservo_sdk', 'placo', 'pyaudio', 'depthai')
PACKAGES = (*_STUBS, *_EMPTY)


def install() -> None:
    """Put a stub into ``sys.modules`` for each package of ``PACKAGES`` that is absent."""
    for name in PACKAGES:
        if importlib.util.find_spec(name) is None:
            stubs = _STUBS[name]() if name in _STUBS else [_module(name)]
            sys.modules.update({stub.__name__: stub for stub in stubs})
