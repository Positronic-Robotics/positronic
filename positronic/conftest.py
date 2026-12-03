"""Stand-ins for the vendor packages that the drivers import.

Each package below ships only in an extra or a vendor wheel, so a default sync cannot import the driver modules. The
Python-side logic of a driver needs no vendor behaviour, so a stub binds only the names that the driver binds at
import. A test that needs a vendor to compute something replaces the class that wraps it. A stub goes into
``sys.modules`` for the whole session, and only where the real package is absent.
"""

import importlib.util
import sys
import types
from enum import Enum

FRANKA = 'positronic_franka'
I2RT = 'i2rt'
RCTLSTD = 'rctlstd'
PYMODBUS = 'pymodbus'
PYZED = 'pyzed'
LINUXPY = 'linuxpy'


def _install_franka_stub() -> None:
    """Bind the names ``positronic_franka`` gives the Franka driver. Reached as ``franka.pf.*``, never imported."""

    class GoalStatus(Enum):
        REACHED = 'reached'
        IN_FLIGHT = 'in_flight'
        ABORTED = 'aborted'
        BOUNDED = 'bounded'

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

    vendor = types.ModuleType(f'{FRANKA}._franka')
    vendor.__dict__.update(
        GoalStatus=GoalStatus,
        Goal=object,
        State=object,
        Robot=object,
        RealtimeConfig=types.SimpleNamespace(Ignore=object()),
        InternalImpedance=InternalImpedance,
        SoftwareImpedance=SoftwareImpedance,
    )

    class ControlHeldElsewhere(RuntimeError):
        def __init__(self, host: str, holder: str | None):
            super().__init__(host, holder)
            self.host = host
            self.holder = holder

    class ProgrammingModeError(RuntimeError):
        def __str__(self) -> str:
            return 'Desk is in Programming mode, so it refuses FCI.'

    desk = types.ModuleType(f'{FRANKA}.desk')
    desk.__dict__.update(
        Desk=object,
        SafetyControllerError=type('SafetyControllerError', (RuntimeError,), {}),
        ProgrammingModeError=ProgrammingModeError,
        ControlHeldElsewhere=ControlHeldElsewhere,
        SELF_TEST_LEAD_SEC=3600,
    )

    package = types.ModuleType(FRANKA)
    package.__dict__.update(_franka=vendor, desk=desk)

    sys.modules.update({stub.__name__: stub for stub in (package, vendor, desk)})


def _install_i2rt_stub() -> None:
    """Bind the names the YAM driver imports. A test hands the driver a chain of its own."""

    def get_yam_robot(*_args, **_kwargs):
        raise RuntimeError('no YAM chain here; a test replaces this factory')

    def motor_interface(*_args, **_kwargs):
        raise RuntimeError('no CAN interface here; a test replaces this class')

    get_robot = types.ModuleType(f'{I2RT}.robots.get_robot')
    get_robot.__dict__.update(get_yam_robot=get_yam_robot)
    utils = types.ModuleType(f'{I2RT}.robots.utils')
    utils.__dict__.update(GripperType=Enum('GripperType', ['LINEAR_4310']))
    robots = types.ModuleType(f'{I2RT}.robots')
    robots.__dict__.update(get_robot=get_robot, utils=utils)
    dm_driver = types.ModuleType(f'{I2RT}.motor_drivers.dm_driver')
    dm_driver.__dict__.update(DMSingleMotorCanInterface=motor_interface)
    motor_drivers = types.ModuleType(f'{I2RT}.motor_drivers')
    motor_drivers.__dict__.update(dm_driver=dm_driver)
    package = types.ModuleType(I2RT)
    package.__dict__.update(robots=robots, motor_drivers=motor_drivers)

    sys.modules.update({stub.__name__: stub for stub in (package, robots, get_robot, utils, motor_drivers, dm_driver)})


def _install_rctlstd_stub() -> None:
    """Bind the module the CRON controller imports. A test replaces the handle ``controller.rctl`` with a fake."""
    rctlext = types.ModuleType(f'{RCTLSTD}.rctlext')
    package = types.ModuleType(RCTLSTD)
    package.__dict__.update(rctlext=rctlext)
    sys.modules.update({stub.__name__: stub for stub in (package, rctlext)})


def _install_pymodbus_stub() -> None:
    """Bind the names the gripper drivers import. A test hands the driver a fake client of its own."""
    client = types.ModuleType(f'{PYMODBUS}.client')
    exceptions = types.ModuleType(f'{PYMODBUS}.exceptions')
    modbus_exception = type('ModbusException', (Exception,), {})
    exceptions.__dict__.update(
        ModbusException=modbus_exception,
        ModbusIOException=type('ModbusIOException', (modbus_exception,), {}),
        ConnectionException=type('ConnectionException', (modbus_exception,), {}),
    )
    package = types.ModuleType(PYMODBUS)
    package.__dict__.update(client=client, exceptions=exceptions)
    sys.modules.update({stub.__name__: stub for stub in (package, client, exceptions)})


def _install_pyzed_stub() -> None:
    """Bind ``pyzed.sl``. The ZED driver reaches into it only inside ``run``."""
    sl = types.ModuleType(f'{PYZED}.sl')
    package = types.ModuleType(PYZED)
    package.__dict__.update(sl=sl)
    sys.modules.update({stub.__name__: stub for stub in (package, sl)})


def _install_linuxpy_stub() -> None:
    """Bind the names the Linux video driver imports. It reaches them only inside ``run``."""
    device = types.ModuleType(f'{LINUXPY}.video.device')
    device.__dict__.update(Device=object, PixelFormat=object)
    video = types.ModuleType(f'{LINUXPY}.video')
    video.__dict__.update(device=device)
    package = types.ModuleType(LINUXPY)
    package.__dict__.update(video=video)
    sys.modules.update({stub.__name__: stub for stub in (package, video, device)})


_STUBS = {
    FRANKA: _install_franka_stub,
    I2RT: _install_i2rt_stub,
    RCTLSTD: _install_rctlstd_stub,
    PYMODBUS: _install_pymodbus_stub,
    PYZED: _install_pyzed_stub,
    LINUXPY: _install_linuxpy_stub,
}
# Each driver reaches into these only inside the functions that use them, so an empty module carries the import
_EMPTY_STUBS = ('scservo_sdk', 'placo', 'pyaudio', 'depthai')

for _name, _install in _STUBS.items():
    if importlib.util.find_spec(_name) is None:
        _install()

for _name in _EMPTY_STUBS:
    if importlib.util.find_spec(_name) is None:
        sys.modules[_name] = types.ModuleType(_name)
