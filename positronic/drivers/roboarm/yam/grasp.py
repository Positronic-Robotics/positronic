"""The values of the shared grasp control for a YAM gripper."""

from positronic.drivers.gripper.grasp import GraspTuning

# Defaults measured on one arm, except ``stand_speed_rad_s``, ``pressing_share`` and ``free_effort_share``, measured on
# two, and ``damping_lag_s`` and ``free_close_s``, chosen in a simulation.
DEFAULT_GRASP = GraspTuning(
    close_rate_per_s=2.0,  # the motor then meets an object at about 10 rad/s
    touch_effort_nm=0.8,  # a free close at that rate peaks at 0.6 Nm; a touch passes 1.9 Nm
    launch_s=0.06,  # a close from rest peaks at about 1 Nm in this time
    open_margin_rad=0.02,  # about 0.3 mm of jaw
    stand_speed_rad_s=0.1,  # about 7 steps of the speed in a DM4310 reply; a stroke in 64 s is this fast
    # In the mean of a launch, a motor that presses an object reports the cap, and a free motor reports its friction:
    # about 0.1 Nm, under a cap of 0.6 Nm.
    pressing_share=2 / 3,
    damping_lag_s=0.02,  # a shake at 30 Hz passes this low pass at a quarter of its size
    free_close_s=0.15,  # about 5 periods of the speed ripple of a free motor under the cap
    free_effort_share=0.5,  # a free motor reports its friction: 0.07 to 0.2 Nm, under a cap of 0.6 Nm
)

MAX_GRASP_STEP_S = 0.01  # i2rt warns when its control loop runs below 100 Hz
