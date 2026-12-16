# Signals of a robot with more than one arm

`positronic/keys.py` names the signals of each arm. Every embodiment, sim adapter, codec, policy and recording
uses these names.

## The names

A one-arm robot uses the bare names. Its channels are `robot_state`, `grip`, `robot_setpoint`, `robot_command` and
`target_grip`, and its recorded signals are `robot_state.q`, `robot_state.ee_pose`, `robot_command.pose` and so on.

A robot with more than one arm puts the name of the arm after the channel. Its channels are `robot_state.left`,
`grip.left`, `robot_command.left`, `target_grip.left`, and its recorded signals are `robot_state.left.q`,
`robot_command.left.pose` and so on.

Two functions apply this rule. Do not write a per-arm name as a literal or as an f-string.

- `keys.arm_channel(channel, arm)` gives the name of a channel of `arm`.
- `keys.arm_signal(signal, arm)` gives the name of a recorded signal of `arm` from its one-arm name:
  `arm_signal(JOINTS, 'left')` is `robot_state.left.q`.

The arm `None` is the arm of a one-arm robot, so both functions return the bare name for it.

The arms of an embodiment are a tuple of names. `keys.ONE_ARM` is `(None,)`. `keys.BIMANUAL_ARMS` is
`('left', 'right')`. Each list with one entry per arm follows the order of this tuple, for example the static meta
and the state vector of a codec. So the left arm comes first.

The handlers that a trial calls before it starts follow the same rule: `arm` and `gripper` for one arm, `arm.left`
and `gripper.left` for the left arm of two (`keys.arm_channel(eval_keys.ARM, side)`).

## Static meta

`eval.robot_static_meta(arms)` gives the `joint_signals`, the `pose_signals` and the `ee_frames` of the arms.
`ROBOT_STATIC_META` is the static meta of one arm. An entry of the statics that has a value for each arm, such as
`mounts` or the meta of each arm, uses the joint signal of the arm as the key: `keys.arm_signal(keys.JOINTS, side)`.

## A new embodiment with more than one arm

- A simulator behind the env wire: its `EnvAdapter` states the names of its arms in `arms` and `grip_arms`.
  `remote_embodiment` then makes the channels and the static meta of each arm.
- A real rig: `cfg.embodiment.yam_bimanual` makes the channels and the static meta of each arm with the functions
  above. A new two-arm rig does the same.
- A codec or a policy takes the arms as a parameter, for example `FlipGrip(arms=keys.BIMANUAL_ARMS)` or
  `channel_suffix=side`, and names the fields of each arm with `keys.arm_channel` and `keys.arm_signal`.

An env server runs in its own interpreter and cannot import positronic. So `simulator/env_server/protocol.py`, the
sides of `simulator/robolab/yam_spec.py` and the arms of `simulator/amazon_abc/mapping.py` repeat the names. A test
keeps each copy equal to `positronic.keys`.
