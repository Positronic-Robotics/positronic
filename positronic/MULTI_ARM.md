# Signals of a robot with more than one arm

`positronic/keys.py` names the signals of each arm. Every embodiment, sim adapter, codec, policy and recording
uses these names.

## The names

A robot with one arm uses the bare name of each channel and signal. A robot with more than one arm puts the name of
the arm after the channel. For example, the joint signal of the left arm is `robot_state.left.q`.

Do not write a per-arm name as a literal or as an f-string. `positronic/keys.py` is the source of the names:

- `keys.arm_channel(channel, arm)` gives the name of a channel of `arm`.
- `keys.arm_signal(signal, arm)` gives the name of a recorded signal of `arm` from its one-arm name.
- `keys.ONE_ARM` and `keys.BIMANUAL_ARMS` give the arms of an embodiment, in order. The arm `None` is the arm of a
  one-arm robot, and both functions return the bare name for it.

Each list with one entry per arm follows the order of these arms, for example the static meta and the state vector
of a codec.

An entry of the statics that has a value for each arm, such as `eval_keys.MOUNTS`, uses the joint signal of the arm
as its key: `keys.arm_signal(keys.JOINTS, side)`. The handlers that a trial calls before it starts follow the same
rule: `keys.arm_channel(eval_keys.ARM, side)`.

## A new embodiment with more than one arm

- A simulator behind the env wire: its `EnvAdapter` states the names of its arms in `arms` and `grip_arms`.
  `remote_embodiment` then makes the channels and the static meta of each arm.
- A real rig with two arms: make the driver of each arm, and give them to `cfg.embodiment.bimanual` keyed by side.
  It makes the channels, the handlers and the static meta of each arm. Each driver has the ports of
  `cfg.embodiment.BimanualArm` and gives its world-frame mount as `base_pose`. For example,
  `cfg.embodiment.yam_bimanual` makes two YAM drivers and calls it.
- A codec or a policy takes the arms as a parameter, for example `FlipGrip(arms=keys.BIMANUAL_ARMS)` or
  `channel_suffix=side`, and names the fields of each arm with `keys.arm_channel` and `keys.arm_signal`.

An env server runs in its own interpreter and cannot import positronic. So `simulator/env_server/protocol.py`, the
sides of `simulator/robolab/yam_spec.py` and the arms of `simulator/amazon_abc/mapping.py` repeat the names. A test
keeps each copy equal to `positronic.keys`.
