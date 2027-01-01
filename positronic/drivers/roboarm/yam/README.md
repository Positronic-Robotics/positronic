# YAM: the joint motion limits, the stream, the obstacles and the other arm

`Motion` (`roboarm/motion.py`) sets the speed, acceleration and jerk limit of each joint of a YAM arm, on each streamed
target. `StreamTuning` (`stream.py`) sets how a streamed target moves the arm within those limits. `Obstacles`
(`roboarm/obstacles.py`) sets the fixed obstacles that each move of the arm keeps clear of. The driver takes each as a
parameter of its own: `motion`, `stream` and `obstacles`. The configs are in
`positronic/cfg/hardware/roboarm/__init__.py`:

- `yam_motion` has the joint motion limits of a YAM arm. Each YAM embodiment uses it. Its defaults are in the table
  below. Set other values per joint with `yam_motion.override(speed=[...])`, for example on the `motion` of
  `yam_bimanual_yambox`.
- `yam_stream` has the stream defaults. Each YAM embodiment uses it.
- `yam_obstacles` has no obstacles. Each YAM embodiment except the yambox station uses it. `yambox_obstacles` sets the
  obstacles of `yam_bimanual_yambox`: the plate, the table, the walls, the camera stand, the floor and the stand under
  the plate.

## Joint motion limits

| Setting | Default | What it does |
| --- | --- | --- |
| `speed` | π rad/s on each joint | Caps the speed of each joint on each streamed target: a joint target, a followed Cartesian target, a posture turn and the servo. A streamed step that one joint would take too fast is scaled down on all joints, so the arm keeps its line in joint space. A step that an obstacle cuts slides along the obstacle with each joint within its own speed limit. A blocking move and a park move at the speed of their settle tuning (0.35 rad/s). |
| `accel` | none (`inf`) on each joint | Caps the acceleration of each joint on each streamed step: a joint target, a followed Cartesian target, a posture turn and the servo. With no cap, a streamed step keeps the speed limit alone. |
| `jerk` | 1000 rad/s³ on each joint | Caps the joint jerk of the servo. A step that a side, an obstacle, the other arm or the end of a joint range holds back can pass it. |

## Stream settings

| Setting | Default | What it does |
| --- | --- | --- |
| `turn_speed_rad_s` | 1.5 | The joint speed of a turn to another posture. |
| `turn_after_s` | 0.3 | How long a followed target must miss before the arm checks for another posture. This long after the last command, a turn holds, and so does a followed target that the check found out of reach. |
| `travel_cost_m_per_rad` | 0.02 | The cost of joint travel when the arm chooses a posture. A 300° turn costs as much as a miss of 10 cm. A higher value turns less often. |

The `servo_on` input of the driver chooses how a stream of world poses moves the arm. It is off until a message says
otherwise. A stream that starts while it is on runs on the servo that `StreamTuning.servo` tunes, in place of the
follow and the posture turn. The stream keeps this choice until the driver sends a joint target, a blocking
move, a hold or a park. So a run can switch the input between episodes, and each stream runs on one path. Each
setpoint of the driver says whether the servo sent its joints. So an episode records the path of each stream in the
`from_servo` signal of the setpoint of each arm, such as `robot_setpoint.from_servo`.

The servo moves an IK state toward the target. The joints that it sends follow the IK state as a critically damped
system. So a step of the target or a late tick bends the speed of the arm less, and the arm comes to a still target
without passing it. `ServoTuning.follow_rad_s` is the natural frequency of that system: 30 rad/s by default. A joint
trails a target that moves at a constant speed by 2 / `follow_rad_s` s, 67 ms, where no limit acts. A lower value moves
the arm more smoothly and later. Each motion limit slows all joints by one factor. So the hand goes on along the desk
where a side takes a part of each step. After a tick later than 80 ms, the servo starts again from rest.

The `servo_speed_share` input, from 0 to 1, sets how much of the joint speed of the servo each motor gets with its
target. At 0, the default, each motor gets the speed 0, so its damping brakes each move, and a moving joint trails its
target by about kd / kp seconds: 0.06 s on joints 1 to 3 and 0.15 s on joints 4 to 6 with the gains of i2rt. At 1, the
damping acts on the speed error alone. When the driver sends no servo step for 40 ms, the control thread of i2rt goes
back to the speed 0. The sim chain of i2rt takes no speed. The port `sent_speed_share` gives the share that the motors
got. It sends the share when it changes. Each episode records the share at its start and each change, as
`robot_setpoint.speed_share`, or as `robot_setpoint.{side}.speed_share` for an arm of a pair. No real arm has run a
share above 0.

## Obstacle settings

| Setting | Default | What it does |
| --- | --- | --- |
| `boxes` | none | Boxes in the world frame of the embodiment. |
| `fingertip_clearance_m` | 0.0 | The least gap between a fingertip and an obstacle. A negative value lets the fingertips press into the table. |
| `link_clearance_m` | 0.01 | The least gap between any other part of the arm and an obstacle. |
| `approach_rate_per_s` | 2.0 | A point of the arm moves toward an obstacle no faster than this times its gap, to first order in the step: 0.2 m/s at 10 cm. It stops at the gap of zero, checked at the joints each step reaches. Along the obstacle it moves freely. |

A posture that an obstacle blocks counts as a miss, so the arm turns to another posture that is clear of the
obstacles where one reaches the target. A turn that an obstacle stops on its straight joint path goes back to the
joints where it started, folds the arm, turns joint 1 and unfolds. The way back takes the arm off the obstacle before it
folds. A turn that stops again ends, and the arm reaches toward the target from where it is.

The arm keeps clear by points on its meshes: on the vertices, and on the faces no farther apart than 10 mm on a link
and 6 mm on a fingertip. Each point covers the mesh near it. An edge of an obstacle, such as the camera stand or the
edge of a wall, can still meet a face between its points: up to 4.5 mm into the clearance on a link and 2.5 mm on a
fingertip. The default `link_clearance_m` of 10 mm holds that. The other way, the cover of a point keeps the mesh off a
flat face by more than the clearance: a fingertip stops 3.5 mm on average and up to 6 mm farther from the table top.
A negative `fingertip_clearance_m` brings the fingertips nearer.

The points are on the meshes of the arm model, its links, its gripper and its fingertips, and on the `attachments` of
the driver. An attachment is a rigid part fixed to a link that the model does not hold, such as a wrist camera. Its
shape is a capsule, and its points are on the axis of the capsule, no farther apart than 10 mm. Each point covers the
capsule near it, and keeps `link_clearance_m` from each obstacle. The box and the self-collision clip of the guard check
the same capsules.

`yam_bimanual` gives each arm its ZED X One wrist camera and the bracket of the camera: `YAM_WRIST_CAMERA` and
`YAM_WRIST_CAMERA_BRACKET` in `positronic/cfg/hardware/roboarm/__init__.py`. The camera is on the -x side of the
gripper housing, behind the fingers. The capsules come from recorded views, to about 10 mm. They keep clear of the
base and of links 1 and 2 only, because the capsules of links 3 and 4 overlap them in poses that the arm takes.
`yam_bimanual_yambox_d405` gives each arm its D405 wrist camera and the bracket in three capsules, at the pose of the CAD
model of the bracket: `YAM_D405_WRIST_CAMERA`, `YAM_D405_WRIST_CAMERA_BRACKET` and
`YAM_D405_WRIST_CAMERA_BRACKET_BASE` in the same file. They keep clear of the same links.

The obstacles apply to each command to the chain: Cartesian and joint targets, policies and teleop, the park, the
start move and blocking moves. A streamed target inside an obstacle stops the arm at the obstacle. A blocking move
takes only a target clear of the obstacles: a joint target in an obstacle, or a Cartesian target whose every IK answer
is in an obstacle, is refused at once with a `ValueError`. With an acceleration limit, the step that an obstacle holds
back keeps the limit, unless only a sharper stop keeps the arm clear.

A streamed step keeps clear with the `GuardedStream` of `shared-kinematics`, and the servo with the same rule: a step
that an obstacle cuts slides along the obstacle, with each joint within its own speed and acceleration limit over the
time that the step counts. A streamed step counts one control tick of 10 ms at most. A step of the servo counts one
usual tick at most: the median of the last 15 ticks, 10 ms or longer. So the servo moves in real time also in a loop that
runs slower than 100 Hz, and one slow tick does not make a step longer. When the loop slows down while the arm moves,
the step grows to the new usual tick no faster than the joint acceleration limits allow.
The approach to an obstacle counts the same time. A blocking move, a hold and the park slide within the farthest joint
of their step.

## Two arms in one work space

With a `SharedSpace`, an arm keeps each of its parts away from each part of the other arm. The parts of a hand are the
gripper body, the fingers and the `attachments` on link 6, which carries the gripper. An attachment on another link
counts as a part of that link.

| Pair | Gap |
|---|---|
| a link and a link | 25 mm (`arm_gap_m`) |
| a part of a hand and a link | 5 mm (`hand_gap_m`) |
| a gripper body or an attachment on link 6, and one of the other arm | 5 mm (`hand_gap_m`) |
| a finger and a part of the other hand | none |

So the arms can hand over a small object, and nothing keeps a finger off the gripper body or the wrist camera of the
other arm. The guard checks each step to the chain at the joints sent and at the joints read. A step that takes a pair
apart is always free.

The two drivers send each other their parts in each tick, from `pose` of each arm to `other_pose` of the other arm.
`wire_embodiment` connects the two arms of an embodiment that have a `SharedSpace`. Exactly one of them has
`goes_back=True`. The guard is off without a `SharedSpace`. `cfg.embodiment.yam_bimanual` gives one to each arm with
`keep_arms_apart=True`: the right arm goes back.

- **Each arm holds the other for 0.3 s.** The arm that goes back returns along its own path, 0.5 rad at most. It then
  waits 1 s at most for the other arm to move on, and takes its command again. The path back goes through each check of
  the arm. An arm that a check stops on the path ends the way back and waits there.
- **A slide along the other arm that ends.** The target of the servo stands still, and so does the other arm. The arm
  then slides along the other arm toward its target. Where the joints turn `slide_rad` (0.03 rad) and the arm comes no nearer, the
  slide is over and the arm rests. It then takes only a free step, a step that brings it nearer to its target, or a step
  that moves a pair nearer than its gap clearly apart. A new target or a move of the other arm ends the rest. An arm
  that does not run on the servo does not rest this way.
- **No new pose of the other arm for 60 ms.** The arm holds still, and goes on with the next pose. A blocking move waits
  30 s for the first pose, then fails. An arm that parked and let go says so, and its last pose stands.
- **The park of a shutdown.** It does not wait for a silent arm. It keeps clear of the last pose of that arm.
- **A blocking move that the other arm holds.** It gets 10 s more than a free move, then answers `BOUNDED`.

The port `other_arm_bindings` of an arm counts the commands that the other arm held the arm short of, and each rest
where a slide ended. A recording keeps the count as `robot_state.{side}.guard.other_arm_bindings`. The arm meta carries
the gaps as `arm_gap` and `hand_gap`.

A gap can be smaller than its value for a short time. The pose of the other arm is one tick old or more, so the gap loses
the speed of approach times that age. At 0.5 m/s, a pose that is 10 ms old takes the whole 5 mm.

## Add or change a wall

An obstacle is a `box` config: its lower and its upper corner in meters, in the world frame of the embodiment. The
world frame of `yam_bimanual_yambox` has the table top at z 0.30 and the feet of the arms at x 0.30, y ±0.305, z 0.303.
The left arm is at +y.
The arms face +x.

1. Measure the wall from the feet of an arm, and add the position of the feet.
2. Add a box config beside `yambox_wall_right`, `yambox_wall_left` and `yambox_wall_front`:

   ```python
   yambox_wall_back = box.override(lower=[-0.65, -0.97, 0.0], upper=[-0.5, 0.97, 2.5])
   ```

3. Add it to the `boxes` list of `yambox_obstacles`.

To change a setting or a wall for one run, override it under the path of the embodiment on the command line. For
the yambox eval, where the embodiment is `--eval.embodiment=@positronic.cfg.embodiment.yam_bimanual_yambox`:

- `--eval.embodiment.obstacles.link_clearance_m=0.02` sets a setting.
- `--eval.embodiment.obstacles.boxes.2.upper=[1.62,-0.805,1.0]` moves the top of the right wall, the third obstacle.

## The sides of the workspace box

The guard of an arm with a `box` keeps each command inside the sides of the box. `slide_along_sides` sets what a side
does with a move toward it:

| `slide_along_sides` | At a side |
| --- | --- |
| `False` (default) | The side stops or slows the whole move. A target far under the desk can also hold the motion along the desk. |
| `True` | The side takes only the part of the move toward it. The gripper stops at the desk and goes on along it. |

With `True`, a part nears a side at up to `slide_approach_per_s` times its distance to it: 4/s by default, against the
2/s of an arm that does not slide. The command still stops at the desk, but the arm follows it late, so a higher rate
takes the fingers to the desk sooner and touches it harder. In simulation, the arm passes the desk by 5 mm at 6/s.

A streamed step that slides keeps each joint within its own speed and acceleration limit, except where a side or an
obstacle stops the step. The arm also stays clear of the `obstacles`. On the servo, the gripper can leave the line of a
target under the desk by some centimeters on the way, with each value.

The arm refuses a box whose `side_rule` is `toward_part` while `slide_along_sides` is False.

The guard also keeps the links, the gripper and the attachments of the arm clear of each other
(`clip_self_collision`). Two such parts at the limit of their clearance stop the whole move, also a move along the own
link. With `slide_along_own_links`, they take only the part of the move toward each other, so the arm goes on along its
link or away from it. It is off by default, and it needs `slide_along_sides`.

The follow of a Cartesian target holds two such parts at their limit as it holds a joint at the end of its range: the
other joints take the hand on toward the target. A posture in which such parts are nearer than their limit is not an
answer for a posture turn. Where the arm turns back and forth at such a limit and comes no nearer to a target that
stands still, it rests until the target moves. The servo does not know these limits.

The arm meta states `slide_along_sides` and `slide_along_own_links`, each False for an arm that runs no guard. With
`slide_along_sides`, it also states `slide_approach_per_s`.

## The range of joint 1

`joint1_range` is the lowest and the highest angle of joint 1, the base joint, in radians. By default an arm has the
range of the motor chain, -2.62 to 3.14 rad, so it can turn back past its own base. In a bimanual rig it can then touch
the other arm, or a part that stands behind the bases. `yam_bimanual` takes one range for each arm. Toward the other
arm, joint 1 of the left arm (+y) goes down and joint 1 of the right arm goes up. So this stops each arm 110 degrees
toward the other one:

```
--eval.embodiment.joint1_range='{"left": [-1.92, 3.14], "right": [-2.62, 1.92]}'
```

Each target stops at the range: joint and Cartesian targets, policies and teleop, and blocking moves, which end
`BOUNDED` there. The other joints of a joint target go on. An arm that starts past the range, for example after a person
turned it by hand, comes back from where it is at the speed of its move. The driver refuses a range that leaves out the
start pose or the parking pose, or that ends nearer to the parking pose than a park corrects joint 1 by. The range works with no `box`, and it looks at joint 1 only: it does not know where the
other arm or an obstacle is.

The arm meta states `joint1_range` where it is set.
