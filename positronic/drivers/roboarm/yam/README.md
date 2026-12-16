# YAM: the joint motion limits, the stream and the obstacles

`JointMotionLimits` (`roboarm/joint_motion.py`) sets the speed, acceleration and jerk limit of each joint, on each
move of a YAM arm. `StreamTuning` (`stream.py`) sets how a streamed target moves the arm within those limits.
`Obstacles` (`roboarm/obstacles.py`) sets the fixed obstacles that each move of the arm keeps clear of. The driver
takes each as a parameter of its own: `motion`, `stream` and `obstacles`. The configs are in
`positronic/cfg/hardware/roboarm/__init__.py`:

- `yam_motion` has the joint motion limits of a YAM arm. Each YAM embodiment uses it.
- `yam_stream` has the stream defaults. Each YAM embodiment uses it.
- `yam_obstacles` has no obstacles. Each YAM embodiment except the yambox station uses it. `yambox_obstacles` sets the
  obstacles of `yam_bimanual_yambox`: the plate, the table, the walls, the camera stand, the floor and the stand under
  the plate.

## Joint motion limits

| Setting | Default | What it does |
| --- | --- | --- |
| `speed` | 2.0 rad/s on joints 2 and 3, the shoulder and the elbow, and π rad/s on the other joints | Caps the speed of each joint on each move: a stream, a posture turn, the servo, a blocking move and a park. A step that one joint would take too fast is scaled down on all joints, so the arm keeps its line in joint space. A blocking move and a park also keep the speed of their settle tuning. |
| `accel` | 12 rad/s² on each joint | Caps the joint acceleration of a followed Cartesian target, of a posture turn and of the servo. A joint target keeps the speed limit alone, until a target that the driver refuses or the guard cuts, or a step that the guard holds. From there the acceleration limit holds until the arm stops on a target. |
| `jerk` | 1000 rad/s³ on each joint | Caps the joint jerk of the servo. |

## Stream settings

| Setting | Default | What it does |
| --- | --- | --- |
| `turn_speed_rad_s` | 1.5 | The joint speed of a turn to another posture. |
| `turn_after_s` | 0.3 | How long a followed target must miss before the arm checks for another posture. This long after the last command, a turn holds, and so does a followed target that the check found out of reach. |
| `travel_cost_m_per_rad` | 0.02 | The cost of joint travel when the arm chooses a posture. A 300° turn costs as much as a miss of 10 cm. A higher value turns less often. |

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

The points are only on the meshes of the arm model: its links, its gripper and its fingertips. A wrist camera and its
bracket are not in the model, so nothing keeps them clear of the obstacles. Where a wrist camera leads the gripper
toward the table or a wall, it can touch first.

The obstacles apply to each command to the chain: Cartesian and joint targets, policies and teleop, the park, the
start move and blocking moves. A streamed target inside an obstacle stops the arm at the obstacle. A blocking move
takes only a target clear of the obstacles: a joint target in an obstacle, or a Cartesian target whose every IK answer
is in an obstacle, is refused at once with a `ValueError`. Under the acceleration cap, the step that an obstacle holds
back keeps the cap, unless only a sharper stop keeps the arm clear.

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
