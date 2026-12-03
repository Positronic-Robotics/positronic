# YAM: the stream and the obstacles

`StreamTuning` (`stream.py`) sets how a streamed target moves a YAM arm, and the fixed obstacles that the arm keeps
clear of. The configs are in `positronic/cfg/hardware/roboarm/__init__.py`:

- `yam_stream` has the defaults and no obstacles. Each YAM embodiment except the yambox station uses it.
- `yambox_stream` is the stream of `yam_bimanual_yambox`. It sets the acceleration cap and the obstacles of the
  station.

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| `max_joint_accel_rad_s2` | None (12 on yambox) | Caps the joint acceleration of a followed Cartesian target and of a posture turn. A joint target keeps the speed cap of π rad/s alone. |
| `turn_speed_rad_s` | 1.5 | The joint speed of a turn to another posture. |
| `turn_after_s` | 0.3 | How long a followed target must miss before the arm checks for another posture. |
| `travel_cost_m_per_rad` | 0.02 | The cost of joint travel when the arm chooses a posture. A 300° turn costs as much as a miss of 10 cm. A higher value turns less often. |
| `obstacles` | none | Boxes in the world frame of the embodiment. |
| `fingertip_clearance_m` | 0.0 | The least gap between a fingertip and an obstacle. A negative value lets the fingertips press into the table. |
| `link_clearance_m` | 0.01 | The least gap between any other part of the arm and an obstacle. |
| `approach_rate_per_s` | 2.0 | A point of the arm moves toward an obstacle no faster than this times its gap, to first order in the step: 0.2 m/s at 10 cm. It stops at the gap of zero, checked at the joints each step reaches. Along the obstacle it moves freely. |

A posture that an obstacle blocks counts as a miss, so the arm turns to another posture that is clear of the
obstacles where one reaches the target. A turn that an obstacle stops on its straight joint path goes back to the
joints where it started, folds the arm, turns joint 1 and unfolds. The way back takes the arm off the obstacle before it
folds. A turn that stops again ends, and the arm reaches toward the target from where it is.

The arm keeps clear by points on the vertices of its meshes. That is exact against a flat face of an obstacle, such as
the table top or a wall. An edge of an obstacle, or a thin obstacle such as the camera stand, can enter a large face of
a link between its vertices: up to 34 mm on a link and 14 mm on a fingertip. Keep a larger `link_clearance_m` where the
arm works near the camera stand or an edge of a wall.

The obstacles apply to each command to the chain: Cartesian and joint targets, policies and teleop, the park, the
start move and blocking moves. A joint target, or a streamed Cartesian target, inside an obstacle stops at the obstacle.
A blocking Cartesian move takes only an IK answer clear of the obstacles, and raises `ValueError` where there is none.

## Add or change a wall

An obstacle is a `box` config: its lower and its upper corner in meters, in the world frame of the embodiment. The
world frame of `yam_bimanual_yambox` has the feet of the arms at x 0.30, y ±0.305, z 0.3125. The left arm is at +y.
The arms face +x.

1. Measure the wall from the feet of an arm, and add the position of the feet.
2. Add a box config beside `yambox_wall_right`, `yambox_wall_left` and `yambox_wall_front`:

   ```python
   yambox_wall_back = box.override(lower=[-0.65, -0.955, 0.0], upper=[-0.5, 0.985, 2.5])
   ```

3. Add it to the `obstacles` list of `yambox_stream`.

To change a setting or a wall for one run, override it under the path of the embodiment on the command line. For
the yambox eval, where the embodiment is `--eval.embodiment=@positronic.cfg.embodiment.yam_bimanual_yambox`:

- `--eval.embodiment.stream.link_clearance_m=0.02` sets a setting.
- `--eval.embodiment.stream.obstacles.2.upper=[1.62,-0.805,1.0]` moves the top of the right wall, the third obstacle.
