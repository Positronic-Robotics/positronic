"""Replay one recorded yambox episode in the bottles-in-bin twin, and print the bottles in the tote.

Runs in MolmoSpaces' isolated interpreter with the launcher's subprocess environment. The one argument is the JSON of
the run (``positronic.simulator.molmo_spaces.yambox.replay`` writes it). The replay copies the RoboLab replay of the
yamgrasp sessions in lab-in-sim (``robolab/sessions/yambox1/upload/serve_replay_yb1.py``):

1. Both arms start at the home joints, the fingers at the first recorded grips.
2. Both arms ramp in joint space to the first recorded joints over ``ramp_s`` seconds.
3. The recording plays at 15 actions a second, each held for one action. The source is the joint commands or the
   measured joints; the grips are the grip targets.

Prints one JSON object: the bottles in the tote at each second and at the end, the success term, the track of each
bottle centre at each action, and the grips at each recorded action. A grips row is the time, then per arm the grip
target, the rig grip reading and the sim grip (0 open, 1 closed).
"""

import json
import math
import sys
from pathlib import Path
from typing import Any

# env.py installs the CGL stub before loading MolmoSpaces; import it before any other molmo_spaces import.
import env  # noqa: F401
import numpy as np
import pyarrow.parquet as pq
import yam_rig
import yambox_twin

FPS = 15.0
JOINTS = {'command': 'robot_command.{side}.joints.parquet', 'state': 'robot_state.{side}.q.parquet'}


def _signal(path: Path) -> tuple[np.ndarray, np.ndarray]:
    table = pq.read_table(path, columns=['ts.emitted.world', 'value'])
    ts = np.asarray(table['ts.emitted.world'].to_numpy(), np.int64)
    return ts, np.asarray(table['value'].to_pylist(), np.float64)


def _at(signal: tuple[np.ndarray, np.ndarray], t: int) -> np.ndarray:
    ts, values = signal
    return values[max(0, int(np.searchsorted(ts, t, 'right')) - 1)]


def _jitter(layout: dict[str, Any], seed: int, move_m: float, yaw_deg: tuple[float, float]) -> dict[str, Any]:
    """``layout`` with each object moved by ``move_m`` in plan and turned about z by ``yaw_deg``, in a random way."""
    rng = np.random.default_rng(seed)
    out = json.loads(json.dumps(layout))
    for obj in out['objects']:
        angle = rng.uniform(0.0, 2 * math.pi)
        obj['pos'][0] += move_m * math.cos(angle)
        obj['pos'][1] += move_m * math.sin(angle)
        yaw = math.radians(rng.uniform(*yaw_deg)) * rng.choice((-1.0, 1.0))
        turn = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        w0, x0, y0, z0 = turn
        w1, x1, y1, z1 = obj['quat']
        obj['quat'] = [
            w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
            w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
            w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
            w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
        ]
    return out


def main() -> None:
    run = json.loads(sys.argv[1])
    layout = json.loads(Path(run['layout']).read_text())
    if run['seed'] is not None:
        layout = _jitter(layout, run['seed'], run['jitter_move_m'], tuple(run['jitter_yaw_deg']))
    drives = yambox_twin.Drives(**run['drives']) if run['drives'] is not None else None
    twin = yambox_twin.YamboxTwin(layout, yam_rig.RigYamRobotConfig(**run['rig']), drives)
    episode = Path(run['episode'])
    sides = yambox_twin.SIDES
    commands = {s: _signal(episode / JOINTS['command'].format(side=s)) for s in sides}
    joints = {s: _signal(episode / JOINTS[run['source']].format(side=s)) for s in sides}
    grips = {s: _signal(episode / f'target_grip.{s}.parquet') for s in sides}
    real_grips = {s: _signal(episode / f'grip.{s}.parquet') for s in sides}
    start = max(int(commands[s][0][0]) for s in sides)
    end = min(int(commands[s][0][-1]) for s in sides)

    def travel(grip: Any) -> float:
        return (1.0 - float(grip)) * run['finger_open']

    home = np.asarray(run['home_joints'], np.float64)
    first_q = {s: _at(joints[s], start) for s in sides}
    first_travel = {s: travel(_at(grips[s], start)) for s in sides}
    twin.reset(home, first_travel)
    steps_per_action = round(1 / (FPS * yambox_twin.TIMESTEP))
    n_ramp = round(run['ramp_s'] * FPS)
    actions = [({s: home + (first_q[s] - home) * (i + 1) / n_ramp for s in sides}, first_travel) for i in range(n_ramp)]
    times = [None] * n_ramp + list(np.arange(start, end, 1e9 / FPS).astype(np.int64))
    for t in times[n_ramp:]:
        actions.append(({s: _at(joints[s], int(t)) for s in sides}, {s: travel(_at(grips[s], int(t))) for s in sides}))

    timeline, tracks, grip_log = [], {bottle: [] for bottle in twin.bottles}, []
    for i, ((arm_targets, finger_travel), t_rig) in enumerate(zip(actions, times, strict=True)):
        twin.act(arm_targets, finger_travel)
        twin.step(steps_per_action)
        t = round((i + 1) / FPS - run['ramp_s'], 3)
        for bottle in twin.bottles:
            tracks[bottle].append([t, *np.round(twin.bottle_center(bottle), 4).tolist()])
        if t_rig is not None:
            row = [t]
            for s in sides:
                target = 1.0 - finger_travel[s] / run['finger_open']
                sim = 1.0 - twin.finger_travel(s) / run['finger_open']
                row += [round(target, 3), round(float(_at(real_grips[s], int(t_rig))), 3), round(sim, 3)]
            grip_log.append(row)
        if (i + 1) % round(FPS) == 0:
            timeline.append({'t': t, 'in_tote': twin.items_in_tote()})
    print(
        json.dumps({
            'layout': layout['episode'],
            'source': run['source'],
            'seed': run['seed'],
            'played_s': round((end - start) / 1e9, 2),
            'in_tote': twin.items_in_tote(),
            'items': len(twin.items_in_tote()),
            'success': twin.success(),
            'timeline': timeline,
            'tracks': tracks,
            'grips': grip_log,
        })
    )


if __name__ == '__main__':
    main()
