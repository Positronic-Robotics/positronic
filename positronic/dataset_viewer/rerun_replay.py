"""The Rerun replay of one episode: its recording stream and its layout."""

import functools
import io
import json
import logging
import tempfile
import threading
import traceback
import warnings
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Callable, Generator, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
from math import inf
from pathlib import Path
from typing import Any, cast

import av
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import rerun_bindings
from av.video.stream import VideoStream
from eval_vocabulary.progress import LADDER, STATE_SIGNAL
from eval_vocabulary.timeline import RECORDING_TIMELINE_ORDER
from positronic_model_server.serialization import deserialise
from rerun.blueprint.datatypes import TextLogColumn, TextLogColumnKind
from rerun.urdf import UrdfTree

from pimm.time import EMITTED_WALL, EMITTED_WORLD, RECEIVED_WALL, RECEIVED_WORLD
from positronic import keys
from positronic.dataset.dataset import Dataset
from positronic.dataset.episode import Episode
from positronic.dataset.local_dataset import LocalDataset
from positronic.dataset.signal import Kind, Signal
from positronic.dataset.transforms import TransformedDataset
from positronic.dataset.vector import RECORDED_TIME
from positronic.dataset.video import VideoSignal
from positronic.drivers.camera import CAPTURE_TIME
from positronic.drivers.recording import HARNESS_WALL, HARNESS_WORLD
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.eval import keys as eval_keys
from positronic.policy import keys as policy_keys
from positronic.utils.rerun_compat import flatten_numeric, log_series_styles

# TODO: 3D visualization roles (pose_signals, joint_signals) are currently read from episode
# static data as flat keys. A cleaner long-term solution is signal-level metadata: each Signal
# would carry a `role` (e.g. 'transform3d', 'joint_position') and optionally a `robot` reference
# linking it to a robot model in static. This would:
# - Eliminate the need for pose_signals/joint_signals keys in static
# - Support multiple robots naturally (each signal references its own model)
# - Keep semantics with the signal that produces them, not in a parallel list
# - Require extending SignalMeta (currently dtype/shape/kind) with user-settable fields
#   and persisting them (parquet metadata or sidecar file)
# See: positronic/dataset/signal.py — SignalMeta, Kind

_POSE_COLORS = {
    'command': [255, 100, 50],  # orange — commanded trajectory
    'state': [50, 200, 255],  # cyan — actual/state trajectory
    'default': [180, 180, 180],  # gray fallback
}


def _pose_color(name: str) -> list[int]:
    prefix = name.split('.')[0] if '.' in name else name
    for suffix, color in _POSE_COLORS.items():
        if prefix.endswith(suffix):
            return color
    return _POSE_COLORS['default']


# A plot of more elements, or more distinct text values, than this is unreadable, and crowds the video
# panels out of the recording until they never decode.
# TODO: a view that plots a chosen few elements of a wide signal, so it stops being all-or-nothing.
_MAX_PLOTTED_WIDTH = 32


@dataclass(frozen=True)
class PlayedSteps:
    """The steps of the played chunks of one command, in the order of their due times: the due time of each step on
    each of ``clocks``, and the values of each step as a row of ``values``."""

    clocks: tuple[str, ...]
    due_ns: np.ndarray
    values: np.ndarray


@dataclass
class EpisodeSignals:
    videos: list[str]
    numerics: list[str]
    dims: dict[str, int]
    poses: list[str]
    joints: list[str]
    # Each text signal's values by plot index: the ladder for a stage mark of stages, so that the marks of every
    # channel line up, and otherwise the distinct values in the order they first appear.
    texts: dict[str, list[str]] = field(default_factory=dict)
    neither_numeric_nor_text: list[str] = field(default_factory=list)
    # The steps of the played chunks of the policy log that are drawn over the plot of each command.
    chunks: dict[str, PlayedSteps] = field(default_factory=dict)

    @property
    def plotted(self) -> dict[str, int]:
        return {name: self.dims[name] for name in self.numerics if self.dims[name] <= _MAX_PLOTTED_WIDTH}

    @property
    def plotted_texts(self) -> dict[str, list[str]]:
        return {name: values for name, values in self.texts.items() if len(values) <= _MAX_PLOTTED_WIDTH}

    @property
    def plotted_lines(self) -> dict[str, int]:
        """The line count of each plotted signal. A text signal plots one line, the index of its value."""
        return self.plotted | dict.fromkeys(self.plotted_texts, 1)

    @property
    def unplotted(self) -> dict[str, str]:
        """Each signal left out of the plots, and what it holds that a plot cannot show."""
        wide = {name: f'{dim} values' for name, dim in self.dims.items() if dim > _MAX_PLOTTED_WIDTH}
        texts = {
            name: f'{len(values)} distinct text values'
            for name, values in self.texts.items()
            if name not in self.plotted_texts
        }
        other = dict.fromkeys(self.neither_numeric_nor_text, 'values that are not numbers or text')
        return wide | texts | other


def _infer_dims(sig) -> int:
    if len(sig) == 0:
        return 1
    val, _ = sig[0]
    arr = flatten_numeric(val)
    return int(arr.size) if arr is not None else 1


def _log_static_trail(rec: rr.RecordingStream, entity_path: str, positions: np.ndarray, base_rgb: list[int]) -> None:
    """Log the full trajectory as a thin, muted static background."""
    if len(positions) < 2:
        return
    segments = np.stack([positions[:-1], positions[1:]], axis=1)
    muted = [c // 3 + 40 for c in base_rgb]  # blend toward gray; rerun 3D doesn't do alpha
    colors = np.tile([*muted, 255], (len(segments), 1)).astype(np.uint8)
    rr.log(entity_path, rr.LineStrips3D(segments, colors=colors, radii=0.0005), static=True, recording=rec)


# The episode-table column that shows an episode's index in the dataset.
INDEX_COLUMN = '__index__'
# The episode-table column that shows an episode's duration in seconds.
DURATION_COLUMN = '__duration__'
# The field of a table row that holds the index of its episode in the dataset.
EPISODE_INDEX_FIELD = '__episode_index__'
# The field of a table row that holds its episode's meta. A group row holds its group under `GROUP_META_KEY` there.
META_FIELD = '__meta__'
GROUP_META_KEY = 'group'


def _format_value(value: Any, formatter: str | None, default: Any) -> Any:
    """Formats a single value based on its type and provided formatters/defaults."""
    if isinstance(value, datetime):
        formatted_date = value.strftime(formatter) if formatter else value.isoformat()
        return [value.timestamp(), formatted_date]
    elif value is not None and formatter:
        return [value, formatter % value]
    elif value is not None:
        return value
    else:
        return default


def get_episodes_list(
    ds: Iterator[dict[str, Any]], keys: list[str], formatters: dict[str, str | None], defaults: dict[str, Any]
) -> list[list[Any]]:
    result = []
    for idx, ep in enumerate(ds):
        try:
            episode_index = ep.pop(EPISODE_INDEX_FIELD, idx)
            mapping = {INDEX_COLUMN: episode_index, **ep}
            episode_data = [_format_value(mapping.get(key), formatters.get(key), defaults.get(key)) for key in keys]
            row = [episode_index, episode_data]

            # Include group metadata if available for using it in URL
            if ep.get(META_FIELD) and GROUP_META_KEY in ep[META_FIELD]:
                row.append(ep[META_FIELD][GROUP_META_KEY])

            result.append(row)
        except Exception as e:
            raise Exception(f'Error getting episode {idx}: {ep.get(META_FIELD, {})}') from e
    return result


# The 3D view looks across the arm's reach from a raised side: degrees from the robot's right toward its front,
# degrees above the floor, and distance in half-diagonals of the box around the poses and the base.
_EYE_AZIMUTH_DEG = 45.0
_EYE_ELEVATION_DEG = 30.0
_EYE_DISTANCE = 3.0


def _compute_eye_controls(signals: EpisodeSignals, ep: Episode) -> rrb.EyeControls3D | None:
    """A raised side view of the pose trajectories and the robot base at the origin, across the arm's reach."""
    all_positions = [
        np.asarray(ep.signals[name].values(), dtype=np.float64)[:, :3] for name in signals.poses if ep.signals[name]
    ]
    if not all_positions:
        return None
    positions = np.concatenate(all_positions)
    if len(positions) < 3:
        return None

    with_base = np.vstack([positions, np.zeros(3)])
    low, high = with_base.min(axis=0), with_base.max(axis=0)
    target = (low + high) / 2
    radius = np.linalg.norm(high - low) / 2
    up = np.array([0.0, 0.0, 1.0])
    reach = positions.mean(axis=0) * [1.0, 1.0, 0.0]
    reach = reach / np.linalg.norm(reach) if np.linalg.norm(reach) > 0 else np.array([1.0, 0.0, 0.0])
    right = np.cross(reach, up)
    azimuth, elevation = np.radians(_EYE_AZIMUTH_DEG), np.radians(_EYE_ELEVATION_DEG)
    direction = np.cos(elevation) * (np.cos(azimuth) * right + np.sin(azimuth) * reach) + np.sin(elevation) * up
    return rrb.EyeControls3D(
        position=(target + direction * radius * _EYE_DISTANCE).tolist(), look_target=target.tolist()
    )


_UNPLOTTED_ENTITY = '/unplotted'


def _unplotted_notice(unplotted: dict[str, str]) -> str:
    lines = '\n'.join(f'- `{name}` — {holds}' for name, holds in sorted(unplotted.items()))
    return (
        f'### Not plotted\n\n{lines}\n\n'
        f'A plot of more than {_MAX_PLOTTED_WIDTH} values or distinct text values is unreadable and crowds out '
        'the rest of the recording. A text signal is in the text log. The signals are in the episode and '
        'readable through the dataset API.'
    )


# The retired singular spelling of `JOINT_SIGNALS`. It lives here rather than in `keys` because nothing
# writes it any more — only released data carries it, and only until #587 converts that data.
_SINGULAR_JOINT_SIGNAL = 'joint_signal'


_STAGE_CODES = [stage.value for stage in LADDER]
# The marks the Progress chart plots under any channel: the stage reached, and the count of objects delivered.
_STATE_MARK = STATE_SIGNAL.rpartition('.')[2]
_PROGRESS_MARKS = (_STATE_MARK, 'delivered')


def _last_part(name: str) -> str | None:
    """The part of a dotted signal name after its last dot, or None for a name with no dot."""
    channel, _, mark = name.rpartition('.')
    return mark if channel else None


# A bytes value shows each array of at most this many values in full, and a larger one as its type and shape.
_MAX_SHOWN_ARRAY_SIZE = 16


def _readable(value: Any) -> Any:
    """``value`` as JSON data, with each large array as its type and shape and each bytes value as its size."""
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= _MAX_SHOWN_ARRAY_SIZE else f'{value.dtype}{list(value.shape)}'
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return f'{len(value)} bytes'
    if isinstance(value, dict):
        return {(key if isinstance(key, str) else repr(key)): _readable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_readable(item) for item in value]
    return value


def _as_text(value: str | bytes) -> str:
    """One value of a text signal as text. Bytes show the value of their msgpack, the encoding of each wire."""
    if not isinstance(value, bytes):
        return str(value)
    try:
        decoded = deserialise(value)
    except ValueError:  # bytes of another encoding: their size is all the viewer can show
        return f'{len(value)} bytes'
    return json.dumps(_readable(decoded), default=repr)


_PLAN = f'{policy_keys.LOG_PREFIX}{policy_keys.PlanLog.NAME}'
_PLAN_START = f'{_PLAN}.{policy_keys.PlanLog.START_NS}'
_CHUNK_PREFIX = f'{_PLAN}.{policy_keys.PlanLog.CHUNK}.'
_ACTION_FPS = f'{policy_keys.POLICY_META}.{policy_keys.ACTION_FPS}'
_ACTION_HORIZON = f'{policy_keys.POLICY_META}.{policy_keys.ACTION_HORIZON_SEC}'


def _coordinates(sig: Signal, timelines: Iterable[str]) -> list[tuple[int, ...]]:
    """The coordinates of each sample of ``sig`` on ``timelines``."""
    return list(zip(*(np.asarray(sig.timestamps(name)).tolist() for name in timelines), strict=True))


@dataclass(frozen=True)
class _PlanTiming:
    """When each step of a played chunk of the policy log is due.

    ``start_at`` holds the start of each chunk, by the coordinates on ``timelines`` that the start and the chunk of one
    answer share. A chunk that a replan made old has no start. ``period_ns`` is ``1 / action_fps`` of the policy.
    ``horizon_ns`` is its ``action_horizon_sec``: a step due at or after it does not play.
    """

    timelines: tuple[str, ...]
    start_at: dict[tuple[int, ...], int]
    period_ns: float
    horizon_ns: float

    @classmethod
    def of(cls, ep: Episode, ep_signals: dict[str, Signal]) -> '_PlanTiming | None':
        """The timing of the plan of ``ep``, or None for an episode that states no rate of its policy or has no start
        of a chunk."""
        starts = ep_signals.get(_PLAN_START)
        if _ACTION_FPS not in ep.static or starts is None or not len(starts):
            return None
        timelines = tuple(starts.timelines)
        start_at = dict(zip(_coordinates(starts, timelines), starts.values(), strict=True))
        horizon_ns = round(ep.static[_ACTION_HORIZON] * 1e9) if _ACTION_HORIZON in ep.static else inf
        return cls(timelines, start_at, 1e9 / ep.static[_ACTION_FPS], horizon_ns)

    def played_steps(self, chunks: Signal, width: int) -> PlayedSteps:
        """Each step of each chunk in ``chunks`` that has a start, as ``width`` values. A step of NaN values and a step
        due at or after the horizon are left out."""
        tables = np.asarray(chunks.values(), dtype=np.float64).reshape(len(chunks), -1, width)
        due, rows = [np.empty(0, dtype=np.int64)], [np.empty((0, width))]
        for coordinates, table in zip(_coordinates(chunks, self.timelines), tables, strict=True):
            if (start_ns := self.start_at.get(coordinates)) is None:
                continue
            offsets_ns = np.round(np.arange(len(table)) * self.period_ns)
            steps = np.flatnonzero(~np.isnan(table).all(axis=1) & (offsets_ns < self.horizon_ns))
            due.append(start_ns + offsets_ns[steps].astype(np.int64))
            rows.append(table[steps])
        due_ns = np.concatenate(due)
        order = np.argsort(due_ns, kind='stable')
        # A due time is on the world clock, so it holds on each world timeline that the chunk has.
        clocks = tuple(clock for clock in self.timelines if clock in (HARNESS_WORLD, EMITTED_WORLD, RECEIVED_WORLD))
        return PlayedSteps(clocks, due_ns[order], np.concatenate(rows)[order])


def _step_width(name: str, dim: int, signals: EpisodeSignals) -> int | None:
    """The width of one step of ``name``, a chunk of the policy log of ``dim`` values: the width of the plotted command
    of its name, where that width divides ``dim``. None for a signal that is not such a chunk."""
    command = name.removeprefix(_CHUNK_PREFIX)
    width = signals.plotted.get(command) if command != name else None
    return width if width is not None and dim % width == 0 else None


def _collect_signal_groups(ep: Episode) -> EpisodeSignals:
    pose_set = set(ep.static.get(eval_keys.POSE_SIGNALS, []))
    joint_set = set(ep.static.get(eval_keys.JOINT_SIGNALS, []))
    # TODO(#587): drop once the published PhAIL dataset carries the plural key. Its `static.json` has the
    # singular one baked in, so without this a released episode loses its arm model and joint names.
    if _SINGULAR_JOINT_SIGNAL in ep.static:
        joint_set.add(ep.static[_SINGULAR_JOINT_SIGNAL])
    ep_signals = ep.signals  # `Episode.signals` builds a new dict on every read
    plan = _PlanTiming.of(ep, ep_signals)
    signals = EpisodeSignals(videos=[], numerics=[], dims={}, poses=[], joints=[])
    # Each chunk of the policy log comes after every other signal, so that the plot of its command is known.
    for name, sig in sorted(ep_signals.items(), key=lambda item: item[0].startswith(_CHUNK_PREFIX)):
        if not len(sig):
            continue  # No sample to show, and no kind: the kind is read from the first sample.
        if sig.kind == Kind.IMAGE:
            try:
                sig[0][0]
            except Exception:
                logging.exception(f'Image signal {name!r} has no readable first frame: it is absent from the recording')
                continue
            signals.videos.append(name)
            continue

        first = sig[0][0]
        if isinstance(first, str | bytes):
            values = list(dict.fromkeys(_as_text(value) for value in sig.values()))
            on_ladder = _last_part(name) == _STATE_MARK and set(values) <= set(_STAGE_CODES)
            signals.texts[name] = list(_STAGE_CODES) if on_ladder else values
            continue
        if flatten_numeric(first) is None:
            signals.neither_numeric_nor_text.append(name)
            continue

        try:
            dim = _infer_dims(sig)
        except Exception:
            dim = 1
        if plan is not None and (width := _step_width(name, dim, signals)) is not None:
            signals.chunks[name.removeprefix(_CHUNK_PREFIX)] = plan.played_steps(sig, width)
            continue
        signals.numerics.append(name)
        signals.dims[name] = dim
        if name in pose_set:
            signals.poses.append(name)
        if name in joint_set:
            signals.joints.append(name)
    return signals


def _group_signals_by_prefix(names: Iterable[str]) -> list[tuple[str, list[str]]]:
    """Group signals by prefix before the first '.'. Preserves insertion order."""
    groups: defaultdict[str, list[str]] = defaultdict(list)
    for sig in names:
        groups[sig.split('.')[0] if '.' in sig else sig].append(sig)
    return list(groups.items())


_TEXT_LOG_ENTITY = '/text'


def _text_log_view(sig: str) -> rrb.TextLogView:
    hidden = [TextLogColumn(kind, visible=False) for kind in (TextLogColumnKind.EntityPath, TextLogColumnKind.LogLevel)]
    columns = rrb.TextLogColumns(text_log_columns=[*hidden, TextLogColumn(TextLogColumnKind.Body)])
    return rrb.TextLogView(name=sig, origin=f'{_TEXT_LOG_ENTITY}/{sig}', columns=columns)


Charts = dict[str, list[str] | dict[str, str]]


@dataclass(frozen=True)
class ReplayLayout:
    """The shares of a replay's views and charts, and the signals each chart plots.

    The views are the 3D view and, on its right, the camera grid, at ``view_shares``. With
    ``trajectory_in_camera_grid``, the views are one grid that holds the cameras and then the 3D view, and
    ``view_shares`` is not used. The charts form a row under the views, or with ``charts_beside`` a column on their
    right, and ``split_shares`` divides the height, or the width, between the views and the charts. ``charts`` holds
    the charts in order. A key ``Group/Chart`` puts the chart as a tab in that group, where the group first appears;
    any other key is a chart of its own. A list names each line by its signal, and a dict by its key. A text signal
    plots the index of its value, and its line name also names each value. A chart with no signal in the episode is
    left out. With ``show_unnamed_signals``, the signals that no chart plots and the log of each text signal follow in
    one group, Other. Other leaves out a command's control mode.
    """

    split_shares: tuple[float, float]  # views, charts
    view_shares: tuple[float, float]  # 3D view, camera grid
    charts: Charts
    show_unnamed_signals: bool = True
    trajectory_in_camera_grid: bool = False
    charts_beside: bool = False


_POSE_VALUE_NAMES = ['tx', 'ty', 'tz', 'qw', 'qx', 'qy', 'qz']  # ``Serializers.transform_3d`` is scalar-first
_PER_JOINT_SUFFIXES = (keys.JOINT_VEL_SUFFIX, keys.JOINT_TARGETS_SUFFIX, keys.JOINT_DELTAS_SUFFIX)


def _value_names(key: str, signals: EpisodeSignals, ep: Episode) -> list[str] | None:
    """The names of the values of the numeric signal ``key``, where the episode gives them."""
    joint_names = ep.static.get(roboarm_keys.JOINT_NAMES)
    if joint_names and (
        key in signals.joints or (key.endswith(_PER_JOINT_SUFFIXES) and signals.dims[key] == len(joint_names))
    ):
        return joint_names
    if key in signals.poses and signals.dims[key] == len(_POSE_VALUE_NAMES):
        return _POSE_VALUE_NAMES
    return None


def _signal_views(signals: EpisodeSignals, left_out: set[str]) -> list[rrb.View | rrb.Container]:
    """A view of each signal that is not in ``left_out``, and the text log of each text signal, by name.

    A group of signals that share a prefix shows as tabs.
    """

    def _ts_view(sig: str) -> rrb.TimeSeriesView:
        return rrb.TimeSeriesView(
            name=sig,
            origin=f'/signals/{sig}',
            plot_legend=rrb.PlotLegend(visible=signals.plotted[sig] > 1),
            axis_y=rrb.ScalarAxis(zoom_lock=True),
        )

    def _steps_view(sig: str) -> rrb.TimeSeriesView:
        return rrb.TimeSeriesView(
            name=sig,
            origin=f'/signals/{sig}',
            plot_legend=rrb.PlotLegend(visible=True),
            axis_y=rrb.ScalarAxis(range=(-0.5, len(signals.texts[sig]) - 0.5), zoom_lock=True),
        )

    def _view(sig: str) -> rrb.TimeSeriesView:
        return _steps_view(sig) if sig in signals.plotted_texts else _ts_view(sig)

    # Each group becomes a Tabs container that opens on its first text signal.
    # A text signal's log is a cell of its own beside its group: a share of one grid cell is too narrow to read.
    unplaced = sorted(sig for sig in [*signals.plotted, *signals.plotted_texts] if sig not in left_out)
    views: list[rrb.View | rrb.Container] = []
    for group_name, sigs in _group_signals_by_prefix(unplaced):
        if len(sigs) == 1:
            view = _view(sigs[0])
        else:
            texts = [index for index, sig in enumerate(sigs) if sig in signals.plotted_texts]
            view = rrb.Tabs(*[_view(sig) for sig in sigs], name=group_name, active_tab=texts[0] if texts else None)
        views.append(view)
        views.extend(_text_log_view(sig) for sig in sigs if sig in signals.plotted_texts)
    views.extend(_text_log_view(sig) for sig in sorted(signals.texts) if sig not in unplaced)
    if signals.unplotted:
        views.append(rrb.TextDocumentView(name='Not plotted', origin=_UNPLOTTED_ENTITY))
    return views


def _image_views(signals: EpisodeSignals) -> list[rrb.Spatial2DView]:
    return [rrb.Spatial2DView(name=k, origin=f'/{k}') for k in signals.videos]


def _trajectory_view(signals: EpisodeSignals, ep: Episode) -> rrb.Spatial3DView:
    eye = _compute_eye_controls(signals, ep)
    return rrb.Spatial3DView(
        name='3D Trajectory',
        origin='/3d',
        background=[30, 30, 30],
        line_grid=rrb.LineGrid3D(visible=True),
        eye_controls=eye or rrb.EyeControls3D(),
    )


def _lines(signals: list[str] | dict[str, str]) -> list[tuple[str | None, str]]:
    """Each line of a chart: its label, None where a list names it by its signal, and its signal."""
    return list(signals.items()) if isinstance(signals, dict) else [(None, signal) for signal in signals]


def _value_legend(values: list[str]) -> str:
    """The name of each value of a text signal, by the index it plots at."""
    return ', '.join(f'{index} {value}' for index, value in enumerate(values))


def _chart_view(
    name: str, lines: list[tuple[str | None, str]], signals: EpisodeSignals, ep: Episode
) -> rrb.TimeSeriesView | None:
    widths = signals.plotted_lines
    shown = [(label, signal) for label, signal in lines if signal in widths]
    if not shown:
        return None
    plots_text = any(signal in signals.plotted_texts for _, signal in shown)
    line_names: dict[str, str] = {}
    for label, signal in shown:
        path = f'/signals/{signal}'
        line = signal if label is None else label
        if signal in signals.plotted_texts:
            line_names[path] = f'{line}: {_value_legend(signals.plotted_texts[signal])}'
        elif widths[signal] == 1:
            line_names[path] = line
        elif label is not None:
            names = _value_names(signal, signals, ep)
            line_names.update({f'{path}/{i}': f'{label} {names[i] if names else i}' for i in range(widths[signal])})
    return rrb.TimeSeriesView(
        name=name,
        origin='/signals',
        contents=[f'/signals/{signal}/**' for _, signal in shown],
        overrides={path: rr.SeriesLines(names=[line]) for path, line in line_names.items()},
        plot_legend=rrb.PlotLegend(visible=plots_text or sum(widths[signal] for _, signal in shown) > 1),
        axis_y=rrb.ScalarAxis(zoom_lock=True),
    )


def _charted(charts: Charts, signals: EpisodeSignals) -> set[str]:
    """The signals that ``charts`` plot."""
    return {signal for lines in charts.values() for _, signal in _lines(lines) if signal in signals.plotted_lines}


def _titled_tabs(name: str, views: list[rrb.View | rrb.Container]) -> rrb.Tabs:
    # The viewer titles a tab by its child's name and draws no container's own name, so the outer tab carries it.
    return rrb.Tabs(rrb.Tabs(*views, name=name))


def _chart_cells(charts: Charts, signals: EpisodeSignals, ep: Episode) -> list[rrb.View | rrb.Container]:
    """The chart cells: each group of charts, and each chart in no group."""
    cells: dict[tuple[str, bool], list[rrb.View | rrb.Container]] = {}
    for key, chart_signals in charts.items():
        group, slash, chart = key.partition('/')
        view = _chart_view(chart if slash else key, _lines(chart_signals), signals, ep)
        if view is not None:
            cells.setdefault((group if slash else key, bool(slash)), []).append(view)
    return [_titled_tabs(name, views) if grouped else views[0] for (name, grouped), views in cells.items()]


def _other_cell(signals: EpisodeSignals, placed: set[str]) -> rrb.Tabs | None:
    """One group, Other, of the signals not in ``placed``, every text log, and the signals left unplotted.

    A command's control mode stays out of Other: it shows only where a chart names it.
    """
    control_modes = {signal for signal in signals.plotted if keys.is_control_mode(signal)}
    views = _signal_views(signals, placed | control_modes)
    return _titled_tabs('Other', views) if views else None


def _camera_grid(signals: EpisodeSignals, ep: Episode) -> rrb.Grid | None:
    """The cameras and then the 3D view, in one grid."""
    cells: list[rrb.View] = [*_image_views(signals)]
    if signals.poses:
        cells.append(_trajectory_view(signals, ep))
    return rrb.Grid(*cells) if cells else None


def _layout_views(signals: EpisodeSignals, ep: Episode, layout: ReplayLayout) -> rrb.View | rrb.Container | None:
    if layout.trajectory_in_camera_grid:
        return _camera_grid(signals, ep)
    trajectory = _trajectory_view(signals, ep) if signals.poses else None
    cameras = rrb.Grid(*_image_views(signals)) if signals.videos else None
    top = [
        (view, share) for view, share in zip((trajectory, cameras), layout.view_shares, strict=True) if view is not None
    ]
    if not top:
        return None
    views = [view for view, _ in top]
    return views[0] if len(views) == 1 else rrb.Horizontal(*views, column_shares=[s for _, s in top])


def _with_a_view(
    parts: list[tuple[rrb.View | rrb.Container | None, float]],
) -> tuple[list[rrb.View | rrb.Container], list[float]]:
    """The parts that hold a view, and their shares."""
    shown = [(view, share) for view, share in parts if view is not None]
    return [view for view, _ in shown], [share for _, share in shown]


def _layout_root(signals: EpisodeSignals, ep: Episode, layout: ReplayLayout) -> rrb.Vertical | rrb.Horizontal:
    views = _layout_views(signals, ep, layout)
    charts = _chart_cells(layout.charts, signals, ep)
    other = _other_cell(signals, _charted(layout.charts, signals)) if layout.show_unnamed_signals else None
    if other is not None:
        charts.append(other)

    views_share, charts_share = layout.split_shares
    if layout.charts_beside:
        parts, shares = _with_a_view([(views, views_share), (rrb.Vertical(*charts) if charts else None, charts_share)])
        return rrb.Horizontal(*parts, column_shares=shares)
    parts, shares = _with_a_view([(views, views_share), (rrb.Horizontal(*charts) if charts else None, charts_share)])
    return rrb.Vertical(*parts, row_shares=shares)


# The charts of one arm, by the signal names of a one-arm robot.
ARM_CHARTS: Charts = {
    'Robot State/Joints': [keys.JOINTS],
    'Robot State/End Effector': [keys.EE_POSE],
    'Robot State/Joints Vel': [keys.JOINT_VEL],
    'Grip': {'Target': keys.TARGET_GRIP, 'Current': keys.GRIP},
    'Robot Commands – Joints': [keys.TARGET_JOINTS],
    'Robot Commands – Joint Deltas': [keys.TARGET_JOINT_DELTAS],
    'Robot Commands – End Effector': [keys.TARGET_EE_POSE],
    'Robot Commands – End Effector Delta': {
        'Delta': keys.TARGET_EE_POSE_DELTA,
        'Frame': keys.TARGET_EE_POSE_DELTA_FRAME,
    },
}


def _arm_signal(name: str, arm: str | None) -> str:
    """``name``, a signal of a one-arm robot, as the signal of ``arm``: the arm follows the channel."""
    channel, dot, rest = name.partition('.')
    return f'{keys.arm_channel(channel, arm)}{dot}{rest}'


# TODO(#839): read the arms, and which signals are each arm's, from signal meta.
def _recorded_arms(names: Iterable[str]) -> list[str | None]:
    """The arms whose state ``names`` record. None is the unnamed arm of a one-arm robot, and comes first."""
    arms: set[str | None] = set()
    for name in names:
        # ``robot_state.left.q`` puts the arm between the channel and the last part.
        arm = name.partition('.')[2].rpartition('.')[0] or None
        if name in {_arm_signal(state, arm) for state in (keys.JOINTS, keys.EE_POSE, keys.JOINT_VEL)}:
            arms.add(arm)
    return sorted(arms, key=lambda arm: (arm is not None, arm or ''))


def _arm_charts(arm: str | None) -> Charts:
    """``ARM_CHARTS`` by the signal names of ``arm``."""
    return {
        chart: {label: _arm_signal(signal, arm) for label, signal in lines.items()}
        if isinstance(lines, dict)
        else [_arm_signal(signal, arm) for signal in lines]
        for chart, lines in ARM_CHARTS.items()
    }


def _arm_cells(
    charts_by_arm: dict[str | None, Charts], signals: EpisodeSignals, ep: Episode
) -> list[tuple[rrb.View | rrb.Container, int]]:
    """The arms' chart cells and their row shares. With more than one arm, each arm's charts are a tab."""
    columns = {arm: cells for arm, charts in charts_by_arm.items() if (cells := _chart_cells(charts, signals, ep))}
    if len(columns) == 1:
        return [(cell, 1) for cell in next(iter(columns.values()))]
    tabs = [rrb.Vertical(*cells, name=(arm or 'arm').title()) for arm, cells in columns.items()]
    return [(rrb.Tabs(*tabs), max(len(cells) for cells in columns.values()))] if tabs else []


# The default replay's width: the views, then the charts.
_DEFAULT_SPLIT_SHARES = (3, 1)


def _default_root(signals: EpisodeSignals, ep: Episode) -> rrb.Horizontal:
    charts_by_arm = {arm: _arm_charts(arm) for arm in _recorded_arms(signals.numerics)}
    names = sorted([*signals.numerics, *signals.texts])
    progress: Charts = {'Progress': [name for name in names if _last_part(name) in _PROGRESS_MARKS]}
    column = [*_arm_cells(charts_by_arm, signals, ep), *((cell, 1) for cell in _chart_cells(progress, signals, ep))]
    placed = {signal for charts in [*charts_by_arm.values(), progress] for signal in _charted(charts, signals)}
    other = _other_cell(signals, placed)
    if other is not None:
        column.append((other, 1))

    chart_column = (
        rrb.Vertical(*[cell for cell, _ in column], row_shares=[share for _, share in column]) if column else None
    )
    views_share, charts_share = _DEFAULT_SPLIT_SHARES
    parts, shares = _with_a_view([(_camera_grid(signals, ep), views_share), (chart_column, charts_share)])
    return rrb.Horizontal(*parts, column_shares=shares)


# In preference order for playback and rate limiting. Unrecognized timelines retain integer units.
_DURATION_TIMELINES = (
    *RECORDING_TIMELINE_ORDER,
    EMITTED_WORLD,
    HARNESS_WALL,
    RECEIVED_WALL,
    EMITTED_WALL,
    CAPTURE_TIME,
)


def duration_timeline(timelines: Iterable[str]) -> str | None:
    """The preferred nanosecond clock, if the viewer recognizes one."""
    names = set(timelines)
    return next((name for name in _DURATION_TIMELINES if name in names), None)


def sampled_duration_timeline(ep: Episode) -> str | None:
    """The preferred nanosecond clock that a signal with samples carries, if the viewer recognizes one."""
    clocks = set(ep.timelines)
    while (timeline := duration_timeline(clocks)) is not None:
        try:
            ep.bounds(timeline)
        except ValueError:  # Only signals with no samples carry this clock.
            clocks.discard(timeline)
        else:
            return timeline
    return None


# The timelines on the world clock that `recorded` names, so a `recorded` coordinate holds on them.
_RECORDED_CLOCK_TIMELINES = frozenset({HARNESS_WORLD, RECEIVED_WORLD})


def _opening_timeline(ep: Episode, timeline: str | None) -> str | None:
    """`timeline` where `ep` carries it, else the preferred clock, else the first name."""
    if timeline is not None and timeline not in ep.timelines:
        raise KeyError(timeline)
    if timeline is None:
        timeline = sampled_duration_timeline(ep) or next(iter(ep.timelines), None)
    return timeline


@dataclass(frozen=True)
class ReplayAxes:
    """Where a replay puts each sample: `recorded` is also put on `recorded_also_on`, and each clock in `starts`
    counts from its start, so the replay opens at +0 s."""

    recorded_also_on: str | None
    starts: dict[str, int]


def replay_axes(ep: Episode, timeline: str | None = None) -> ReplayAxes:
    """The axes of the replay of `ep` that opens on `timeline`. A clock starts at its first sample in `ep`."""
    opening = _opening_timeline(ep, timeline)
    recorded_also_on = opening if opening in _RECORDED_CLOCK_TIMELINES else None
    starts: dict[str, int] = {}
    for sig in ep.signals.values():
        if not len(sig):
            continue
        firsts = {name: sig.bounds(name).start for name in sig.timelines if name in _DURATION_TIMELINES}
        if recorded_also_on is not None and RECORDED_TIME in firsts and recorded_also_on not in firsts:
            firsts[recorded_also_on] = firsts[RECORDED_TIME]
        for name, first in firsts.items():
            starts[name] = min(first, starts.get(name, first))
    return ReplayAxes(recorded_also_on, starts)


def _build_blueprint(
    signals: EpisodeSignals, ep: Episode, layout: ReplayLayout | None, timeline: str | None = None
) -> rrb.Blueprint:
    timeline = _opening_timeline(ep, timeline)
    return rrb.Blueprint(
        rrb.BlueprintPanel(state=rrb.PanelState.Hidden),
        rrb.SelectionPanel(state=rrb.PanelState.Hidden),
        rrb.TopPanel(state=rrb.PanelState.Expanded),
        rrb.TimePanel(state=rrb.PanelState.Collapsed, timeline=timeline),
        _default_root(signals, ep) if layout is None else _layout_root(signals, ep, layout),
    )


def _setup_series_names(rec: rr.RecordingStream, signals: EpisodeSignals, ep: Episode) -> None:
    for key, dim in signals.plotted.items():
        names = _value_names(key, signals, ep)
        if dim == 1:
            if names:
                log_series_styles(f'/signals/{key}', [names[0]], static=True, recording=rec)
        else:
            for i in range(dim):
                label = names[i] if names else str(i)
                log_series_styles(f'/signals/{key}/{i}', [label], static=True, recording=rec)


class _BinaryStreamDrainer:
    def __init__(self, stream: rr.recording_stream.BinaryStream, min_bytes: int):
        self._stream = stream
        self._min_bytes = max(1, min_bytes)
        self._buffer = bytearray()

    def drain(self, force: bool = False) -> Iterator[bytes]:
        # Always flush to get the latest data
        if force:
            self._stream.flush()
        chunk = self._stream.read(flush=force)
        if chunk:
            self._buffer.extend(chunk)
        # Yield in min_bytes-sized chunks
        while len(self._buffer) >= self._min_bytes:
            yield bytes(self._buffer[: self._min_bytes])
            del self._buffer[: self._min_bytes]
        # On force, yield any remaining bytes
        if force and self._buffer:
            yield bytes(self._buffer)
            self._buffer.clear()


# 4:2:0 chroma needs even dimensions.
_MIN_ENCODED_SIDE = 2

# A packet's pts is its frame's index: a 1/1 base is unrescaled.
_FRAME_INDEX_TIME_BASE = Fraction(1, 1)


def _size_capped_to(width: int, height: int, max_resolution: int) -> tuple[int, int]:
    """``width`` and ``height`` on even sides, scaled down so the long side fits ``max_resolution``."""
    if max_resolution < _MIN_ENCODED_SIDE:
        raise ValueError(f'max_resolution={max_resolution} is below the {_MIN_ENCODED_SIDE}px an encoder can carry')
    scale = min(1.0, max_resolution / max(width, height))
    return max(_MIN_ENCODED_SIDE, int(width * scale) // 2 * 2), max(_MIN_ENCODED_SIDE, int(height * scale) // 2 * 2)


def _timestamp_columns(sig: Signal, axes: ReplayAxes) -> dict[str, np.ndarray]:
    """Each timeline of `sig`, counted from its start in `axes`. A signal on `recorded` and not on
    `axes.recorded_also_on` is put on it too."""
    columns = {name: np.asarray(sig.timestamps(name), dtype=np.int64) for name in sig.timelines}
    also_on = axes.recorded_also_on
    if also_on is not None and RECORDED_TIME in columns and also_on not in columns:
        columns[also_on] = columns[RECORDED_TIME]
    return {name: values - axes.starts.get(name, 0) for name, values in columns.items()}


def _rerun_indexes(timestamps: dict[str, np.ndarray]) -> list[rr.TimeColumn]:
    return [
        rr.TimeColumn(name, duration=values.astype('timedelta64[ns]'))
        if name in _DURATION_TIMELINES
        else rr.TimeColumn(name, sequence=values)
        for name, values in timestamps.items()
    ]


def _sample_indices(timestamps: dict[str, np.ndarray], max_hz: float) -> np.ndarray:
    if max_hz < 0:
        raise ValueError(f'max_hz={max_hz} is not a rate; 0 is the opt-out')
    timeline = duration_timeline(timestamps)
    if timeline is None:
        return np.arange(len(next(iter(timestamps.values()))))
    return _decimation_indices(timestamps[timeline].astype('timedelta64[ns]'), max_hz)


def _encode_frames_as_video(
    rec: rr.RecordingStream,
    entity_path: str,
    sig: Signal,
    columns: dict[str, np.ndarray],
    max_resolution: int,
    max_hz: float,
) -> None:
    codec = rr.VideoCodec.H265
    # A frame may produce 0, 1 or more packets, and so may the final flush.
    index_by_pts: dict[int, int] = {}

    def _log_encoded(packets: Iterable[av.Packet]) -> None:
        for packet in packets:
            assert packet.pts is not None
            index = index_by_pts[packet.pts]
            timestamps = {name: values[index : index + 1] for name, values in columns.items()}
            rr.send_columns(
                entity_path,
                indexes=_rerun_indexes(timestamps),
                columns=rr.VideoStream.columns(sample=[bytes(packet)]),
                recording=rec,
            )

    first_frame = np.asarray(sig[0][0])
    h, w = first_frame.shape[:2]
    width, height = _size_capped_to(w, h, max_resolution)
    kept = set(_sample_indices(columns, max_hz).tolist())
    with av.open('/dev/null', 'w', format='hevc') as container:
        stream = cast(VideoStream, container.add_stream('libx265', rate=30))
        stream.width = width
        stream.height = height
        stream.max_b_frames = 0
        stream.codec_context.time_base = _FRAME_INDEX_TIME_BASE

        rr.log(entity_path, rr.VideoStream(codec=codec), static=True, recording=rec)

        for position, (index, (val, _)) in enumerate((i, sample) for i, sample in enumerate(sig) if i in kept):
            frame = av.VideoFrame.from_ndarray(np.asarray(val), format='rgb24')
            if (width, height) != (w, h):
                frame = frame.reformat(width=width, height=height)
            frame.pts, frame.time_base = position, _FRAME_INDEX_TIME_BASE
            index_by_pts[position] = index
            _log_encoded(stream.encode(frame))

        _log_encoded(stream.encode())


_DOWNSCALE_OPTIONS = {'crf': '28', 'preset': 'veryfast'}


def _mp4_reduced_to(src: Path, max_resolution: int) -> bytes:
    """``src`` re-encoded frame for frame to at most ``max_resolution`` on the long side; unchanged when it fits."""
    with av.open(str(src)) as inp:
        in_stream = inp.streams.video[0]
        source = (in_stream.codec_context.width, in_stream.codec_context.height)
        # Odd sides pass through; evening them here would re-encode every source that already fits.
        if max(source) <= max_resolution:
            return src.read_bytes()
        width, height = _size_capped_to(*source, max_resolution)

        buffer = io.BytesIO()
        with av.open(buffer, 'w', format='mp4') as out:
            out_stream = out.add_stream('libx264', rate=in_stream.average_rate or 30)
            assert isinstance(out_stream, VideoStream)
            out_stream.width = width
            out_stream.height = height
            out_stream.pix_fmt = 'yuv420p'
            out_stream.time_base = in_stream.time_base
            out_stream.max_b_frames = 0
            out_stream.options = dict(_DOWNSCALE_OPTIONS)

            for frame in inp.decode(in_stream):
                scaled = frame.reformat(width=width, height=height, format='yuv420p')
                scaled.pts, scaled.time_base = frame.pts, frame.time_base
                out.mux(out_stream.encode(scaled))
            out.mux(out_stream.encode())

    return buffer.getvalue()


def _log_video_signals(
    rec: rr.RecordingStream,
    ep: Episode,
    signals: EpisodeSignals,
    drainer: _BinaryStreamDrainer,
    max_resolution: int,
    max_hz: float,
    axes: ReplayAxes,
) -> Iterator[bytes]:
    """Log stored videos as frame references, every frame kept, and raw images as a video stream thinned to
    ``max_hz``."""
    for name in signals.videos:
        sig = ep.signals[name]
        if not len(sig):
            continue
        timestamps = _timestamp_columns(sig, axes)
        if isinstance(sig, VideoSignal):
            video_bytes = _mp4_reduced_to(sig.video_path, max_resolution)
            asset = rr.AssetVideo(contents=video_bytes, media_type='video/mp4')
            rr.log(name, asset, static=True, recording=rec)

            frame_pts_ns = asset.read_frame_timestamps_nanos()
            rr.send_columns(
                name,
                indexes=_rerun_indexes(timestamps),
                columns=rr.VideoFrameReference.columns_nanos(frame_pts_ns),
                recording=rec,
            )
        else:
            _encode_frames_as_video(rec, name, sig, timestamps, max_resolution, max_hz)
        yield from drainer.drain()


def _send_scalar_columns(
    rec: rr.RecordingStream, key: str, timestamps: dict[str, np.ndarray], vals: np.ndarray
) -> None:
    time_idx = _rerun_indexes(timestamps)
    if vals.shape[1] == 1:
        columns = rr.Scalars.columns(scalars=vals.ravel())
        rr.send_columns(f'/signals/{key}', indexes=time_idx, columns=columns, recording=rec)
        return
    for i in range(vals.shape[1]):
        columns = rr.Scalars.columns(scalars=vals[:, i])
        rr.send_columns(f'/signals/{key}/{i}', indexes=time_idx, columns=columns, recording=rec)


# Integer nanoseconds put a source recorded at the cap a hair above it.
_RATE_SLACK = 1e-6


def _decimation_indices(ts_arr: np.ndarray, max_hz: float) -> np.ndarray:
    """Indices into ``ts_arr`` whose timestamps sit at least ``1 / max_hz`` apart."""
    if max_hz < 0:
        raise ValueError(f'max_hz={max_hz} is not a rate; 0 is the opt-out')
    if max_hz == 0 or len(ts_arr) < 2:
        return np.arange(len(ts_arr))
    period = np.timedelta64(max(1, round(1e9 / max_hz * (1 - _RATE_SLACK))), 'ns')
    kept = []
    cursor = 0
    while cursor < len(ts_arr):
        kept.append(cursor)
        cursor = int(np.searchsorted(ts_arr, ts_arr[cursor] + period, side='left'))
    return np.asarray(kept, dtype=np.intp)


def _log_numeric_signals(
    rec: rr.RecordingStream,
    ep: Episode,
    signals: EpisodeSignals,
    drainer: _BinaryStreamDrainer,
    max_hz: float,
    axes: ReplayAxes,
) -> Generator[bytes, None, dict[str, tuple[dict[str, np.ndarray], np.ndarray]]]:
    """Log numeric time-series via send_columns. Returns pose/joint data for 3D logging.

    A signal too wide to plot is still read, so that a joint or pose vector of any width reaches the
    3D view.
    """
    gripper = ep.static.get(roboarm_keys.GRIPPER)
    stash_keys = set(signals.poses) | set(signals.joints)
    if gripper:
        stash_keys.add(gripper[roboarm_keys.GRIPPER_SIGNAL])
    pose_data = {}
    unplotted = signals.unplotted

    for key in signals.numerics:
        if key in unplotted and key not in stash_keys:  # nothing would read the values
            continue
        sig = ep.signals[key]
        if len(sig) == 0:
            continue
        timestamps = _timestamp_columns(sig, axes)
        try:
            vals = np.asarray(sig.values(), dtype=np.float64)
        except (TypeError, ValueError):
            # Preserve the rest of the episode when one signal cannot be converted.
            logging.error(f'Signal {key!r} holds values that are not numeric: it is absent from the recording')
            continue
        if vals.ndim == 1:
            vals = vals.reshape(-1, 1)

        keep = _sample_indices(timestamps, max_hz)
        timestamps, vals = {name: values[keep] for name, values in timestamps.items()}, vals[keep]

        if key not in unplotted:
            _send_scalar_columns(rec, key, timestamps, vals)

        if key in stash_keys:
            pose_data[key] = (timestamps, vals)

        yield from drainer.drain()

    return pose_data


# Robot visuals render translucent white so the pose-direction markers stay visible through the
# arm and gripper. The URDF loader turns a visual's material color into its mesh ``albedo_factor``.
_ROBOT_VISUAL_RGBA = '1 1 1 0.5'


def _write_urdf_to_dir(urdf_str: str, meshes: dict[str, bytes], dest: Path, namespace: str) -> Path:
    """Write URDF and mesh files to a directory, rewriting mesh filenames to absolute paths, tinting
    every visual translucent white, and prefixing every link and joint name with ``namespace``.

    Rerun keys a transform on the link name, so two arms driving the same model need their link names
    apart or they resolve to one another's frames.
    """
    root = ET.fromstring(urdf_str)
    for mesh_el in root.iter('mesh'):
        filename = mesh_el.get('filename', '')
        if filename in meshes:
            mesh_el.set('filename', str(dest / filename))
    for visual_el in root.iter('visual'):
        # The URDF loader refuses a visual with two materials.
        for own_material_el in visual_el.findall('material'):
            visual_el.remove(own_material_el)
        material_el = ET.SubElement(visual_el, 'material', name='viewer_translucent')
        ET.SubElement(material_el, 'color', rgba=_ROBOT_VISUAL_RGBA)
    for el in root.iter():
        if el.tag in ('link', 'joint'):
            el.set('name', namespace + el.get('name', ''))
        elif el.tag in ('parent', 'child'):
            el.set('link', namespace + el.get('link', ''))
    urdf_path = dest / 'robot.urdf'
    urdf_path.write_text(ET.tostring(root, encoding='unicode'))
    for name, data in meshes.items():
        safe = Path(name).name  # strip any path components
        (dest / safe).write_bytes(data)
    return urdf_path


def _animate_joint(
    rec: rr.RecordingStream, joint, q_column: np.ndarray, timestamps: dict[str, np.ndarray], entity_path: str
) -> None:
    """Compute and log transforms for a single URDF joint across all timesteps."""
    n = len(q_column)
    translations = np.empty((n, 3), dtype=np.float64)
    quaternions = np.empty((n, 4), dtype=np.float64)
    for i in range(n):
        t = joint.compute_transform(float(q_column[i]))
        translations[i] = t.translation.as_arrow_array().to_pylist()[0]
        quaternions[i] = t.quaternion.as_arrow_array().to_pylist()[0]
    rr.send_columns(
        entity_path,
        indexes=_rerun_indexes(timestamps),
        columns=rr.Transform3D.columns(
            translation=translations,
            quaternion=quaternions,
            child_frame=[joint.child_link] * n,
            parent_frame=[joint.parent_link] * n,
        ),
        recording=rec,
    )


_URDF_ANIM_HZ = 15


def _log_urdf_robot(
    rec: rr.RecordingStream,
    ep: Episode,
    joint_sig: str,
    numeric_data: dict[str, tuple[dict[str, np.ndarray], np.ndarray]],
    drainer: _BinaryStreamDrainer,
) -> Iterator[bytes]:
    """Log the episode's robot model, its joints animated by `joint_sig`."""
    joint_names = ep.static.get(roboarm_keys.JOINT_NAMES)
    urdf_str = ep.static.get(roboarm_keys.URDF)
    meshes = ep.static.get(roboarm_keys.MESHES)
    if not (joint_names and urdf_str and meshes):
        return
    timestamps, q_vals = numeric_data[joint_sig]
    if q_vals.shape[1] != len(joint_names):
        logging.warning(
            f'{joint_sig} carries {q_vals.shape[1]} angles for {len(joint_names)} model joints; skipping its model'
        )
        return
    mount = ep.static.get(eval_keys.MOUNTS, {}).get(joint_sig)
    namespace = f'{joint_sig}.'
    prefix = f'/3d/robot/{joint_sig}'

    def link_path(joint) -> str:
        return f'{prefix}/{joint.child_link.removeprefix(namespace)}'

    with tempfile.TemporaryDirectory() as tmp:
        urdf_path = _write_urdf_to_dir(urdf_str, meshes, Path(tmp), namespace)
        rr.log_file_from_path(str(urdf_path), entity_path_prefix=prefix, static=True, recording=rec)
        tree = UrdfTree.from_file_path(str(urdf_path), entity_path_prefix=prefix)

    # An unattached root link frame shares no space with the poses, and the loader leaves it that way.
    root = rr.Transform3D(translation=mount or np.zeros(3), child_frame=tree.root_link().name)
    rr.log(prefix, root, static=True, recording=rec)
    yield from drainer.drain()

    keep = _sample_indices(timestamps, _URDF_ANIM_HZ)
    ts_ds, q_ds = {name: values[keep] for name, values in timestamps.items()}, q_vals[keep]

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for j_idx, name in enumerate(joint_names):
            joint = tree.get_joint_by_name(namespace + name)
            if joint is not None:
                _animate_joint(rec, joint, q_ds[:, j_idx], ts_ds, link_path(joint))
                yield from drainer.drain()

        # A single ``grip`` signal in [0, 1] drives the gripper joints, each joint's axis sign setting
        # its direction; recordings can overshoot slightly, so clip before scaling by ``travel``.
        # TODO: the spec names one signal, so every model grips with it. Arms that grip independently
        # need it pluralized the way `joint_signals` is.
        gripper = ep.static.get(roboarm_keys.GRIPPER)
        if gripper and gripper[roboarm_keys.GRIPPER_SIGNAL] in numeric_data:
            grip_ts, grip_vals = numeric_data[gripper[roboarm_keys.GRIPPER_SIGNAL]]
            grip_keep = _sample_indices(grip_ts, _URDF_ANIM_HZ)
            grip_times = {name: values[grip_keep] for name, values in grip_ts.items()}
            finger_pos = np.clip(grip_vals[grip_keep, 0], 0.0, 1.0) * gripper[roboarm_keys.GRIPPER_TRAVEL]
            for name in gripper[roboarm_keys.GRIPPER_JOINTS]:
                joint = tree.get_joint_by_name(namespace + name)
                if joint is not None:
                    _animate_joint(rec, joint, finger_pos, grip_times, link_path(joint))
                    yield from drainer.drain()


def _log_pose_signals(
    rec: rr.RecordingStream,
    ep: Episode,
    signals: EpisodeSignals,
    numeric_data: dict[str, tuple[dict[str, np.ndarray], np.ndarray]],
    drainer: _BinaryStreamDrainer,
) -> Iterator[bytes]:
    """Log 3D pose: static full trajectory + current position ball + a URDF model per joint signal."""
    for joint_sig in signals.joints:
        if joint_sig in numeric_data:
            yield from _log_urdf_robot(rec, ep, joint_sig, numeric_data, drainer)

    for key in signals.poses:
        if key not in numeric_data:
            continue
        timestamps, vals = numeric_data[key]
        if vals.ndim < 2 or vals.shape[1] != 7:
            continue
        positions = vals[:, :3]
        color = _pose_color(key)

        _log_static_trail(rec, f'/3d/{key}/trail', positions, color)

        rr.send_columns(
            f'/3d/{key}',
            indexes=_rerun_indexes(timestamps),
            columns=[
                *rr.Points3D.columns(positions=positions).partition([1] * len(vals)),
                *rr.Points3D.columns(colors=np.tile(color, (len(vals), 1))).partition([1] * len(vals)),
                *rr.Points3D.columns(radii=np.full(len(vals), 0.01)),
            ],
            recording=rec,
        )
        yield from drainer.drain()


def _changes(values: np.ndarray) -> np.ndarray:
    """Indices where ``values`` differ from the sample before, the first sample included."""
    return np.flatnonzero(np.concatenate([[True], values[1:] != values[:-1]]))


def _log_text_signals(
    rec: rr.RecordingStream, ep: Episode, signals: EpisodeSignals, drainer: _BinaryStreamDrainer, axes: ReplayAxes
) -> Iterator[bytes]:
    """Log each text value to the text log, and a plotted text signal as a step plot of its value indices.

    A text signal is logged where its value changes rather than thinned to a rate, so no short-lived value drops out.
    """
    plotted = signals.plotted_texts
    ep_signals = ep.signals  # `Episode.signals` builds a new dict on every read
    for key in signals.texts:
        sig = ep_signals[key]
        if not len(sig):
            continue
        timestamps = _timestamp_columns(sig, axes)
        texts = np.asarray([_as_text(value) for value in sig.values()], dtype=object)
        changes = _changes(texts)
        time_idx = _rerun_indexes({name: values[changes] for name, values in timestamps.items()})
        text_columns = rr.TextLog.columns(text=texts[changes])
        rr.send_columns(f'{_TEXT_LOG_ENTITY}/{key}', indexes=time_idx, columns=text_columns, recording=rec)

        if key in plotted:
            values = plotted[key]
            style = rr.SeriesLines(
                names=[_value_legend(values)], interpolation_mode=rr.components.InterpolationMode.StepAfter
            )
            rr.log(f'/signals/{key}', style, static=True, recording=rec)
            # The last sample holds the final value to the end of the episode.
            shown = np.union1d(changes, [len(texts) - 1])
            index_of = {value: index for index, value in enumerate(values)}
            indices = np.asarray([index_of[text] for text in texts[shown]], dtype=np.float64)
            _send_scalar_columns(
                rec, key, {name: values[shown] for name, values in timestamps.items()}, indices.reshape(-1, 1)
            )
        yield from drainer.drain()


def _log_chunk_styles(rec: rr.RecordingStream, command: str, width: int, names: list[str] | None) -> None:
    """Show the chunk of each value of ``command`` as points, named by the value."""
    path = f'/signals/{command}/chunk'
    labels = names or [str(i) for i in range(width)]
    for i in range(width):
        style = rr.SeriesPoints(names=[f'chunk {labels[i]}'], marker_sizes=[2.0])
        rr.log(path if width == 1 else f'{path}/{i}', style, static=True, recording=rec)


def _log_chunks(
    rec: rr.RecordingStream, ep: Episode, signals: EpisodeSignals, drainer: _BinaryStreamDrainer, axes: ReplayAxes
) -> Iterator[bytes]:
    """Draw each chunk that the policy played over the plot of its command, as a point at the time each step was
    due."""
    for command, steps in signals.chunks.items():
        if not len(steps.due_ns):
            continue
        timestamps = {clock: steps.due_ns - axes.starts.get(clock, 0) for clock in steps.clocks}
        _log_chunk_styles(rec, command, steps.values.shape[1], _value_names(command, signals, ep))
        _send_scalar_columns(rec, f'{command}/chunk', timestamps, steps.values)
        yield from drainer.drain()


DEFAULT_MAX_HZ = 30.0
DEFAULT_MAX_RESOLUTION = 640


# A new rerun stream waits for rerun's global recording list with the GIL held, and an orphan sweep holds the list
# while it flushes. Threads that start, drop or sweep recordings only under this lock cannot deadlock.
_RERUN_RECORDING_LIST_LOCK = threading.Lock()


def _releases_orphaned_recordings(stream: Callable[..., Iterator[bytes]]) -> Callable[..., Generator[bytes]]:
    # rerun keeps a recording's native threads after its Python object dies, until an orphan sweep.
    # Only `rr.init` sweeps, so a server that streams many recordings must sweep itself.
    @functools.wraps(stream)
    def wrapper(*args: Any, **kwargs: Any) -> Generator[bytes]:
        try:
            yield from stream(*args, **kwargs)
        finally:
            with _RERUN_RECORDING_LIST_LOCK:
                rerun_bindings.flush_and_cleanup_orphaned_recordings()

    return wrapper


def _send_blueprint(rec: rr.RecordingStream, blueprint: rrb.Blueprint) -> None:
    # `rr.send_blueprint` leaves its in-memory blueprint stream connected, and a connected stream keeps its
    # native threads for the life of the process. Disconnecting the stream ends them.
    application_id = rec.get_application_id()
    assert application_id is not None
    stream = rr.RecordingStream._from_native(
        rerun_bindings.new_blueprint(
            application_id=application_id, make_default=False, make_thread_default=False, default_enabled=True
        )
    )
    stream.set_time('blueprint', sequence=0)
    blueprint._log_to_stream(stream)
    rerun_bindings.send_blueprint(
        stream.memory_recording().storage, make_active=True, make_default=True, recording=rec.to_native()
    )
    stream.disconnect()


def _log_episode(
    rec: rr.RecordingStream,
    ep: Episode,
    episode_id: int,
    max_hz: float,
    max_resolution: int,
    layout: ReplayLayout | None,
    timeline: str | None,
) -> Iterator[bytes]:
    # Each call takes the recording explicitly: `with rec` swaps the thread's recording, and the handle that
    # the swap returns runs an orphan sweep when it dies, outside the lock.
    drainer = _BinaryStreamDrainer(rec.binary_stream(), min_bytes=2**20)
    signals = _collect_signal_groups(ep)
    axes = replay_axes(ep, timeline)
    blueprint = _build_blueprint(signals, ep, layout, timeline)
    with _RERUN_RECORDING_LIST_LOCK:
        _send_blueprint(rec, blueprint)
    if signals.unplotted:
        logging.warning(f'Episode {episode_id}: not plotting {signals.unplotted}')
        notice = _unplotted_notice(signals.unplotted)
        document = rr.TextDocument(notice, media_type=rr.MediaType.MARKDOWN)
        rr.log(_UNPLOTTED_ENTITY, document, static=True, recording=rec)
    yield from drainer.drain()

    _setup_series_names(rec, signals, ep)
    yield from drainer.drain()

    yield from _log_video_signals(rec, ep, signals, drainer, max_resolution, max_hz, axes)
    pose_data = yield from _log_numeric_signals(rec, ep, signals, drainer, max_hz, axes)
    yield from _log_chunks(rec, ep, signals, drainer, axes)
    yield from _log_text_signals(rec, ep, signals, drainer, axes)
    yield from drainer.drain(force=True)  # flush numerics to client before slow pose trails
    yield from _log_pose_signals(rec, ep, signals, pose_data, drainer)
    yield from drainer.drain(force=True)


@_releases_orphaned_recordings
def stream_episode_rrd(
    ds: Dataset,
    episode_id: int,
    max_hz: float = DEFAULT_MAX_HZ,
    max_resolution: int = DEFAULT_MAX_RESOLUTION,
    layout: ReplayLayout | None = None,
    timeline: str | None = None,
) -> Iterator[bytes]:
    """Yield an episode RRD as chunks while it is being generated.

    Raw image streams and numeric signals with a recognized nanosecond clock are thinned to ``max_hz``; a stored
    video keeps every frame. ``max_hz=0`` with a resolution above the source keeps the recording as it was captured.
    Without a ``layout``, the replay shows the cameras and the 3D view in one grid, and on its right a column: the
    charts of each arm, a chart of the stage and count marks of every channel, and Other, a group of the other
    signals. ``timeline`` selects the initial view; all timelines are exported.
    """

    ep = ds[episode_id]
    assert isinstance(ep, Episode)
    logging.info(f'Streaming RRD for episode {episode_id}')

    dataset_root = get_dataset_root(ds)
    dataset_name = Path(dataset_root).name if dataset_root else 'unknown'
    recording_id = f'positronic_ds_{dataset_name}_episode_{episode_id}'
    with _RERUN_RECORDING_LIST_LOCK:
        rec = rr.RecordingStream(application_id=recording_id)
    try:
        yield from _log_episode(rec, ep, episode_id, max_hz, max_resolution, layout, timeline)
    except BaseException as error:
        # A traceback keeps the locals of its frames, so the recording would die after the lock below.
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        # The handle runs an orphan sweep when it dies.
        with _RERUN_RECORDING_LIST_LOCK:
            del rec


def get_dataset_root(dataset: Dataset) -> str | None:
    """Try to extract root path from Dataset type."""

    if 'name' in dataset.meta:
        return dataset.meta['name']

    if isinstance(dataset, LocalDataset):
        return str(dataset.root)

    # If it's a TransformedDataset, unwrap to get the underlying LocalDataset
    if isinstance(dataset, TransformedDataset):
        return get_dataset_root(dataset._dataset)

    return None
