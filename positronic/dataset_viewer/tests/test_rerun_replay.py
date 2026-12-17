import io
import threading
import time
import typing
import xml.etree.ElementTree as ET
from collections.abc import Generator, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import av
import numpy as np
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rerun.blueprint as rrb
import rerun.recording as rr_recording
import rerun_bindings
from eval_vocabulary.episode import LEGACY_TIME_COLUMN
from eval_vocabulary.progress import PROGRESS_CHANNEL, STATE_SIGNAL
from positronic_model_server.serialization import serialise
from rerun.urdf import UrdfTree

from pimm.time import EMITTED_WALL, EMITTED_WORLD, RECEIVED_WALL, RECEIVED_WORLD
from positronic import geom, keys
from positronic.dataset import Time
from positronic.dataset.episode import EpisodeContainer
from positronic.dataset.local_dataset import DiskEpisode, DiskEpisodeWriter, LocalDataset, LocalDatasetWriter
from positronic.dataset.serializers import Serializers, expand_suffixed
from positronic.dataset.tests.utils import DummySignal
from positronic.dataset.vector import RECORDED_TIME, VALUE_COLUMN
from positronic.dataset.video import VideoSignal
from positronic.dataset_viewer import rerun_replay
from positronic.dataset_viewer.rerun_replay import (
    _MAX_PLOTTED_WIDTH,
    ARM_CHARTS,
    ReplayAxes,
    ReplayLayout,
    _build_blueprint,
    _collect_signal_groups,
    _compute_eye_controls,
    _decimation_indices,
    _mp4_reduced_to,
    _size_capped_to,
    _timestamp_columns,
    _unplotted_notice,
    _write_urdf_to_dir,
    stream_episode_rrd,
)
from positronic.drivers.recording import HARNESS_WALL, HARNESS_WORLD
from positronic.drivers.roboarm import command
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.eval import keys as eval_keys
from positronic.policy import keys as policy_keys


def _episode(ep_dir, widths: dict[str, int], static: dict[str, Any] | None = None) -> DiskEpisode:
    with DiskEpisodeWriter(ep_dir) as writer:
        for name, width in widths.items():
            writer.append(name, np.zeros(width, dtype=np.float32), Time(**{RECORDED_TIME: 1000}))
            writer.append(name, np.ones(width, dtype=np.float32), Time(**{RECORDED_TIME: 2000}))
        for name, value in (static or {}).items():
            writer.set_static(name, value)
    return DiskEpisode(ep_dir)


def _reaching_episode(ep_dir, path: np.ndarray) -> DiskEpisode:
    with DiskEpisodeWriter(ep_dir) as writer:
        for i, position in enumerate(path):
            writer.append(keys.EE_POSE, np.r_[position, 0, 0, 0, 1].astype(np.float32), Time(**{RECORDED_TIME: i}))
        writer.set_static(eval_keys.POSE_SIGNALS, [keys.EE_POSE])
    return DiskEpisode(ep_dir)


def _eye(ep: DiskEpisode) -> tuple[np.ndarray, np.ndarray]:
    eye = _compute_eye_controls(_collect_signal_groups(ep), ep)
    assert eye is not None and eye.position is not None and eye.look_target is not None
    return (
        np.array(eye.position.as_arrow_array().to_pylist()[0]),
        np.array(eye.look_target.as_arrow_array().to_pylist()[0]),
    )


@pytest.mark.parametrize('forward', [(1.0, 0.0), (0.0, 1.0), (-0.6, 0.8)])
def test_the_3d_view_looks_across_a_straight_reach_from_a_raised_side(tmp_path, forward):
    forward3 = np.array([*forward, 0.0])
    path = [forward3 * (0.3 + 0.05 * i) + [0.0, 0.0, 0.4 - 0.03 * i] for i in range(10)]
    position, target = _eye(_reaching_episode(tmp_path / 'ep', np.array(path)))

    offset = (position - target) / np.linalg.norm(position - target)
    horizontal = offset * [1.0, 1.0, 0.0]
    assert np.degrees(np.arcsin(offset[2])) == pytest.approx(30.0)
    angle_to_reach = np.degrees(np.arccos(horizontal @ forward3 / np.linalg.norm(horizontal)))
    assert angle_to_reach == pytest.approx(45.0)
    assert np.cross(forward3, horizontal)[2] < 0  # on the robot's right


def test_the_3d_view_looks_at_the_middle_of_the_poses_and_the_base(tmp_path):
    path = np.array([[0.4, 0.2, 0.1], [0.6, -0.2, 0.5], [0.5, 0.0, 0.3]])
    _, target = _eye(_reaching_episode(tmp_path / 'ep', path))

    assert target == pytest.approx([0.3, 0.0, 0.25])


def test_narrow_signals_are_plotted(tmp_path):
    signals = _collect_signal_groups(_episode(tmp_path / 'ep', {keys.JOINTS: 7, keys.GRIP: 1}))

    assert signals.plotted == {keys.JOINTS: 7, keys.GRIP: 1}
    assert signals.unplotted == {}


def test_wide_signal_is_named_instead_of_plotted(tmp_path):
    width = _MAX_PLOTTED_WIDTH + 1
    signals = _collect_signal_groups(_episode(tmp_path / 'ep', {keys.JOINTS: 7, 'wide_signal': width}))

    assert signals.plotted == {keys.JOINTS: 7}
    assert signals.unplotted == {'wide_signal': f'{width} values'}


def test_wide_signal_still_reaches_the_3d_view(tmp_path):
    width = _MAX_PLOTTED_WIDTH + 1
    signals = _collect_signal_groups(_episode(tmp_path / 'ep', {keys.JOINTS: width}))

    assert signals.numerics == [keys.JOINTS]
    assert signals.dims == {keys.JOINTS: width}


def test_every_joint_signal_the_episode_records_is_collected(tmp_path):
    widths = {'robot_state.left.q': 6, 'robot_state.right.q': 6, keys.GRIP: 1}
    static = {eval_keys.JOINT_SIGNALS: ['robot_state.left.q', 'robot_state.right.q', 'robot_state.absent.q']}

    signals = _collect_signal_groups(_episode(tmp_path / 'ep', widths, static))

    assert sorted(signals.joints) == ['robot_state.left.q', 'robot_state.right.q']


def test_released_episodes_singular_joint_signal_still_counts(tmp_path):
    # TODO(#587): delete with the bridge in `_collect_signal_groups`.
    signals = _collect_signal_groups(_episode(tmp_path / 'ep', {keys.JOINTS: 7}, {'joint_signal': keys.JOINTS}))

    assert signals.joints == [keys.JOINTS]


def test_urdf_link_and_joint_names_carry_the_namespace(tmp_path):
    urdf = """<robot name="toy">
      <link name="base"/>
      <link name="arm"/>
      <joint name="shoulder" type="revolute">
        <parent link="base"/>
        <child link="arm"/>
      </joint>
    </robot>"""

    urdf_path = _write_urdf_to_dir(urdf, {}, tmp_path, 'robot_state.left.q.')

    root = ET.fromstring(urdf_path.read_text())
    assert [el.get('name') for el in root.iter('link')] == ['robot_state.left.q.base', 'robot_state.left.q.arm']
    assert [el.get('name') for el in root.iter('joint')] == ['robot_state.left.q.shoulder']
    assert [el.get('link') for el in root.iter('parent')] == ['robot_state.left.q.base']
    assert [el.get('link') for el in root.iter('child')] == ['robot_state.left.q.arm']


_TWO_VISUAL_URDF = """<robot name="toy">
  <link name="painted">
    <visual>
      <geometry><box size="1 1 1"/></geometry>
      <material name="red"><color rgba="1 0 0 1"/></material>
    </visual>
  </link>
  <link name="bare">
    <visual>
      <geometry><box size="1 1 1"/></geometry>
    </visual>
  </link>
  <joint name="fixed" type="fixed">
    <parent link="painted"/>
    <child link="bare"/>
  </joint>
</robot>"""


def _visual_materials(urdf_path: Path, link: str) -> list[tuple[str | None, list[str | None]]]:
    """Each material of the link's visual, as its name and the rgba of its colors."""
    materials = ET.fromstring(urdf_path.read_text()).iterfind(f"link[@name='{link}']/visual/material")
    return [(material.get('name'), [color.get('rgba') for color in material.iter('color')]) for material in materials]


def test_urdf_visual_with_its_own_material_keeps_only_the_tint(tmp_path):
    urdf_path = _write_urdf_to_dir(_TWO_VISUAL_URDF, {}, tmp_path, 'robot.')

    assert _visual_materials(urdf_path, 'robot.painted') == [('viewer_translucent', ['1 1 1 0.5'])]
    UrdfTree.from_file_path(str(urdf_path), entity_path_prefix='/robot')


def test_urdf_visual_without_a_material_gets_the_tint(tmp_path):
    urdf_path = _write_urdf_to_dir(_TWO_VISUAL_URDF, {}, tmp_path, 'robot.')

    assert _visual_materials(urdf_path, 'robot.bare') == [('viewer_translucent', ['1 1 1 0.5'])]


def test_notice_names_every_unplotted_signal_and_its_width():
    notice = _unplotted_notice({'wide_signal': '866 values', 'wider_signal': '120 values'})

    assert '`wide_signal` — 866 values' in notice
    assert '`wider_signal` — 120 values' in notice


_STATES = ['floating', 'floating', 'reaching', 'contact', 'reaching', 'reaching', 'at-target']
_STATE_LEGEND = '0 floating, 1 reaching, 2 contact, 3 control, 4 at-target'
_DELIVERED = f'{PROGRESS_CHANNEL}.delivered'


def _text_episode(ep_dir, texts: dict[str, list[Any]]) -> DiskEpisode:
    with DiskEpisodeWriter(ep_dir) as writer:
        for name, values in texts.items():
            for i, value in enumerate(values):
                writer.append(name, value, Time(**{RECORDED_TIME: 1_000_000_000 * (i + 1)}))
    return DiskEpisode(ep_dir)


def test_a_text_signal_is_plotted_by_its_values_in_order_of_first_appearance(tmp_path):
    modes = ['idle', 'idle', 'busy', 'floating', 'busy']
    signals = _collect_signal_groups(_text_episode(tmp_path / 'ep', {'device.mode': modes}))

    assert signals.numerics == []
    assert signals.plotted_texts == {'device.mode': ['idle', 'busy', 'floating']}
    assert signals.unplotted == {}


_LADDER = ['floating', 'reaching', 'contact', 'control', 'at-target']


def test_a_stage_mark_of_any_channel_is_plotted_by_the_place_of_each_stage_on_the_ladder(tmp_path):
    marks = {
        STATE_SIGNAL: _STATES,
        'data_annotation.state': ['contact', 'floating'],
        'marks.model-v2.state': ['reaching'],
    }
    ep = _text_episode(tmp_path / 'ep', marks)

    assert _collect_signal_groups(ep).plotted_texts == dict.fromkeys(marks, _LADDER)


@pytest.mark.parametrize(
    ('name', 'values'),
    [
        ('device.mode', ['control', 'floating']),
        ('marks.model-v2.state', ['floating', 'nudged']),
        ('state', ['contact']),
    ],
    ids=['no stage mark', 'a code off the ladder', 'no channel'],
)
def test_a_text_signal_that_is_not_a_stage_mark_of_stages_keeps_its_own_order(tmp_path, name, values):
    ep = _text_episode(tmp_path / 'ep', {name: values})

    assert _collect_signal_groups(ep).plotted_texts == {name: values}


def test_a_text_signal_with_too_many_values_is_named_instead_of_plotted(tmp_path):
    count = _MAX_PLOTTED_WIDTH + 1
    signals = _collect_signal_groups(_text_episode(tmp_path / 'ep', {'prompt': [f'p{i}' for i in range(count)]}))

    assert signals.plotted_texts == {}
    assert list(signals.texts) == ['prompt']
    assert signals.unplotted == {'prompt': f'{count} distinct text values'}


def test_an_array_of_text_is_named_instead_of_plotted(tmp_path):
    words = [np.array(['a', 'b']), np.array(['c', 'd'])]
    signals = _collect_signal_groups(_text_episode(tmp_path / 'ep', {'words': words}))

    assert signals.numerics == []
    assert signals.texts == {}
    assert signals.unplotted == {'words': 'values that are not numbers or text'}


def test_a_text_signal_reaches_the_recording_as_a_plot_and_a_text_log(tmp_path):
    root = tmp_path / 'ds'
    with LocalDatasetWriter(root) as dataset_writer, dataset_writer.new_episode() as writer:
        for i, state in enumerate(_STATES):
            writer.append(STATE_SIGNAL, state, Time(**{RECORDED_TIME: 1_000_000_000 * (i + 1)}))
    rrd = tmp_path / 'ep.rrd'
    rrd.write_bytes(b''.join(stream_episode_rrd(LocalDataset(root), 0)))

    columns = rr_recording.load_recording(str(rrd)).schema().component_columns()
    archetypes = {(column.entity_path, column.archetype) for column in columns}
    assert (f'/signals/{STATE_SIGNAL}', 'rerun.archetypes.Scalars') in archetypes
    assert (f'/text/{STATE_SIGNAL}', 'rerun.archetypes.TextLog') in archetypes


def _numeric_dataset(root: Path) -> LocalDataset:
    with LocalDatasetWriter(root) as dataset_writer, dataset_writer.new_episode() as writer:
        for i in range(3):
            writer.append('x', np.array([i, 1.0]), Time(**{RECORDED_TIME: 1_000_000_000 * (i + 1)}))
    return LocalDataset(root)


@pytest.mark.parametrize('read_all', [True, False])
def test_an_ended_stream_releases_its_recording_threads(tmp_path, read_all):
    # A leaked recording keeps two threads; other tests in the worker may start or end a few of their own.
    streams = 10
    ds = _numeric_dataset(tmp_path / 'ds')
    process = psutil.Process()
    b''.join(stream_episode_rrd(ds, 0))
    threads = process.num_threads()

    for _ in range(streams):
        stream = stream_episode_rrd(ds, 0)
        next(stream)
        if read_all:
            b''.join(stream)
        stream.close()

    assert process.num_threads() < threads + streams


def test_threads_never_start_a_recording_while_another_sweeps_orphans(tmp_path, monkeypatch):
    # In rerun, a creation waits for the list with the GIL held, and a sweep flushes with the list held.
    # Two such calls at the same time in two threads can deadlock the process.
    ds = _numeric_dataset(tmp_path / 'ds')
    active: list[str] = []
    overlaps: list[tuple[str, ...]] = []
    state = threading.Lock()
    # The real calls run one at a time, so a deadlock shows as an overlap and not as a hung test.
    one_real_call = threading.Lock()

    def spy(name: str, call: Any) -> Any:
        def spied(*args: Any, **kwargs: Any) -> Any:
            with state:
                if active:
                    overlaps.append((*active, name))
                active.append(name)
            try:
                with one_real_call:
                    time.sleep(0.002)  # Keep the call open long enough for another thread to enter.
                    return call(*args, **kwargs)
            finally:
                with state:
                    active.remove(name)

        return spied

    # The rerun calls that take rerun's global recording list: two creations and two orphan sweeps.
    for name in (
        'new_recording',
        'new_blueprint',
        'flush_and_cleanup_orphaned_recordings',
        'disconnect_orphaned_recordings',
    ):
        monkeypatch.setattr(rerun_bindings, name, spy(name, getattr(rerun_bindings, name)))
    start = threading.Barrier(8)

    def stream_episodes() -> None:
        start.wait()
        for _ in range(3):
            b''.join(stream_episode_rrd(ds, 0))

    workers = [threading.Thread(target=stream_episodes) for _ in range(8)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    assert overlaps == []


def _spy_on_sweeps_outside_the_lock(monkeypatch) -> list[str]:
    """The names of the orphan sweeps that run while the recording list lock is free, as they run."""
    outside: list[str] = []

    def spy(name: str, call: Any) -> Any:
        def spied(*args: Any, **kwargs: Any) -> Any:
            if not rerun_replay._RERUN_RECORDING_LIST_LOCK.locked():
                outside.append(name)
            return call(*args, **kwargs)

        return spied

    for name in ('flush_and_cleanup_orphaned_recordings', 'disconnect_orphaned_recordings'):
        monkeypatch.setattr(rerun_bindings, name, spy(name, getattr(rerun_bindings, name)))
    return outside


def _read_to_the_end(stream: Iterator[bytes]) -> None:
    b''.join(stream)


def _close_after_one_chunk(stream: Generator[bytes, None, None]) -> None:
    next(stream)
    stream.close()


@pytest.mark.parametrize('consume', [_read_to_the_end, _close_after_one_chunk])
def test_every_orphan_sweep_of_a_stream_runs_under_the_recording_list_lock(tmp_path, monkeypatch, consume):
    # A sweep outside the lock can run while another thread creates a recording.
    ds = _numeric_dataset(tmp_path / 'ds')
    outside = _spy_on_sweeps_outside_the_lock(monkeypatch)

    consume(stream_episode_rrd(ds, 0))

    assert outside == []


def test_a_stream_that_raises_sweeps_its_recording_under_the_lock(tmp_path, monkeypatch):
    ds = _numeric_dataset(tmp_path / 'ds')
    outside = _spy_on_sweeps_outside_the_lock(monkeypatch)

    def failing_text(*args: Any, **kwargs: Any) -> Iterator[bytes]:
        yield b''
        raise RuntimeError('a text signal failed')

    monkeypatch.setattr(rerun_replay, '_log_text_signals', failing_text)
    with pytest.raises(RuntimeError, match='a text signal failed'):
        b''.join(stream_episode_rrd(ds, 0))

    assert outside == []


def test_a_streamed_recording_carries_its_blueprint(tmp_path):
    rrd = b''.join(stream_episode_rrd(_numeric_dataset(tmp_path / 'ds'), 0))

    assert rrb.archetypes.ContainerBlueprint.archetype().encode() in rrd


@pytest.fixture
def rec() -> rerun_replay.rr.RecordingStream:
    return rerun_replay.rr.RecordingStream('test')


# Axes that keep each clock as recorded.
_RAW_AXES = ReplayAxes(recorded_also_on=None, starts={})


def _null_drainer(rec: rerun_replay.rr.RecordingStream) -> rerun_replay._BinaryStreamDrainer:
    return rerun_replay._BinaryStreamDrainer(rec.binary_stream(), min_bytes=1)


@pytest.mark.parametrize('selected', [None, 'tick'])
def test_numeric_and_pose_samples_keep_their_coordinates_after_thinning(tmp_path, monkeypatch, selected):
    sent = {}
    send = rerun_replay.rr.send_columns

    def send_columns(path, indexes, columns, recording=None):
        sent[path] = {index.timeline_name(): index.as_arrow_array().cast(pa.int64()).to_pylist() for index in indexes}
        send(path, indexes=indexes, columns=columns, recording=recording)

    monkeypatch.setattr(rerun_replay.rr, 'send_columns', send_columns)
    root = tmp_path / 'ds'
    with LocalDatasetWriter(root) as ds, ds.new_episode() as writer:
        writer.set_static(eval_keys.POSE_SIGNALS, ['pose'])
        for i in range(6):
            ts = Time(**{RECEIVED_WORLD: i * 10_000_000, RECEIVED_WALL: 2**53 + i + 1, 'tick': i})
            writer.append('pose', np.array([i, 0, 0, 0, 0, 0, 1], dtype=float), ts)
            writer.append('camera', np.full((16, 16, 3), i * 30, dtype=np.uint8), ts)
            writer.append('other', i, Time(device=i))
    rrd = tmp_path / 'ep.rrd'
    rrd.write_bytes(b''.join(stream_episode_rrd(LocalDataset(root), 0, max_hz=30, timeline=selected)))

    # Each clock counts from its first sample; `tick` is not a clock.
    kept = {RECEIVED_WORLD: [0, 40_000_000], RECEIVED_WALL: [0, 4], 'tick': [0, 4]}
    assert sent['/signals/pose/0'] == kept
    assert sent['/3d/pose'] == kept
    assert sent['camera'] == {
        RECEIVED_WORLD: [i * 10_000_000 for i in range(6)],
        RECEIVED_WALL: list(range(6)),
        'tick': list(range(6)),
    }
    assert sent['/signals/other'] == {'device': list(range(6))}
    schema = rr_recording.load_recording(str(rrd)).schema()
    assert {column.name for column in schema.index_columns()} == {*kept, 'device'}


def test_timeline_kinds_preserve_integer_precision():
    names = [
        EMITTED_WALL,
        EMITTED_WORLD,
        RECEIVED_WALL,
        RECEIVED_WORLD,
        HARNESS_WALL,
        HARNESS_WORLD,
        RECORDED_TIME,
        'tick',
    ]
    values = np.array([2**53 + 1, 2**53 + 3], dtype=np.int64)
    indexes = rerun_replay._rerun_indexes(dict.fromkeys(names, values))
    for index in indexes:
        array = index.as_arrow_array()
        assert array.cast(pa.int64()).to_pylist() == values.tolist()
        assert array.type == (pa.int64() if index.timeline_name() == 'tick' else pa.duration('ns'))


@pytest.mark.parametrize(
    'names, expected',
    [
        ((RECORDED_TIME,), RECORDED_TIME),
        ((EMITTED_WALL, RECEIVED_WORLD, RECORDED_TIME), RECEIVED_WORLD),
        ((EMITTED_WORLD, RECEIVED_WORLD, RECORDED_TIME, HARNESS_WALL, HARNESS_WORLD), HARNESS_WORLD),
        (('tick',), 'tick'),
    ],
)
def test_initial_timeline_prefers_harness_then_receipt_then_legacy_world_time(tmp_path, names, expected):
    with DiskEpisodeWriter(tmp_path / 'ep') as writer:
        writer.append('value', 1, Time(**dict.fromkeys(names, 1)))
    ep = DiskEpisode(tmp_path / 'ep')
    blueprint = _build_blueprint(_collect_signal_groups(ep), ep, None)
    assert blueprint.time_panel.timeline == expected


def test_a_text_signal_is_logged_where_its_value_changes(rec, tmp_path, monkeypatch):
    sent: dict[str, tuple[list[int], list[Any]]] = {}
    styles: dict[str, Any] = {}

    def send_columns(path, indexes, columns, recording=None):
        times = indexes[0].as_arrow_array().cast(pa.int64()).to_pylist()
        sent[path] = (times, [value for column in columns for value in column.as_arrow_array().to_pylist()])

    monkeypatch.setattr(rerun_replay.rr, 'send_columns', send_columns)
    monkeypatch.setattr(rerun_replay.rr, 'log', lambda path, value, **kwargs: styles.__setitem__(path, value))
    ep = _text_episode(tmp_path / 'ep', {STATE_SIGNAL: _STATES})

    list(rerun_replay._log_text_signals(rec, ep, _collect_signal_groups(ep), _null_drainer(rec), _RAW_AXES))

    second = 1_000_000_000
    changes = [second, 3 * second, 4 * second, 5 * second, 7 * second]
    texts = [['floating'], ['reaching'], ['contact'], ['reaching'], ['at-target']]
    assert sent[f'/text/{STATE_SIGNAL}'] == (changes, texts)
    assert sent[f'/signals/{STATE_SIGNAL}'] == (changes, [[0.0], [1.0], [2.0], [1.0], [4.0]])
    names = styles[f'/signals/{STATE_SIGNAL}'].names.as_arrow_array().to_pylist()
    assert names == [_STATE_LEGEND]


def _logged_texts(rec, ep, monkeypatch) -> dict[str, list[Any]]:
    """The text of each entry that `_log_text_signals` sends to the text log of each signal of ``ep``."""
    sent: dict[str, list[Any]] = {}

    def send_columns(path, indexes, columns, recording=None):
        sent[path] = [value for column in columns for value in column.as_arrow_array().to_pylist()]

    monkeypatch.setattr(rerun_replay.rr, 'send_columns', send_columns)
    monkeypatch.setattr(rerun_replay.rr, 'log', lambda *args, **kwargs: None)
    list(rerun_replay._log_text_signals(rec, ep, _collect_signal_groups(ep), _null_drainer(rec), _RAW_AXES))
    prefix = f'{rerun_replay._TEXT_LOG_ENTITY}/'
    return {path.removeprefix(prefix): texts for path, texts in sent.items() if path.startswith(prefix)}


def test_a_bytes_signal_shows_in_the_text_log_as_the_value_of_its_msgpack(rec, tmp_path, monkeypatch):
    answers = [
        serialise({'actions': np.zeros((32, 8), dtype=np.float32), 'timing': {'infer_ms': 125.0}}),
        serialise({'actions': np.array([0.5, 1.0]), 'image': b'\xff' * 64}),
    ]
    ep = _text_episode(tmp_path / 'ep', {'policy.log.call.answer': answers})

    assert _logged_texts(rec, ep, monkeypatch) == {
        'policy.log.call.answer': [
            ['{"actions": "float32[32, 8]", "timing": {"infer_ms": 125.0}}'],
            ['{"actions": [0.5, 1.0], "image": "64 bytes"}'],
        ]
    }


def test_bytes_that_hold_no_msgpack_value_show_their_size(rec, tmp_path, monkeypatch):
    ep = _text_episode(tmp_path / 'ep', {'policy.log.blob': [b'\xc1\xc1\xc1']})

    assert _collect_signal_groups(ep).neither_numeric_nor_text == []
    assert _logged_texts(rec, ep, monkeypatch) == {'policy.log.blob': [['3 bytes']]}


def test_a_text_log_entry_keeps_all_its_coordinates(rec, tmp_path, monkeypatch):
    sent: dict[str, dict[str, list[int]]] = {}

    def send_columns(path, indexes, columns, recording=None):
        sent[path] = {index.timeline_name(): index.as_arrow_array().cast(pa.int64()).to_pylist() for index in indexes}

    monkeypatch.setattr(rerun_replay.rr, 'send_columns', send_columns)
    monkeypatch.setattr(rerun_replay.rr, 'log', lambda *args, **kwargs: None)
    machine_clock = 1_011_234_567_890_123  # nanoseconds since boot, far from the epoch
    with DiskEpisodeWriter(tmp_path / 'ep') as writer:
        writer.append('robot.q', np.zeros(2), Time(**{RECORDED_TIME: machine_clock}))
        writer.append(STATE_SIGNAL, 'floating', Time(**{RECEIVED_WALL: machine_clock, RECEIVED_WORLD: 1000, 'tick': 4}))
        writer.append(
            STATE_SIGNAL, 'reaching', Time(**{RECEIVED_WALL: machine_clock + 1000, RECEIVED_WORLD: 2000, 'tick': 5})
        )
    ep = DiskEpisode(tmp_path / 'ep')

    list(rerun_replay._log_text_signals(rec, ep, _collect_signal_groups(ep), _null_drainer(rec), _RAW_AXES))

    assert sent[f'/text/{STATE_SIGNAL}'] == {
        RECEIVED_WALL: [machine_clock, machine_clock + 1000],
        RECEIVED_WORLD: [1000, 2000],
        'tick': [4, 5],
    }


def test_disjoint_text_timelines_are_exported(rec, tmp_path, monkeypatch):
    sent: dict[str, dict[str, list[int]]] = {}

    def send_columns(path, indexes, columns, recording=None):
        sent[path] = {index.timeline_name(): index.as_arrow_array().cast(pa.int64()).to_pylist() for index in indexes}

    monkeypatch.setattr(rerun_replay.rr, 'send_columns', send_columns)
    monkeypatch.setattr(rerun_replay.rr, 'log', lambda *args, **kwargs: None)
    with DiskEpisodeWriter(tmp_path / 'ep') as writer:
        writer.append(STATE_SIGNAL, 'floating', Time(**{RECORDED_TIME: 4_000_000_000}))
        writer.append('device.state', 'ready', Time(device=7))
    ep = DiskEpisode(tmp_path / 'ep')

    list(rerun_replay._log_text_signals(rec, ep, _collect_signal_groups(ep), _null_drainer(rec), _RAW_AXES))

    assert sent[f'/text/{STATE_SIGNAL}'] == {RECORDED_TIME: [4_000_000_000]}
    assert sent['/text/device.state'] == {'device': [7]}


def _capture_indexes(monkeypatch) -> dict[str, dict[str, list[int]]]:
    sent: dict[str, dict[str, list[int]]] = {}
    send = rerun_replay.rr.send_columns

    def send_columns(path, indexes, columns, recording=None):
        sent[path] = {index.timeline_name(): index.as_arrow_array().cast(pa.int64()).to_pylist() for index in indexes}
        send(path, indexes=indexes, columns=columns, recording=recording)

    monkeypatch.setattr(rerun_replay.rr, 'send_columns', send_columns)
    return sent


@pytest.mark.parametrize('world', [(RECEIVED_WORLD,), (HARNESS_WORLD, RECEIVED_WORLD)])
def test_a_legacy_signal_is_on_the_timeline_the_replay_opens_on(tmp_path, monkeypatch, world):
    sent = _capture_indexes(monkeypatch)
    times = [1_000_000_000, 2_000_000_000]
    root = tmp_path / 'ds'
    with LocalDatasetWriter(root) as ds, ds.new_episode() as writer:
        for ts in times:
            writer.append('robot.q', np.zeros(2), Time(**dict.fromkeys(world, ts)))
            writer.append('camera', np.zeros((16, 16, 3), dtype=np.uint8), Time(**{RECORDED_TIME: ts}))
        episode_dir = writer.path
    # The layout of a file with no format version: one `timestamp` column, read on `recorded`.
    for name, values in ((STATE_SIGNAL, ['floating', 'reaching']), ('progress.delivered', [0, 1])):
        pq.write_table(
            pa.table({LEGACY_TIME_COLUMN: pa.array(times, type=pa.int64()), VALUE_COLUMN: values}),
            episode_dir / f'{name}.parquet',
        )

    b''.join(stream_episode_rrd(LocalDataset(root), 0))

    from_start = [0, 1_000_000_000]
    both = {RECORDED_TIME: from_start, world[0]: from_start}
    assert sent[f'/text/{STATE_SIGNAL}'] == both
    assert sent[f'/signals/{STATE_SIGNAL}'] == both
    assert sent['/signals/progress.delivered'] == both
    assert sent['camera'] == both
    assert sent['/signals/robot.q/0'] == dict.fromkeys(world, from_start)


@pytest.mark.parametrize(
    ('selected', 'copied_to'), [(RECEIVED_WORLD, RECEIVED_WORLD), (HARNESS_WALL, None), ('tick', None)]
)
def test_a_legacy_signal_is_copied_to_a_selected_timeline_only_on_the_world_clock(
    tmp_path, monkeypatch, selected, copied_to
):
    sent = _capture_indexes(monkeypatch)
    times = [1_000_000_000, 2_000_000_000]
    root = tmp_path / 'ds'
    with LocalDatasetWriter(root) as ds, ds.new_episode() as writer:
        for i, ts in enumerate(times):
            on = {HARNESS_WORLD: ts, RECEIVED_WORLD: ts, HARNESS_WALL: ts + 5, 'tick': i}
            writer.append('robot.q', np.zeros(2), Time(**on))
            writer.append(STATE_SIGNAL, ['floating', 'reaching'][i], Time(**{RECORDED_TIME: ts}))

    b''.join(stream_episode_rrd(LocalDataset(root), 0, timeline=selected))

    from_start = [0, 1_000_000_000]
    expected = {RECORDED_TIME: from_start} if copied_to is None else {RECORDED_TIME: from_start, copied_to: from_start}
    assert sent[f'/text/{STATE_SIGNAL}'] == expected


@pytest.mark.parametrize('world', [RECEIVED_WORLD, HARNESS_WORLD])
def test_a_signal_on_the_replay_timeline_and_recorded_keeps_its_own_coordinates(tmp_path, monkeypatch, world):
    sent = _capture_indexes(monkeypatch)
    root = tmp_path / 'ds'
    with LocalDatasetWriter(root) as ds, ds.new_episode() as writer:
        writer.append(STATE_SIGNAL, 'floating', Time(**{RECORDED_TIME: 5, world: 7}))
        writer.append(STATE_SIGNAL, 'reaching', Time(**{RECORDED_TIME: 6, world: 9}))

    b''.join(stream_episode_rrd(LocalDataset(root), 0))

    assert sent[f'/text/{STATE_SIGNAL}'] == {RECORDED_TIME: [0, 1], world: [0, 2]}


# A clock that counts from the machine's boot, as on a computer that has run for 55 days.
_BOOT_CLOCK_NS = 55 * 24 * 3600 * 1_000_000_000


def test_a_replay_of_a_clock_far_from_zero_opens_at_the_episode_start(tmp_path, monkeypatch):
    sent = _capture_indexes(monkeypatch)
    root = tmp_path / 'ds'
    with LocalDatasetWriter(root) as ds, ds.new_episode() as writer:
        for i in range(3):
            ts = Time(**{RECEIVED_WORLD: _BOOT_CLOCK_NS + i * 100_000_000, RECORDED_TIME: _BOOT_CLOCK_NS + i})
            writer.append('robot.q', np.zeros(2), ts)
            writer.append('camera', np.zeros((16, 16, 3), dtype=np.uint8), ts)

    b''.join(stream_episode_rrd(LocalDataset(root), 0, max_hz=0))

    from_start = {RECEIVED_WORLD: [0, 100_000_000, 200_000_000], RECORDED_TIME: [0, 1, 2]}
    assert sent['/signals/robot.q/0'] == from_start
    assert sent['camera'] == from_start


def test_each_clock_counts_from_its_earliest_sample_in_the_episode_and_a_sequence_keeps_its_values(
    tmp_path, monkeypatch
):
    sent = _capture_indexes(monkeypatch)
    root = tmp_path / 'ds'
    with LocalDatasetWriter(root) as ds, ds.new_episode() as writer:
        writer.append('early', np.zeros(1), Time(**{RECEIVED_WORLD: _BOOT_CLOCK_NS, 'tick': 7}))
        writer.append('late', np.zeros(1), Time(**{RECEIVED_WORLD: _BOOT_CLOCK_NS + 500, 'tick': 9}))

    b''.join(stream_episode_rrd(LocalDataset(root), 0, max_hz=0))

    assert sent['/signals/early'] == {RECEIVED_WORLD: [0], 'tick': [7]}
    assert sent['/signals/late'] == {RECEIVED_WORLD: [500], 'tick': [9]}


def test_a_recorded_signal_copied_to_the_world_clock_can_set_its_start(tmp_path, monkeypatch):
    sent = _capture_indexes(monkeypatch)
    root = tmp_path / 'ds'
    with LocalDatasetWriter(root) as ds, ds.new_episode() as writer:
        writer.append(STATE_SIGNAL, 'floating', Time(**{RECORDED_TIME: _BOOT_CLOCK_NS}))
        writer.append('robot.q', np.zeros(2), Time(**{RECEIVED_WORLD: _BOOT_CLOCK_NS + 300}))

    b''.join(stream_episode_rrd(LocalDataset(root), 0, max_hz=0))

    assert sent[f'/text/{STATE_SIGNAL}'] == {RECORDED_TIME: [0], RECEIVED_WORLD: [0]}
    assert sent['/signals/robot.q/0'] == {RECEIVED_WORLD: [300]}


def test_a_text_log_displays_all_timelines():
    columns = rerun_replay._text_log_view(STATE_SIGNAL).properties['TextLogColumns']
    assert isinstance(columns, rrb.TextLogColumns) and columns.timeline_columns is None


def _tabs(container: Any) -> list[rrb.Tabs]:
    found = [container] if isinstance(container, rrb.Tabs) else []
    return found + [tabs for child in getattr(container, 'contents', None) or [] for tabs in _tabs(child)]


def test_a_tab_group_opens_on_its_text_signal(tmp_path):
    with DiskEpisodeWriter(tmp_path / 'ep') as writer:
        for i, state in enumerate(_STATES):
            writer.append('device.level', float(i), Time(**{RECORDED_TIME: 1_000_000_000 * (i + 1)}))
            writer.append('device.mode', state, Time(**{RECORDED_TIME: 1_000_000_000 * (i + 1)}))
            writer.append('robot.q', np.zeros(2), Time(**{RECORDED_TIME: 1_000_000_000 * (i + 1)}))
            writer.append('robot.dq', np.zeros(2), Time(**{RECORDED_TIME: 1_000_000_000 * (i + 1)}))
    ep = DiskEpisode(tmp_path / 'ep')

    blueprint = _build_blueprint(_collect_signal_groups(ep), ep, None)
    tabs = {tab.name: tab.active_tab for tab in _tabs(blueprint.root_container)}

    assert (tabs['device'], tabs['robot']) == (1, None)


def _layout(charts: dict[str, list[str] | dict[str, str]], show_unnamed_signals: bool = True) -> ReplayLayout:
    return ReplayLayout(
        split_shares=(3, 1), view_shares=(1, 3), charts=charts, show_unnamed_signals=show_unnamed_signals
    )


def _root(signals: rerun_replay.EpisodeSignals, ep: DiskEpisode, layout: ReplayLayout | None) -> Any:
    return _build_blueprint(signals, ep, layout).root_container


def _bottom_row(ep: DiskEpisode, layout: ReplayLayout) -> list[Any]:
    return _root(_collect_signal_groups(ep), ep, layout).contents[-1].contents


_GRIP: dict[str, list[str] | dict[str, str]] = {'Grip': {'Target': keys.TARGET_GRIP, 'Current': keys.GRIP}}


def test_a_layout_puts_the_3d_view_left_of_the_cameras_at_its_shares_over_the_charts(tmp_path):
    ep = _episode(tmp_path / 'ep', {keys.EE_POSE: 7, keys.GRIP: 1}, {eval_keys.POSE_SIGNALS: [keys.EE_POSE]})
    signals = replace(_collect_signal_groups(ep), videos=['camera'])

    root = _root(signals, ep, _layout(_GRIP))

    top, bottom = root.contents
    assert list(root.row_shares) == [3, 1]
    assert [type(view) for view in top.contents] == [rrb.Spatial3DView, rrb.Grid]
    assert list(top.column_shares) == [1, 3]
    assert [type(view) for view in top.contents[1].contents] == [rrb.Spatial2DView]
    assert isinstance(bottom, rrb.Horizontal)


def test_a_layout_with_the_3d_view_in_the_camera_grid_puts_it_after_the_cameras(tmp_path):
    ep = _episode(tmp_path / 'ep', {keys.EE_POSE: 7, keys.GRIP: 1}, {eval_keys.POSE_SIGNALS: [keys.EE_POSE]})
    signals = replace(_collect_signal_groups(ep), videos=['left', 'right'])

    root = _root(signals, ep, replace(_layout(_GRIP), trajectory_in_camera_grid=True))

    top, bottom = root.contents
    assert list(root.row_shares) == [3, 1]
    assert isinstance(top, rrb.Grid)
    assert [(type(view), view.name) for view in top.contents] == [
        (rrb.Spatial2DView, 'left'),
        (rrb.Spatial2DView, 'right'),
        (rrb.Spatial3DView, '3D Trajectory'),
    ]
    assert isinstance(bottom, rrb.Horizontal)


def test_a_layout_with_the_charts_beside_stacks_them_right_of_the_views_at_its_split(tmp_path):
    ep = _episode(
        tmp_path / 'ep', {keys.EE_POSE: 7, keys.JOINTS: 7, keys.GRIP: 1}, {eval_keys.POSE_SIGNALS: [keys.EE_POSE]}
    )
    signals = replace(_collect_signal_groups(ep), videos=['left', 'right'])
    charts = {'Robot State/Joints': [keys.JOINTS], **_GRIP}
    layout = replace(_layout(charts, False), trajectory_in_camera_grid=True, charts_beside=True)

    root = _root(signals, ep, layout)

    media, column = root.contents
    assert isinstance(root, rrb.Horizontal)
    assert np.asarray(root.column_shares).tolist() == [3, 1]
    assert isinstance(media, rrb.Grid)
    assert isinstance(column, rrb.Vertical)
    assert [type(chart) for chart in column.contents] == [rrb.Tabs, rrb.TimeSeriesView]


def test_a_top_view_with_no_signal_to_show_is_left_out(tmp_path):
    ep = _episode(tmp_path / 'ep', {keys.GRIP: 1})

    assert [type(row) for row in _root(_collect_signal_groups(ep), ep, _layout(_GRIP)).contents] == [rrb.Horizontal]


def test_a_group_shows_its_charts_as_tabs_under_its_name_where_it_first_appears(tmp_path):
    ep = _episode(tmp_path / 'ep', {keys.JOINTS: 7, keys.JOINT_VEL: 7, keys.GRIP: 1, keys.TARGET_GRIP: 1})
    charts = {'Robot State/Joints': [keys.JOINTS], **_GRIP, 'Robot State/Joints Vel': [keys.JOINT_VEL]}

    group, grip = _bottom_row(ep, _layout(charts, show_unnamed_signals=False))

    (named,) = group.contents
    assert named.name == 'Robot State'
    assert [chart.name for chart in named.contents] == ['Joints', 'Joints Vel']
    assert isinstance(grip, rrb.TimeSeriesView)
    assert grip.name == 'Grip'


def _line_names(view: Any) -> dict[str, list[str]]:
    return {str(path): lines.names.as_arrow_array().to_pylist() for path, lines in view.visualizer_overrides.items()}


def _legend_visible(view: Any) -> bool:
    return view.properties['PlotLegend'].visible.as_arrow_array().to_pylist() == [True]


def test_a_dict_names_each_line_by_its_key_and_a_list_by_its_signal(tmp_path):
    static = {eval_keys.JOINT_SIGNALS: [keys.JOINTS], roboarm_keys.JOINT_NAMES: ['j1', 'j2']}
    widths = {keys.GRIP: 1, keys.TARGET_GRIP: 1, keys.JOINTS: 2, keys.TARGET_JOINTS: 2}
    ep = _episode(tmp_path / 'ep', widths, static)
    charts = {
        'Labelled': {'Current': keys.GRIP, 'State': keys.JOINTS},
        'Listed': [keys.TARGET_GRIP, keys.TARGET_JOINTS],
    }

    labelled, listed = _bottom_row(ep, _layout(charts, show_unnamed_signals=False))

    assert _line_names(labelled) == {
        f'/signals/{keys.GRIP}': ['Current'],
        f'/signals/{keys.JOINTS}/0': ['State j1'],
        f'/signals/{keys.JOINTS}/1': ['State j2'],
    }
    assert _line_names(listed) == {f'/signals/{keys.TARGET_GRIP}': [keys.TARGET_GRIP]}


def test_joint_commands_and_joint_deltas_name_their_values_by_joint(tmp_path):
    static = {eval_keys.JOINT_SIGNALS: [keys.JOINTS], roboarm_keys.JOINT_NAMES: ['j1', 'j2']}
    widths = {keys.JOINTS: 2, keys.JOINT_VEL: 2, keys.TARGET_JOINTS: 2, keys.TARGET_JOINT_DELTAS: 2}
    ep = _episode(tmp_path / 'ep', widths, static)
    signals = _collect_signal_groups(ep)

    assert {key: rerun_replay._value_names(key, signals, ep) for key in widths} == dict.fromkeys(widths, ['j1', 'j2'])


def test_a_joint_delta_signal_with_another_width_than_the_arm_keeps_value_indices(tmp_path):
    static = {eval_keys.JOINT_SIGNALS: [keys.JOINTS], roboarm_keys.JOINT_NAMES: ['j1', 'j2']}
    ep = _episode(tmp_path / 'ep', {keys.JOINTS: 2, keys.TARGET_JOINT_DELTAS: 3}, static)

    assert rerun_replay._value_names(keys.TARGET_JOINT_DELTAS, _collect_signal_groups(ep), ep) is None


def test_the_arm_charts_plot_the_motion_signals_of_each_kind_of_arm_command():
    one_of_each_kind = (
        command.CartesianPosition(geom.Transform3D.identity),
        command.CartesianDelta(geom.Transform3D.identity),
        command.JointPosition(np.zeros(7)),
        command.JointDelta(np.zeros(7)),
    )
    assert {type(cmd) for cmd in one_of_each_kind} == set(typing.get_args(command.CommandType))
    recorded = {
        name
        for cmd in one_of_each_kind
        for name, _ in expand_suffixed(keys.ROBOT_COMMAND, Serializers.robot_command(cmd))
    }
    charted = {
        signal
        for signals in ARM_CHARTS.values()
        for signal in (signals.values() if isinstance(signals, dict) else signals)
    }

    assert recorded <= charted


def test_a_chart_plots_the_signals_the_episode_records_and_a_chart_with_none_is_left_out(tmp_path):
    ep = _episode(tmp_path / 'ep', {keys.GRIP: 1})
    charts = {'Commands/Joints': [keys.TARGET_JOINTS], **_GRIP}

    (view,) = _bottom_row(ep, _layout(charts, show_unnamed_signals=False))

    assert view.contents == [f'/signals/{keys.GRIP}/**']
    assert not _legend_visible(view)


def test_the_signals_no_chart_plots_follow_the_charts_in_one_group(tmp_path):
    widths = {keys.GRIP: 1, keys.TARGET_GRIP: 1, _DELIVERED: 1, 'progress.placed': 1, 'device.level': 1}
    ep = _episode(tmp_path / 'ep', widths)

    grip, other = _bottom_row(ep, _layout(_GRIP))

    (group,) = other.contents
    assert grip.name == 'Grip'
    assert group.name == 'Other'
    assert [view.name for view in group.contents] == ['device.level', 'progress']


def test_other_lists_its_signals_by_name_in_any_order_the_recording_holds_them(tmp_path):
    ep = _episode(tmp_path / 'ep', {'b.level': 1, 'a.speed': 1, 'c.load': 1, 'a.level': 1})
    signals = _collect_signal_groups(ep)

    for numerics in (sorted(signals.numerics), sorted(signals.numerics, reverse=True)):
        other: Any = rerun_replay._other_cell(replace(signals, numerics=numerics), set())
        (group,) = other.contents
        assert [view.name for view in group.contents] == ['a', 'b.level', 'c.load']
        assert [view.name for view in group.contents[0].contents] == ['a.level', 'a.speed']


def test_with_unnamed_signals_off_only_the_charts_show(tmp_path):
    ep = _episode(tmp_path / 'ep', {keys.GRIP: 1, keys.TARGET_GRIP: 1, _DELIVERED: 1, 'wide': 33})

    assert [view.name for view in _bottom_row(ep, _layout(_GRIP, show_unnamed_signals=False))] == ['Grip']


def test_a_chart_plots_a_text_signal_by_the_index_of_its_value_and_shows_the_legend_that_names_each_value(tmp_path):
    ep = _text_episode(tmp_path / 'ep', {STATE_SIGNAL: _STATES})

    (view,) = _bottom_row(ep, _layout({'Progress': [STATE_SIGNAL]}, show_unnamed_signals=False))

    assert view.contents == [f'/signals/{STATE_SIGNAL}/**']
    assert _line_names(view) == {f'/signals/{STATE_SIGNAL}': [f'{STATE_SIGNAL}: {_STATE_LEGEND}']}
    assert _legend_visible(view)


def test_a_dict_names_a_text_line_by_its_key_and_keeps_the_names_of_its_values(tmp_path):
    ep = _text_episode(tmp_path / 'ep', {STATE_SIGNAL: _STATES})

    (view,) = _bottom_row(ep, _layout({'Progress': {'State': STATE_SIGNAL}}, show_unnamed_signals=False))

    assert _line_names(view) == {f'/signals/{STATE_SIGNAL}': [f'State: {_STATE_LEGEND}']}


def test_the_text_log_of_a_charted_text_signal_follows_in_other(tmp_path):
    ep = _text_episode(tmp_path / 'ep', {STATE_SIGNAL: _STATES})

    chart, other = _bottom_row(ep, _layout({'Progress': [STATE_SIGNAL]}))

    (group,) = other.contents
    assert chart.name == 'Progress'
    assert [(type(view), view.name) for view in group.contents] == [(rrb.TextLogView, STATE_SIGNAL)]


def _default_column(ep: DiskEpisode) -> Any:
    return _root(_collect_signal_groups(ep), ep, None).contents[-1]


def _title(cell: Any) -> str:
    """The name on a cell: its group's, where it is a group of tabs."""
    named = next(iter(cell.contents)) if isinstance(cell, rrb.Tabs) else cell
    return str(named.name)


def test_the_default_puts_the_views_in_one_grid_and_the_arm_charts_in_a_column_on_its_right(tmp_path):
    widths = {keys.EE_POSE: 7, keys.JOINTS: 7, keys.GRIP: 1, keys.TARGET_GRIP: 1, keys.TARGET_EE_POSE: 7}
    ep = _episode(tmp_path / 'ep', widths, {eval_keys.POSE_SIGNALS: [keys.EE_POSE]})
    signals = replace(_collect_signal_groups(ep), videos=['wrist'])

    root = _root(signals, ep, None)

    grid, column = root.contents
    assert isinstance(root, rrb.Horizontal)
    assert np.asarray(root.column_shares).tolist() == [3, 1]
    assert [(type(view), view.name) for view in grid.contents] == [
        (rrb.Spatial2DView, 'wrist'),
        (rrb.Spatial3DView, '3D Trajectory'),
    ]
    assert [_title(cell) for cell in column.contents] == ['Robot State', 'Grip', 'Robot Commands – End Effector']


def test_the_default_gives_each_arm_of_a_two_arm_robot_its_charts_as_a_tab(tmp_path):
    widths = {f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.JOINTS_SUFFIX}': 6 for arm in keys.BIMANUAL_ARMS}
    widths |= {keys.arm_channel(grip, arm): 1 for grip in (keys.GRIP, keys.TARGET_GRIP) for arm in keys.BIMANUAL_ARMS}
    ep = _episode(tmp_path / 'ep', {**widths, 'device.level': 1})

    column = _default_column(ep)

    arms, other = column.contents
    assert list(column.row_shares) == [2, 1]
    assert [arm.name for arm in arms.contents] == ['Left', 'Right']
    assert [[_title(cell) for cell in arm.contents] for arm in arms.contents] == [['Robot State', 'Grip']] * 2
    assert [arm.contents[1].contents for arm in arms.contents] == [
        [f'/signals/{keys.arm_channel(keys.TARGET_GRIP, arm)}/**', f'/signals/{keys.arm_channel(keys.GRIP, arm)}/**']
        for arm in keys.BIMANUAL_ARMS
    ]
    assert _title(other) == 'Other'


def test_an_arm_is_found_by_its_state_and_no_other_signal_makes_one():
    left, right = keys.BIMANUAL_ARMS
    names = [keys.JOINTS, f'{keys.arm_channel(keys.ROBOT_STATE, right)}{keys.EE_POSE_SUFFIX}', keys.ROBOT_STATUS]
    names += [
        f'{keys.arm_channel(keys.ROBOT_STATE, left)}{suffix}' for suffix in (keys.JOINT_VEL_SUFFIX, keys.STATUS_SUFFIX)
    ]
    names += [f'{keys.arm_channel(keys.ROBOT_COMMAND, "mid")}{keys.POSE_SUFFIX}', keys.arm_channel(keys.GRIP, 'wrist')]

    assert rerun_replay._recorded_arms(names) == [None, left, right]


def test_the_default_shows_the_signals_of_a_recording_with_no_arm_in_other(tmp_path):
    ep = _episode(tmp_path / 'ep', {'wide': _MAX_PLOTTED_WIDTH + 1, 'device.level': 1, 'device.speed': 1})

    (other,) = _default_column(ep).contents

    (group,) = other.contents
    assert group.name == 'Other'
    assert [view.name for view in group.contents] == ['device', 'Not plotted']


def test_the_default_charts_the_progress_marks_and_keeps_only_their_text_log_in_other(tmp_path):
    with DiskEpisodeWriter(tmp_path / 'ep') as writer:
        for i, state in enumerate(_STATES):
            writer.append(STATE_SIGNAL, state, Time(**{RECORDED_TIME: 1_000_000_000 * (i + 1)}))
            writer.append(_DELIVERED, float(i), Time(**{RECORDED_TIME: 1_000_000_000 * (i + 1)}))
            writer.append('device.level', float(i), Time(**{RECORDED_TIME: 1_000_000_000 * (i + 1)}))
    ep = DiskEpisode(tmp_path / 'ep')

    progress, other = _default_column(ep).contents

    assert progress.name == 'Progress'
    assert progress.contents == [f'/signals/{_DELIVERED}/**', f'/signals/{STATE_SIGNAL}/**']
    assert _line_names(progress) == {
        f'/signals/{_DELIVERED}': [_DELIVERED],
        f'/signals/{STATE_SIGNAL}': [f'{STATE_SIGNAL}: {_STATE_LEGEND}'],
    }
    assert [(type(view), view.name) for view in other.contents[0].contents] == [
        (rrb.TimeSeriesView, 'device.level'),
        (rrb.TextLogView, STATE_SIGNAL),
    ]


def test_the_progress_chart_plots_the_stage_and_count_marks_of_every_channel_and_leaves_the_rest_in_other(tmp_path):
    channels = (PROGRESS_CHANNEL, 'data_annotation', 'marks.model-v2', 'marks.agent-v1')
    with DiskEpisodeWriter(tmp_path / 'ep') as writer:
        for i, state in enumerate(_STATES):
            at = Time(**{RECORDED_TIME: 1_000_000_000 * (i + 1)})
            for channel in channels:
                writer.append(f'{channel}.state', state, at)
                writer.append(f'{channel}.delivered', float(i), at)
                writer.append(f'{channel}.fail', 'fail', at)
            writer.append('device.level', float(i), at)
            writer.append('state', state, at)
    ep = DiskEpisode(tmp_path / 'ep')

    progress, other = _default_column(ep).contents

    charted = sorted(f'{channel}.{mark}' for channel in channels for mark in ('state', 'delivered'))
    assert progress.name == 'Progress'
    assert progress.contents == [f'/signals/{mark}/**' for mark in charted]
    (group,) = other.contents
    assert {view.name for view in group.contents} >= {'device.level', 'state', *(f'{c}.fail' for c in channels)}


def _control_mode(arm: str | None, entry: str) -> str:
    return f'{keys.arm_channel(keys.ROBOT_COMMAND, arm)}{keys.CONTROL_MODE_SUFFIX}.{entry}'


def test_the_default_leaves_the_control_mode_of_each_arms_commands_out_of_other(tmp_path):
    modes = {_control_mode(None, 'impedance.kq'): 7, _control_mode(keys.LEFT_ARM, 'position_control'): 1}
    ep = _episode(tmp_path / 'ep', {**modes, 'device.level': 1})

    (other,) = _default_column(ep).contents

    assert [view.name for view in other.contents[0].contents] == ['device.level']


def test_a_chart_that_names_a_control_mode_plots_it(tmp_path):
    kq = _control_mode(None, 'impedance.kq')
    ep = _episode(tmp_path / 'ep', {kq: 7})

    (chart,) = _bottom_row(ep, _layout({'Stiffness': [kq]}))

    assert chart.contents == [f'/signals/{kq}/**']


def test_a_text_signal_holds_its_last_value_to_the_last_sample(rec, tmp_path, monkeypatch):
    sent: dict[str, list[int]] = {}
    monkeypatch.setattr(
        rerun_replay.rr,
        'send_columns',
        lambda path, indexes, columns, **kwargs: sent.__setitem__(
            path, indexes[0].as_arrow_array().cast(pa.int64()).to_pylist()
        ),
    )
    monkeypatch.setattr(rerun_replay.rr, 'log', lambda *args, **kwargs: None)
    ep = _text_episode(tmp_path / 'ep', {STATE_SIGNAL: ['floating', 'reaching', 'reaching']})

    list(rerun_replay._log_text_signals(rec, ep, _collect_signal_groups(ep), _null_drainer(rec), _RAW_AXES))

    assert sent[f'/text/{STATE_SIGNAL}'] == [1_000_000_000, 2_000_000_000]
    assert sent[f'/signals/{STATE_SIGNAL}'] == [1_000_000_000, 2_000_000_000, 3_000_000_000]


def _timestamps_ns(hz: float, seconds: float) -> np.ndarray:
    step_ns = int(1e9 / hz)
    return np.arange(0, int(seconds * 1e9), step_ns, dtype='int64').astype('datetime64[ns]')


def _thinned(ts: np.ndarray, max_hz: float) -> np.ndarray:
    return ts[_decimation_indices(ts, max_hz)]


def test_a_signal_above_the_cap_is_thinned_to_it():
    thinned = _thinned(_timestamps_ns(hz=300, seconds=10), max_hz=30)

    seconds = (int(thinned[-1]) - int(thinned[0])) / 1e9
    assert 29 <= len(thinned) / seconds <= 31


def test_a_rate_that_is_not_a_whole_multiple_of_the_cap_thins_to_below_it():
    thinned = _thinned(_timestamps_ns(hz=100, seconds=9.99), max_hz=30)

    seconds = (int(thinned[-1]) - int(thinned[0])) / 1e9
    assert (len(thinned) - 1) / seconds <= 30


def test_a_burst_beside_a_gap_thins_to_the_cap():
    burst = _timestamps_ns(hz=100, seconds=1)
    ts = np.concatenate([burst, np.array([int(1.38e9)], dtype='int64').astype('datetime64[ns]')])

    thinned = _thinned(ts, max_hz=30)

    spacing_s = np.diff(thinned).astype('int64') / 1e9
    assert spacing_s.min() >= 1 / 30 * (1 - 1e-5)


def test_a_signal_recorded_at_the_cap_keeps_every_sample():
    ts = _timestamps_ns(hz=30, seconds=10)

    assert len(_thinned(ts, max_hz=30)) == len(ts)


def test_a_rate_cap_that_is_not_a_rate_is_refused():
    with pytest.raises(ValueError):
        _decimation_indices(_timestamps_ns(hz=100, seconds=1), max_hz=-30)


def test_a_signal_below_the_cap_keeps_every_sample():
    ts = _timestamps_ns(hz=10, seconds=10)

    assert len(_thinned(ts, max_hz=30)) == len(ts)
    assert len(_thinned(ts, max_hz=0)) == len(ts)
    assert len(_decimation_indices(ts[:1], max_hz=30)) == 1
    assert len(_decimation_indices(np.array([], dtype='datetime64[ns]'), max_hz=30)) == 0


def test_every_encoded_frame_keeps_its_own_episode_time(rec, monkeypatch):
    times = [i * 33_000_000 for i in range(12)]
    frames = [np.full((64, 64, 3), i * 20 % 256, dtype=np.uint8) for i in range(12)]
    logged = []

    def send_columns(path, indexes, columns, recording=None):
        logged.append({index.timeline_name(): index.as_arrow_array().cast(pa.int64()).to_pylist() for index in indexes})

    monkeypatch.setattr(rerun_replay.rr, 'send_columns', send_columns)
    monkeypatch.setattr(rerun_replay.rr, 'log', lambda *args, **kwargs: None)
    signal = DummySignal(list(zip(times, range(12), strict=True)), frames, timelines=(RECORDED_TIME, 'tick'))
    rerun_replay._encode_frames_as_video(rec, '/video', signal, _timestamp_columns(signal, _RAW_AXES), 640, max_hz=0)
    other = DummySignal([7], frames[:1], timelines=('device',))
    rerun_replay._encode_frames_as_video(rec, '/other', other, _timestamp_columns(other, _RAW_AXES), 640, max_hz=0)

    assert logged == [{RECORDED_TIME: [ts], 'tick': [i]} for i, ts in enumerate(times)] + [{'device': [7]}]


def test_frames_past_the_rate_cap_are_left_out_of_the_encoding(rec, monkeypatch):
    times = [i * 10_000_000 for i in range(12)]
    frames = [np.full((64, 64, 3), i * 20 % 256, dtype=np.uint8) for i in range(12)]
    logged: list[int] = []
    monkeypatch.setattr(
        rerun_replay.rr,
        'send_columns',
        lambda path, indexes, columns, **kwargs: logged.extend(
            indexes[0].as_arrow_array().cast(pa.int64()).to_pylist()
        ),
    )
    monkeypatch.setattr(rerun_replay.rr, 'log', lambda *args, **kwargs: None)

    signal = DummySignal(times, frames)
    rerun_replay._encode_frames_as_video(rec, '/video', signal, _timestamp_columns(signal, _RAW_AXES), 640, max_hz=30)

    kept = _decimation_indices(np.asarray(times, dtype='datetime64[ns]'), max_hz=30)
    assert 1 < len(kept) < len(times)
    assert logged == [times[index] for index in kept]


def _write_mp4(path: Path, width: int, height: int, frames: int) -> Path:
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('libx264', rate=30)
        stream.width, stream.height, stream.pix_fmt = width, height, 'yuv420p'
        for i in range(frames):
            picture = np.full((height, width, 3), i * 8 % 256, dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format='rgb24')))
        container.mux(stream.encode())
    return path


def _frame_times(data: bytes) -> list[float]:
    with av.open(io.BytesIO(data), 'r') as container:
        stream = container.streams.video[0]
        time_base = stream.time_base
        assert time_base is not None
        return [float(frame.pts * time_base) for frame in container.decode(stream) if frame.pts is not None]


def test_a_frame_size_within_the_cap_is_left_alone():
    assert _size_capped_to(320, 240, 640) == (320, 240)
    assert _size_capped_to(640, 480, 640) == (640, 480)


def test_an_odd_frame_side_within_the_cap_is_still_evened():
    assert _size_capped_to(301, 240, 640) == (300, 240)
    assert _size_capped_to(320, 241, 640) == (320, 240)


def test_a_frame_size_above_the_cap_fits_it_on_even_sides():
    assert _size_capped_to(1280, 720, 640) == (640, 360)
    assert _size_capped_to(720, 1280, 640) == (360, 640)
    assert _size_capped_to(1000, 999, 640) == (640, 638)


def test_a_cap_an_encoder_cannot_carry_is_refused():
    assert _size_capped_to(1280, 720, 2) == (2, 2)
    for cap in (1, 0, -640):
        with pytest.raises(ValueError):
            _size_capped_to(1280, 720, cap)


def test_a_video_within_the_cap_is_embedded_as_recorded(tmp_path):
    src = _write_mp4(tmp_path / 'small.mp4', width=320, height=240, frames=12)

    assert _mp4_reduced_to(src, max_resolution=640) == src.read_bytes()


def test_a_larger_video_is_re_encoded_frame_for_frame(tmp_path):
    src = _write_mp4(tmp_path / 'big.mp4', width=1280, height=720, frames=12)

    downscaled = _mp4_reduced_to(src, max_resolution=640)

    with av.open(io.BytesIO(downscaled), 'r') as container:
        stream = container.streams.video[0]
        assert (stream.codec_context.width, stream.codec_context.height) == (640, 360)
    assert len(downscaled) < len(src.read_bytes())
    assert _frame_times(downscaled) == pytest.approx(_frame_times(src.read_bytes()), abs=1e-4)


# Steps of 30 ms and 36.7 ms average 30 Hz, and every other step is shorter than a 30 Hz cap allows.
_JITTERY_30HZ_NS = np.cumsum([0] + [30_000_000 if i % 2 else 36_666_667 for i in range(29)])


def _jittery_episode(root: Path) -> DiskEpisode:
    with LocalDatasetWriter(root) as ds, ds.new_episode() as writer:
        for i, ts_ns in enumerate(_JITTERY_30HZ_NS):
            ts = Time(**{RECEIVED_WORLD: int(ts_ns)})
            writer.append('camera', np.full((48, 64, 3), i * 8, dtype=np.uint8), ts)
            writer.append('value', float(i), ts)
    return typing.cast(DiskEpisode, LocalDataset(root)[0])


def _logged_video(rec: rerun_replay.rr.RecordingStream, monkeypatch, ep: DiskEpisode) -> tuple[bytes, list[int]]:
    """The camera's embedded mp4, and the times its frame references are sent at."""
    embedded: list[bytes] = []
    asset_video = rerun_replay.rr.AssetVideo

    def keep_contents(*, contents, media_type):
        embedded.append(contents)
        return asset_video(contents=contents, media_type=media_type)

    monkeypatch.setattr(rerun_replay.rr, 'AssetVideo', keep_contents)
    sent = _capture_indexes(monkeypatch)
    signals = _collect_signal_groups(ep)
    list(rerun_replay._log_video_signals(rec, ep, signals, _null_drainer(rec), 640, 30, _RAW_AXES))
    return embedded[0], sent['camera'][RECEIVED_WORLD]


def test_a_stored_video_on_a_jittery_timeline_keeps_every_frame(rec, tmp_path, monkeypatch):
    ep = _jittery_episode(tmp_path / 'ds')

    mp4, times = _logged_video(rec, monkeypatch, ep)

    assert times == _JITTERY_30HZ_NS.tolist()
    assert len(_frame_times(mp4)) == len(_JITTERY_30HZ_NS)


def test_a_stored_video_that_fits_the_cap_is_embedded_byte_for_byte(rec, tmp_path, monkeypatch):
    ep = _jittery_episode(tmp_path / 'ds')

    mp4, _ = _logged_video(rec, monkeypatch, ep)

    assert mp4 == typing.cast(VideoSignal, ep.signals['camera']).video_path.read_bytes()


def test_a_numeric_signal_on_the_same_jittery_timeline_is_still_thinned(rec, tmp_path, monkeypatch):
    ep = _jittery_episode(tmp_path / 'ds')
    sent = _capture_indexes(monkeypatch)

    list(rerun_replay._log_numeric_signals(rec, ep, _collect_signal_groups(ep), _null_drainer(rec), 30, _RAW_AXES))

    kept = _decimation_indices(_JITTERY_30HZ_NS.astype('datetime64[ns]'), max_hz=30)
    assert 1 < len(kept) < len(_JITTERY_30HZ_NS)
    assert sent['/signals/value'][RECEIVED_WORLD] == _JITTERY_30HZ_NS[kept].tolist()


def test_the_replay_opens_on_a_clock_that_a_signal_with_samples_carries():
    episode = EpisodeContainer({
        'marks': DummySignal([], [], timelines=(RECEIVED_WORLD,)),  # the preferred clock
        'value': DummySignal([0, 2_000_000_000], [1, 2], timelines=(RECORDED_TIME,)),
    })

    assert rerun_replay._opening_timeline(episode, None) == RECORDED_TIME


def test_the_replay_opens_on_the_preferred_clock_where_it_has_samples():
    episode = EpisodeContainer({
        'marks': DummySignal([], [], timelines=(RECORDED_TIME,)),
        'value': DummySignal([0, 2_000_000_000], [1, 2], timelines=(RECEIVED_WORLD,)),
    })

    assert rerun_replay._opening_timeline(episode, None) == RECEIVED_WORLD


_PLAN = f'{policy_keys.LOG_PREFIX}{policy_keys.PlanLog.NAME}'
_PLAN_START = f'{_PLAN}.{policy_keys.PlanLog.START_NS}'
_JOINTS_CHUNK = f'{_PLAN}.{policy_keys.PlanLog.CHUNK}.{keys.TARGET_JOINTS}'
_ACTION_FPS = f'{policy_keys.POLICY_META}.{policy_keys.ACTION_FPS}'
_ACTION_HORIZON = f'{policy_keys.POLICY_META}.{policy_keys.ACTION_HORIZON_SEC}'
_SECOND = 1_000_000_000


def _planned_dataset(root: Path, static: dict[str, Any]) -> LocalDataset:
    """Joint commands from 1 s, and two chunks of 3 steps of 2 joints: the first one played from 1.1 s and the
    second one from 1.4 s. A chunk that a replan made old, at 1.2 s, has no start."""

    def at(ns: int) -> Time:
        return Time(**{HARNESS_WORLD: ns, EMITTED_WORLD: ns, HARNESS_WALL: ns + 7})

    with LocalDatasetWriter(root) as ds, ds.new_episode() as writer:
        for i in range(8):
            writer.append(keys.TARGET_JOINTS, np.array([i, -i], dtype=float), at(_SECOND + i * _SECOND // 10))
        first = np.array([[1, 2], [3, 4], [np.nan, np.nan]])  # a chunk of 2 steps, padded to the first one's 3
        old = np.full((3, 2), 9.0)
        second = np.array([[5, 6], [7, 8], [9, 10]], dtype=float)
        writer.append(_PLAN_START, int(1.1 * _SECOND), at(_SECOND))
        writer.append(_JOINTS_CHUNK, first.ravel(), at(_SECOND))
        writer.append(_JOINTS_CHUNK, old.ravel(), at(int(1.2 * _SECOND)))
        writer.append(_PLAN_START, int(1.4 * _SECOND), at(int(1.3 * _SECOND)))
        writer.append(_JOINTS_CHUNK, second.ravel(), at(int(1.3 * _SECOND)))
        for name, value in static.items():
            writer.set_static(name, value)
    return LocalDataset(root)


def _capture_scalars(monkeypatch) -> dict[str, dict[str, list[Any]]]:
    """The coordinates and the values that the replay sends to each entity, by timeline and under `values`."""
    sent: dict[str, dict[str, list[Any]]] = {}
    send = rerun_replay.rr.send_columns

    def send_columns(path, indexes, columns, recording=None):
        coordinates = {index.timeline_name(): index.as_arrow_array().cast(pa.int64()).to_pylist() for index in indexes}
        values = [value for column in columns for value in pa.array(column.as_arrow_array()).flatten().to_pylist()]
        sent[path] = coordinates | {'values': values}
        send(path, indexes=indexes, columns=columns, recording=recording)

    monkeypatch.setattr(rerun_replay.rr, 'send_columns', send_columns)
    return sent


def test_each_played_chunk_is_drawn_over_its_command_at_the_time_of_each_step(tmp_path, monkeypatch):
    sent = _capture_scalars(monkeypatch)

    b''.join(stream_episode_rrd(_planned_dataset(tmp_path / 'ds', {_ACTION_FPS: 10.0}), 0))

    # Each world clock counts from the first command at 1 s; a step is due each 0.1 s from the start of its chunk.
    due = [int(t * _SECOND) for t in (0.1, 0.2, 0.4, 0.5, 0.6)]
    on_world_clocks = {HARNESS_WORLD: due, EMITTED_WORLD: due}
    assert sent[f'/signals/{keys.TARGET_JOINTS}/chunk/0'] == on_world_clocks | {'values': [1, 3, 5, 7, 9]}
    assert sent[f'/signals/{keys.TARGET_JOINTS}/chunk/1'] == on_world_clocks | {'values': [2, 4, 6, 8, 10]}


def test_a_chunk_drawn_over_its_command_is_not_named_as_a_signal_left_out_of_the_plots(tmp_path):
    ep = _planned_dataset(tmp_path / 'ds', {_ACTION_FPS: 10.0})[0]

    signals = _collect_signal_groups(ep)

    assert _JOINTS_CHUNK not in signals.plotted_lines
    assert _JOINTS_CHUNK not in signals.unplotted


def test_a_chunk_longer_than_the_horizon_of_the_policy_shows_only_the_steps_before_the_horizon(tmp_path, monkeypatch):
    sent = _capture_scalars(monkeypatch)
    at = Time(**{HARNESS_WORLD: _SECOND, EMITTED_WORLD: _SECOND, HARNESS_WALL: _SECOND})
    chunk = np.stack([np.arange(100.0), -np.arange(100.0)], axis=1)
    with LocalDatasetWriter(tmp_path / 'ds') as ds, ds.new_episode() as writer:
        writer.append(keys.TARGET_JOINTS, np.zeros(2), at)
        writer.append(_PLAN_START, _SECOND, at)
        writer.append(_JOINTS_CHUNK, chunk.ravel(), at)
        writer.set_static(_ACTION_FPS, 15.0)
        writer.set_static(_ACTION_HORIZON, 1.0)

    b''.join(stream_episode_rrd(LocalDataset(tmp_path / 'ds'), 0))

    # At 15 fps, the first 15 of the 100 steps are due before the horizon of 1 s.
    due = [round(i * _SECOND / 15) for i in range(15)]
    on_world_clocks = {HARNESS_WORLD: due, EMITTED_WORLD: due}
    assert sent[f'/signals/{keys.TARGET_JOINTS}/chunk/0'] == on_world_clocks | {'values': list(range(15))}


def test_a_chunk_is_not_drawn_where_the_episode_states_no_action_rate(tmp_path, monkeypatch):
    sent = _capture_scalars(monkeypatch)

    b''.join(stream_episode_rrd(_planned_dataset(tmp_path / 'ds', {}), 0))

    assert not [path for path in sent if '/chunk' in path]


def test_a_chunk_of_a_command_that_the_episode_does_not_plot_is_plotted_as_a_signal_of_its_own(tmp_path):
    grip_chunk = f'{_PLAN}.{policy_keys.PlanLog.CHUNK}.{keys.TARGET_GRIP}'
    at = Time(**{HARNESS_WORLD: _SECOND, EMITTED_WORLD: _SECOND, HARNESS_WALL: _SECOND})
    with LocalDatasetWriter(tmp_path / 'ds') as ds, ds.new_episode() as writer:
        writer.append(_PLAN_START, _SECOND, at)
        writer.append(grip_chunk, np.array([0.0, 0.5, 1.0]), at)
        writer.set_static(_ACTION_FPS, 10.0)

    signals = _collect_signal_groups(LocalDataset(tmp_path / 'ds')[0])

    assert signals.plotted[grip_chunk] == 3
    assert not signals.chunks
