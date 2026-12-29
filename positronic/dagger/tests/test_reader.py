import weakref
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pos3
import pytest
from positronic_model_server.keys import EFFECTIVE_PARAMS

from positronic import keys
from positronic.dagger import RECORD_UID, DaggerDataset
from positronic.dataset import Time
from positronic.dataset.episode import META_UID
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.dataset.utilities.migrate_remote import migrate_dataset
from positronic.drivers.recording import HARNESS_STEP, HARNESS_WALL, HARNESS_WORLD, REQUESTED_JOINTS
from positronic.eval import keys as eval_keys
from positronic.policy import PolicyEnd
from positronic.policy.control import CONTROL_END, CONTROL_SOURCE, MIX, NO_SOURCE
from positronic.policy.dagger import BASE, MANAGER, Dagger
from positronic.policy.keys import LICENSE, LOG_PREFIX, OUTPUT_PREFIX, POLICY_META, SERVER, TYPE
from positronic.teleop import protocol
from positronic.utils import flatten_dict

SOURCE = f'{OUTPUT_PREFIX}{CONTROL_SOURCE}'
MODEL = f'{POLICY_META}.{BASE}.{SERVER}.{LICENSE}'
OPERATOR = f'{POLICY_META}.{MANAGER}.{SERVER}.{LICENSE}'
TAKEOVER = f'{POLICY_META}.{MANAGER}.{SERVER}.{EFFECTIVE_PARAMS}.{protocol.TAKEOVER}'
TERMS = {'model-terms', 'operator-terms'}
FINISHED = {
    f'{POLICY_META}.{TYPE}': Dagger.TYPE,
    TAKEOVER: protocol.SessionParams(takeover=True).to_json()[protocol.TAKEOVER],
    MODEL: 'model-terms',
    OPERATOR: 'operator-terms',
    eval_keys.TERMINATED: True,
    eval_keys.ENDED_BY: eval_keys.EndedBy.OPERATOR,
}
LABELS = [keys.TARGET_EE_POSE, keys.TARGET_GRIP]
TRUTH = f'{keys.ROBOT_STATE}.truth'
HELD = f'{OUTPUT_PREFIX}{MANAGER}.{protocol.HOLD}'
HOLD_STATE = f'{LOG_PREFIX}{MANAGER}.{protocol.HOLD}'


def write_record(
    root: Path,
    sources: Sequence[str],
    *,
    static: Mapping[str, Any] = FINISHED,
    instructions: Mapping[int, str] | None = None,
    camera_steps: Collection[int] = (),
    skip_grip: int | None = None,
    repeat_at: int | None = None,
    held: Collection[int] = (),
    hold_state: Mapping[int, bool] | None = None,
) -> str:
    instructions = {0: 'lift'} if instructions is None else instructions
    with LocalDatasetWriter(root) as writer, writer.new_episode() as episode:
        for name, value in static.items():
            episode.set_static(name, value)
        if instructions:
            episode.set_static(keys.TASK, instructions[max(instructions)])
        for i, source in enumerate(sources):
            ns = 100 * (i - 1 if i == repeat_at else i)
            observed = Time(**{HARNESS_STEP: i, HARNESS_WORLD: ns, HARNESS_WALL: 1000 + i})
            if i in instructions:
                episode.append(eval_keys.INSTRUCTION, instructions[i], observed)
            if i in camera_steps:
                episode.append(keys.WRIST_IMAGE, np.full((32, 32, 3), 40 * i, dtype=np.uint8), observed)
            episode.append(keys.JOINTS, np.array([float(i)]), observed)
            episode.append(TRUTH, float(i), observed)
            episode.append(f'{keys.JOINTS}.truth', float(i), observed)
            episode.append(SOURCE, source, observed)
            if i in held:
                episode.append(HELD, True, observed)
            if hold_state is not None and i in hold_state:
                episode.append(HOLD_STATE, hold_state[i], observed)
            episode.append(keys.TARGET_EE_POSE, np.array([10.0 + i]), Time(**{HARNESS_STEP: i, HARNESS_WORLD: ns + 1}))
            if i != skip_grip:
                episode.append(keys.TARGET_GRIP, i / 10, Time(**{HARNESS_STEP: i, HARNESS_WORLD: ns + 2}))
    return episode.meta[META_UID]


def test_one_episode_per_instruction_and_run_of_manager_steps(tmp_path):
    uid = write_record(
        tmp_path,
        [BASE, MANAGER, MANAGER, MANAGER, NO_SOURCE, MANAGER, BASE, MANAGER],
        instructions={0: 'lift', 2: 'lift', 3: 'place'},
    )
    second = write_record(tmp_path, [MANAGER], static={name: val for name, val in FINISHED.items() if name != MODEL})
    ds = DaggerDataset(LocalDataset(tmp_path), [keys.JOINTS], LABELS, TERMS)

    assert [ep[RECORD_UID] for ep in ds] == [uid, uid, uid, uid, second]
    assert [ep[keys.TASK] for ep in ds] == ['lift', 'place', 'place', 'place', 'lift']
    assert [list(ep[keys.JOINTS].timestamps(HARNESS_STEP)) for ep in ds] == [[1, 2], [3], [5], [7], [0]]
    assert [set(ep.signals) for ep in ds] == [{keys.JOINTS, *LABELS}] * 5
    assert all(META_UID not in ep.meta for ep in ds)
    assert list(ds[0][keys.TARGET_GRIP].values()) == [0.1, 0.2]
    np.testing.assert_array_equal(ds[0][keys.TARGET_EE_POSE].values(), [[11], [12]])


def test_a_hold_step_of_the_manager_is_no_correction_and_ends_its_run(tmp_path: Path):
    write_record(tmp_path, [BASE, MANAGER, MANAGER, MANAGER, MANAGER, BASE], held={1, 3})
    ds = DaggerDataset(LocalDataset(tmp_path), [keys.JOINTS], LABELS, TERMS)

    assert [list(ep[keys.JOINTS].timestamps(HARNESS_STEP)) for ep in ds] == [[2], [4]]


def test_a_hold_lasts_until_a_reply_resumes_the_correction(tmp_path: Path):
    write_record(tmp_path, [MANAGER] * 8, hold_state={1: True, 4: False, 6: True}, repeat_at=4)
    ds = DaggerDataset(LocalDataset(tmp_path), [keys.JOINTS], LABELS, TERMS)

    assert [list(ep[keys.JOINTS].timestamps(HARNESS_STEP)) for ep in ds] == [[0], [4, 5]]


def test_camera_and_labels_stay_on_their_steps_through_migration(tmp_path):
    records, output = tmp_path / 'records', tmp_path / 'training'
    uid = write_record(records, [BASE, MANAGER, MANAGER, MANAGER, BASE], camera_steps=(0, 2, 4), repeat_at=2)
    ds = DaggerDataset(LocalDataset(records), [keys.JOINTS, keys.WRIST_IMAGE], LABELS, TERMS)

    with pos3.mirror(show_progress=False):
        assert migrate_dataset(ds, str(output)) == 1

    [episode] = LocalDataset(output)
    assert episode[RECORD_UID] == uid != episode.meta[META_UID]
    for signal in episode.signals.values():
        assert list(signal.timestamps(HARNESS_STEP)) == [1, 2, 3]
        assert list(signal.timestamps(HARNESS_WORLD)) == [102, 102, 302]
    assert list(episode[keys.WRIST_IMAGE].timestamps(HARNESS_WALL)) == [1000, 1002, 1002]
    np.testing.assert_allclose([im.mean() for im in episode[keys.WRIST_IMAGE].values()], [0, 80, 80], atol=4)
    np.testing.assert_array_equal(episode[keys.JOINTS].values(), [[1], [2], [3]])
    assert list(episode[keys.TARGET_GRIP].values()) == [0.1, 0.2, 0.3]


def test_the_dataset_releases_the_camera_after_a_read(tmp_path):
    write_record(tmp_path, [MANAGER], camera_steps=(0,))
    ds = DaggerDataset(LocalDataset(tmp_path), [keys.WRIST_IMAGE], LABELS, TERMS)
    episode = ds[0]
    camera = weakref.ref(episode[keys.WRIST_IMAGE])
    del episode
    assert camera() is None


@pytest.mark.parametrize('sources', [[BASE, BASE], [NO_SOURCE], [BASE, NO_SOURCE, BASE], [MIX, MANAGER]])
def test_no_corrections_for_a_record_without_a_takeover_or_with_mixed_commands(tmp_path, sources):
    write_record(tmp_path, sources)
    assert not DaggerDataset(LocalDataset(tmp_path), [keys.JOINTS], LABELS, TERMS)


@pytest.mark.parametrize(
    'changes',
    [
        {TAKEOVER: None},
        {TAKEOVER: False},
        {TAKEOVER: 'true'},
        {f'{POLICY_META}.{TYPE}': 'blend'},
        {eval_keys.TERMINATED: None},
        {eval_keys.TERMINATED: False},
        {eval_keys.SUCCESS: False},
        {eval_keys.FAULT: 'overheat'},
        {eval_keys.ENDED_BY: None},
        {eval_keys.ENDED_BY: eval_keys.EndedBy.STATION},
        {eval_keys.ENDED_BY: eval_keys.EndedBy.POLICY},
        {eval_keys.POLICY_END: PolicyEnd.GIVE_UP},
        {f'{POLICY_META}.{CONTROL_END}.{MANAGER}': PolicyEnd.GIVE_UP},
        {MODEL: None},
        {MODEL: 'restricted'},
        {OPERATOR: None},
        {OPERATOR: 'none'},
        {OPERATOR: ['operator-terms']},
        {f'{POLICY_META}.{BASE}.{LICENSE}': 'restricted'},
        flatten_dict({POLICY_META: {BASE: {LICENSE: {'weights': 'restricted'}}}}),
        {f'{OPERATOR}.scope': 'restricted'},
    ],
)
def test_a_refused_record_contributes_no_correction(tmp_path, changes):
    static = {k: v for k, v in {**FINISHED, **changes}.items() if v is not None}
    write_record(tmp_path, [MANAGER, BASE], static=static)
    assert not DaggerDataset(LocalDataset(tmp_path), [keys.JOINTS], LABELS, TERMS)


@pytest.mark.parametrize('terms', [set(), 'operator-terms', {'none'}, {' '}])
def test_a_license_list_requires_explicit_terms(tmp_path, terms):
    with pytest.raises(ValueError, match='license'):
        DaggerDataset(LocalDataset(tmp_path), [keys.JOINTS], LABELS, terms)


@pytest.mark.parametrize(
    ('observations', 'options', 'match'),
    [
        ([keys.JOINTS], {'skip_grip': 1}, keys.TARGET_GRIP),
        ([keys.WRIST_IMAGE], {'camera_steps': (2,)}, keys.WRIST_IMAGE),
        ([keys.JOINTS], {'instructions': {2: 'place'}}, 'instruction'),
    ],
)
def test_a_missing_sample_cannot_take_a_label_or_frame_from_another_step(tmp_path, observations, options, match):
    write_record(tmp_path, [BASE, MANAGER, MANAGER], **options)
    with pytest.raises(ValueError, match=match):
        _ = DaggerDataset(LocalDataset(tmp_path), observations, LABELS, TERMS)[0]


@pytest.mark.parametrize('signal', [REQUESTED_JOINTS, keys.arm_signal(REQUESTED_JOINTS, 'left')])
def test_the_reader_refuses_a_joint_report_as_an_observation_or_a_label(tmp_path: Path, signal: str) -> None:
    write_record(tmp_path, [BASE, MANAGER])
    records = LocalDataset(tmp_path)
    with pytest.raises(ValueError, match=signal):
        DaggerDataset(records, [keys.JOINTS, signal], LABELS, TERMS)
    with pytest.raises(ValueError, match=signal):
        DaggerDataset(records, [keys.JOINTS], [*LABELS, signal], TERMS)


def test_an_observation_name_does_not_include_child_signals(tmp_path):
    write_record(tmp_path, [MANAGER])
    with pytest.raises(KeyError, match=keys.ROBOT_STATE):
        _ = DaggerDataset(LocalDataset(tmp_path), [keys.ROBOT_STATE], LABELS, TERMS)[0]
