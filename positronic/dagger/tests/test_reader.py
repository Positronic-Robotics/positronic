import re
from pathlib import Path

import numpy as np
import pytest
from eval_vocabulary.timeline import recording_timeline

from pimm import Time
from positronic import keys
from positronic.dagger import DAGGER_ROUND, RECORD_UID, write_training_data
from positronic.dagger.reader import DaggerDataset, teleoperator_runs
from positronic.dagger.tests.records import (
    ARM,
    GRIP,
    GROUND_TRUTH,
    LICENSED,
    OBSERVATIONS,
    PERIOD_NS,
    POLICY,
    RULE,
    SOURCE,
    STATE,
    TELEOPERATOR,
    step_numbers,
    values,
    write_record,
)
from positronic.dataset import transforms
from positronic.dataset.episode import META_UID
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.drivers.recording import HARNESS_STEP, HARNESS_WORLD
from positronic.policy.control import NO_SOURCE, Event
from positronic.policy.keys import LICENSE, POLICY_META

TASK = keys.TASK


def test_a_record_that_the_teleoperator_drives_from_the_start_is_one_episode_of_each_observation_and_command(tmp_path):
    record = write_record(tmp_path, [TELEOPERATOR] * 3)

    [episode] = teleoperator_runs(record, OBSERVATIONS, [ARM])

    assert values(episode[STATE]) == [0.0, 1.0, 2.0]
    assert values(episode[ARM]) == [10.0, 11.0, 12.0]
    assert step_numbers(episode[STATE]) == step_numbers(episode[ARM]) == [0, 1, 2]
    assert episode[TASK] == 'lift the cube'
    assert SOURCE not in episode
    assert not set(GROUND_TRUTH) & set(episode)
    assert episode[RECORD_UID] == record.meta[META_UID]
    assert META_UID not in episode.meta


def test_two_teleoperator_runs_split_by_policy_steps_are_two_episodes(tmp_path):
    record = write_record(tmp_path, [TELEOPERATOR, TELEOPERATOR, POLICY, POLICY, TELEOPERATOR])

    first, second = teleoperator_runs(record, OBSERVATIONS, [ARM])

    assert values(first[ARM]) == [10.0, 11.0]
    assert step_numbers(first[ARM]) == [0, 1]
    assert values(second[STATE]) == [4.0]
    assert values(second[ARM]) == [14.0]
    assert step_numbers(second[ARM]) == [4]


def test_the_steps_that_the_rig_holds_after_a_takeover_are_in_no_episode(tmp_path):
    record = write_record(tmp_path, [POLICY, NO_SOURCE, TELEOPERATOR, TELEOPERATOR])

    [episode] = teleoperator_runs(record, OBSERVATIONS, [ARM])

    assert values(episode[ARM]) == [12.0, 13.0]
    assert step_numbers(episode[ARM]) == [2, 3]


def test_the_readme_example_gives_the_steps_of_the_manager_and_the_hold_events_of_a_record(tmp_path):
    hold = Event(kind='hold', source=TELEOPERATOR, cause='it has no command yet')
    record = write_record(tmp_path, [POLICY, NO_SOURCE, TELEOPERATOR, TELEOPERATOR, POLICY], events={1: hold})
    readme = (Path(__file__).parents[1] / 'README.md').read_text()
    (example,) = [block for block in re.findall(r'```python\n(.*?)```', readme, re.S) if 'step_events' in block]

    names = {'record': record}
    exec(example, names)

    assert names['manager_steps'] == [2, 3]
    assert names['holds'] == [(1, TELEOPERATOR, 'it has no command yet')]


def test_a_record_whose_source_misses_a_step_fails_the_read(tmp_path):
    with LocalDatasetWriter(tmp_path) as dataset, dataset.new_episode() as episode:
        for step in (0, 2):
            episode.append(SOURCE, str(TELEOPERATOR), Time(**{HARNESS_WORLD: step, HARNESS_STEP: step}))

    with pytest.raises(ValueError, match=f'{SOURCE} has not one sample at {HARNESS_STEP}=1'):
        teleoperator_runs(LocalDataset(tmp_path)[-1], OBSERVATIONS, [ARM])


def test_a_teleoperator_run_splits_at_a_new_instruction_and_each_episode_has_the_instruction_of_its_steps(tmp_path):
    goals = {0: 'lift the cube', 2: 'place the cube'}
    record = write_record(tmp_path, [TELEOPERATOR] * 4, instructions=goals)

    first, second = teleoperator_runs(record, OBSERVATIONS, [ARM])

    assert (first[TASK], values(first[ARM])) == ('lift the cube', [10.0, 11.0])
    assert (second[TASK], values(second[ARM])) == ('place the cube', [12.0, 13.0])


def test_a_teleoperator_run_with_no_instruction_has_no_task_also_when_the_record_has_one(tmp_path):
    record = write_record(tmp_path, [TELEOPERATOR] * 2, static={**LICENSED, TASK: 'lift the cube'}, instructions={})

    [episode] = teleoperator_runs(record, OBSERVATIONS, [ARM])

    assert TASK not in episode


@pytest.mark.parametrize('labels', [[ARM, GRIP], [GRIP]])
@pytest.mark.parametrize('missing_at', [1, 2])
def test_a_label_with_no_sample_at_a_step_of_a_run_fails_the_read(tmp_path, labels, missing_at):
    record = write_record(tmp_path, [TELEOPERATOR] * 3, grip_missing_at=missing_at)

    with pytest.raises(ValueError, match=f"label '{GRIP}' has no sample at the step {HARNESS_STEP}={missing_at}"):
        teleoperator_runs(record, OBSERVATIONS, labels)


@pytest.mark.parametrize('labels', [[ARM, GRIP], [GRIP, ARM]])
def test_a_record_of_a_rig_where_the_samples_of_a_step_have_different_times_gives_the_samples_of_each_step(
    tmp_path, labels
):
    record = write_record(tmp_path, [POLICY, TELEOPERATOR, TELEOPERATOR], rig=True)

    [episode] = teleoperator_runs(record, OBSERVATIONS, labels)

    assert values(episode[ARM]) == [11.0, 12.0]
    assert list(episode[GRIP].values()) == [1.0, 2.0]
    assert values(episode[STATE]) == [1.0, 2.0]
    # Each signal has the time of the grip, the last sample of each step.
    for name in (ARM, GRIP, STATE):
        assert step_numbers(episode[name]) == [1, 2], name
        assert list(episode[name].timestamps(HARNESS_WORLD)) == [2 * PERIOD_NS + 2_000, 3 * PERIOD_NS + 2_000], name


# With the grip as the only label, the last step sends no label.
@pytest.mark.parametrize(('labels', 'grip_missing_at'), [([ARM], None), ([GRIP], 3)])
def test_a_record_with_two_steps_at_one_time_gives_the_samples_of_each_step(tmp_path, labels, grip_missing_at):
    steps = [POLICY, TELEOPERATOR, TELEOPERATOR, POLICY]
    record = write_record(tmp_path, steps, repeated_at=2, grip_missing_at=grip_missing_at)

    [episode] = teleoperator_runs(record, OBSERVATIONS, labels)

    assert values(episode[STATE]) == [1.0, 2.0]
    assert step_numbers(episode[labels[0]]) == step_numbers(episode[STATE]) == [1, 2]
    assert list(episode[labels[0]].timestamps(HARNESS_WORLD)) == [2 * PERIOD_NS, 2 * PERIOD_NS]
    if labels == [ARM]:
        assert values(episode[ARM]) == [11.0, 12.0]
    else:
        assert list(episode[GRIP].values()) == [1.0, 2.0]


def test_a_codec_reads_a_training_episode_on_harness_world_and_keeps_the_last_of_two_steps_at_one_time(tmp_path):
    record = write_record(tmp_path, [POLICY, TELEOPERATOR, TELEOPERATOR, POLICY], repeated_at=2)
    [episode] = teleoperator_runs(record, OBSERVATIONS, [ARM, GRIP])

    signals = [episode[ARM], episode[GRIP], episode[STATE]]
    timeline = recording_timeline({name for signal in signals for name in signal.timelines})
    encoded = transforms.concat(*signals, timelines=(timeline,))

    assert timeline == HARNESS_WORLD
    assert [value.tolist() for value in encoded.values()] == [[12.0, 2.0, 2.0]]
    assert list(encoded.timestamps(HARNESS_WORLD)) == [2 * PERIOD_NS]


def test_a_record_with_no_step_numbers_fails_the_read(tmp_path):
    with LocalDatasetWriter(tmp_path) as dataset, dataset.new_episode() as episode:
        episode.append(SOURCE, str(TELEOPERATOR), Time(**{HARNESS_WORLD: PERIOD_NS}))
        episode.append(ARM, np.array([10.0]), Time(**{HARNESS_WORLD: PERIOD_NS}))

    before = 'a harness wrote it before it numbered the steps'
    with pytest.raises(ValueError, match=f'no step numbers on {HARNESS_STEP}: {before}'):
        teleoperator_runs(LocalDataset(tmp_path)[-1], OBSERVATIONS, [ARM])


def test_a_record_where_the_teleoperator_drives_no_step_has_no_episode(tmp_path):
    records = tmp_path / 'records'
    write_record(records, [])
    # The first label is a channel that only the teleoperator sends, so a record with no teleoperator step has none.
    write_record(records, [POLICY, POLICY])

    assert [teleoperator_runs(record, OBSERVATIONS, [f'{ARM}.pose']) for record in LocalDataset(records)] == [[], []]


def test_the_dagger_dataset_holds_the_runs_of_each_record_and_writes_as_a_positronic_dataset(tmp_path):
    records = tmp_path / 'records'
    write_record(records, [TELEOPERATOR, POLICY, TELEOPERATOR])
    write_record(records, [POLICY, TELEOPERATOR, TELEOPERATOR])
    write_record(records, [TELEOPERATOR, TELEOPERATOR])
    data = DaggerDataset(LocalDataset(records), OBSERVATIONS, [ARM], RULE)

    assert [values(episode[ARM]) for episode in data] == [[10.0], [12.0], [11.0, 12.0], [10.0, 11.0]]
    write_training_data([data], tmp_path / 'training')
    for episode, written in zip(data, LocalDataset(tmp_path / 'training'), strict=True):
        assert set(written) == {*episode, DAGGER_ROUND}
        for name, signal in episode.signals.items():
            for timeline in (HARNESS_STEP, HARNESS_WORLD):
                assert list(written[name].timestamps(timeline)) == list(signal.timestamps(timeline))
            np.testing.assert_array_equal(written[name].values(), signal.values())


def test_the_dagger_dataset_skips_each_record_that_the_license_rule_drops_and_counts_it(tmp_path):
    records = tmp_path / 'records'
    write_record(records, [POLICY, TELEOPERATOR])
    write_record(
        records,
        [POLICY, TELEOPERATOR, TELEOPERATOR],
        static={**LICENSED, f'{POLICY_META}.{POLICY}.{LICENSE}': 'gpl-3.0'},
    )
    write_record(records, [TELEOPERATOR] * 3, static={})
    write_record(records, [TELEOPERATOR, TELEOPERATOR])

    data = DaggerDataset(LocalDataset(records), OBSERVATIONS, [ARM], RULE)

    assert [values(episode[ARM]) for episode in data] == [[11.0], [10.0, 11.0]]
    assert data.dropped_records == 2
