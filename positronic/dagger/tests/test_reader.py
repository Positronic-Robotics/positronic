import numpy as np
import pytest
from eval_vocabulary.timeline import recording_timeline

from pimm import Time
from positronic import keys
from positronic.dagger import DAGGER_ROUND, RECORD_UID, write_training_data
from positronic.dagger.license import RECORDED_CONTROL_SOURCE, SOURCE_META
from positronic.dagger.reader import RECORDED_SHADOW, DaggerDataset, teleoperator_runs
from positronic.dagger.takeover import Driver
from positronic.dagger.tests.records import (
    ARM,
    GRIP,
    GROUND_TRUTH,
    LICENSED,
    OBSERVATIONS,
    PERIOD_NS,
    RULE,
    SHADOW_ARM,
    STATE,
    policy_step,
    step_numbers,
    teleoperator_step,
    values,
    write_record,
)
from positronic.dataset import transforms
from positronic.dataset.episode import META_UID
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.drivers.recording import HARNESS_STEP, HARNESS_WORLD
from positronic.policy.keys import LICENSE

VLA = 'vla'
TASK = keys.TASK


def test_a_record_that_the_teleoperator_drives_from_the_start_is_one_episode_of_each_observation_and_command(tmp_path):
    record = write_record(tmp_path, [teleoperator_step(shadow=())] * 3)

    [run] = teleoperator_runs(record, OBSERVATIONS, [ARM])

    episode = run.episode
    assert values(episode[STATE]) == [0.0, 1.0, 2.0]
    assert values(episode[ARM]) == [10.0, 11.0, 12.0]
    assert step_numbers(episode[STATE]) == step_numbers(episode[ARM]) == [0, 1, 2]
    assert episode[TASK] == 'lift the cube'
    assert RECORDED_CONTROL_SOURCE not in episode
    assert not set(GROUND_TRUTH) & set(episode)
    assert episode[RECORD_UID] == record.meta[META_UID]
    assert META_UID not in episode.meta
    assert run.steps_without_shadow == {}


def test_two_teleoperator_runs_split_by_policy_steps_are_two_episodes_with_the_shadow_action_of_each_step(tmp_path):
    steps = [teleoperator_step(), teleoperator_step(), policy_step(), policy_step(), teleoperator_step()]
    record = write_record(tmp_path, steps)

    first, second = teleoperator_runs(record, OBSERVATIONS, [ARM])

    assert dict(DaggerDataset(LocalDataset(tmp_path), OBSERVATIONS, [ARM], RULE).steps_without_shadow) == {
        Driver.POLICY: 0
    }
    assert values(first.episode[ARM]) == [10.0, 11.0]
    assert values(first.episode[SHADOW_ARM]) == [20.0, 21.0]
    assert step_numbers(first.episode[SHADOW_ARM]) == [0, 1]
    assert values(second.episode[STATE]) == [4.0]
    assert values(second.episode[ARM]) == [14.0]
    assert values(second.episode[SHADOW_ARM]) == [24.0]
    assert first.steps_without_shadow == second.steps_without_shadow == {Driver.POLICY: 0}


def test_a_teleoperator_run_splits_at_a_new_instruction_and_each_episode_has_the_instruction_of_its_steps(tmp_path):
    goals = {0: 'lift the cube', 2: 'place the cube'}
    record = write_record(tmp_path, [teleoperator_step()] * 4, static={**LICENSED, TASK: goals[2]}, instructions=goals)

    first, second = teleoperator_runs(record, OBSERVATIONS, [ARM])

    assert (first.episode[TASK], values(first.episode[ARM])) == ('lift the cube', [10.0, 11.0])
    assert (second.episode[TASK], values(second.episode[ARM])) == ('place the cube', [12.0, 13.0])


def test_a_step_with_no_shadow_action_stays_with_no_shadow_action_and_counts(tmp_path):
    steps = [teleoperator_step(), teleoperator_step(shadow=()), teleoperator_step()]
    record = write_record(tmp_path, steps)

    [run] = teleoperator_runs(record, OBSERVATIONS, [ARM])

    assert values(run.episode[ARM]) == [10.0, 11.0, 12.0]
    assert step_numbers(run.episode[SHADOW_ARM]) == [0, 2]
    assert values(run.episode[SHADOW_ARM]) == [20.0, 22.0]
    assert run.steps_without_shadow == {Driver.POLICY: 1}


def test_a_run_whose_first_step_has_no_shadow_action_gets_no_shadow_action_of_the_steps_before(tmp_path):
    steps = [
        policy_step(),
        teleoperator_step(),
        teleoperator_step(shadow=()),
        policy_step(),
        teleoperator_step(shadow=()),
    ]
    record = write_record(tmp_path, steps)

    first, second = teleoperator_runs(record, OBSERVATIONS, [ARM])

    assert values(first.episode[SHADOW_ARM]) == [21.0]
    assert SHADOW_ARM not in second.episode
    assert first.steps_without_shadow == second.steps_without_shadow == {Driver.POLICY: 1}


def test_a_label_with_no_sample_at_a_step_of_a_run_fails_the_read(tmp_path):
    record = write_record(tmp_path, [teleoperator_step(shadow=())] * 3, grip_missing_at=1)

    with pytest.raises(ValueError, match=f"label '{GRIP}' has no sample at the step {HARNESS_STEP}=1"):
        teleoperator_runs(record, OBSERVATIONS, [ARM, GRIP])


@pytest.mark.parametrize('labels', [[ARM, GRIP], [GRIP, ARM]])
def test_a_record_of_a_rig_where_the_samples_of_a_step_have_different_times_gives_the_samples_of_each_step(
    tmp_path, labels
):
    record = write_record(tmp_path, [policy_step(), teleoperator_step(), teleoperator_step()], rig=True)

    [run] = teleoperator_runs(record, OBSERVATIONS, labels)

    episode = run.episode
    assert values(episode[ARM]) == [11.0, 12.0]
    assert list(episode[GRIP].values()) == [1.0, 2.0]
    assert values(episode[STATE]) == [1.0, 2.0]
    assert values(episode[SHADOW_ARM]) == [21.0, 22.0]
    # Each signal has the time of the grip, the last sample of each step.
    for name in (ARM, GRIP, STATE, SHADOW_ARM):
        assert step_numbers(episode[name]) == [1, 2], name
        assert list(episode[name].timestamps(HARNESS_WORLD)) == [2 * PERIOD_NS + 2_000, 3 * PERIOD_NS + 2_000], name


# With the grip as the only label, the last step sends no label, and only `control.source` has two samples at one time.
@pytest.mark.parametrize(('labels', 'grip_missing_at'), [([ARM], None), ([GRIP], 3)])
def test_a_record_with_two_steps_at_one_time_gives_the_samples_of_each_step(tmp_path, labels, grip_missing_at):
    steps = [policy_step(), teleoperator_step(), teleoperator_step(), policy_step()]
    record = write_record(tmp_path, steps, repeated_at=2, grip_missing_at=grip_missing_at)

    [run] = teleoperator_runs(record, OBSERVATIONS, labels)

    episode = run.episode
    assert values(episode[STATE]) == [1.0, 2.0]
    assert values(episode[SHADOW_ARM]) == [21.0, 22.0]
    assert step_numbers(episode[labels[0]]) == step_numbers(episode[STATE]) == [1, 2]
    assert list(episode[labels[0]].timestamps(HARNESS_WORLD)) == [2 * PERIOD_NS, 2 * PERIOD_NS]
    if labels == [ARM]:
        assert values(episode[ARM]) == [11.0, 12.0]
    else:
        assert list(episode[GRIP].values()) == [1.0, 2.0]


def test_a_codec_reads_a_training_episode_on_harness_world_and_keeps_the_last_of_two_steps_at_one_time(tmp_path):
    record = write_record(
        tmp_path, [policy_step(), teleoperator_step(), teleoperator_step(), policy_step()], repeated_at=2
    )
    [run] = teleoperator_runs(record, OBSERVATIONS, [ARM, GRIP])
    episode = run.episode

    signals = [episode[ARM], episode[GRIP], episode[STATE]]
    timeline = recording_timeline({name for signal in signals for name in signal.timelines})
    encoded = transforms.concat(*signals, timelines=(timeline,))

    assert timeline == HARNESS_WORLD
    assert [value.tolist() for value in encoded.values()] == [[12.0, 2.0, 2.0]]
    assert list(encoded.timestamps(HARNESS_WORLD)) == [2 * PERIOD_NS]


def test_a_record_with_no_step_numbers_fails_the_read(tmp_path):
    with LocalDatasetWriter(tmp_path) as dataset, dataset.new_episode() as episode:
        episode.append(RECORDED_CONTROL_SOURCE, Driver.TELEOPERATOR, Time(**{HARNESS_WORLD: PERIOD_NS}))
        episode.append(ARM, np.array([10.0]), Time(**{HARNESS_WORLD: PERIOD_NS}))

    before = 'a harness wrote it before it numbered the steps'
    with pytest.raises(ValueError, match=f'no step numbers on {HARNESS_STEP}: {before}'):
        teleoperator_runs(LocalDataset(tmp_path)[-1], OBSERVATIONS, [ARM])


def test_the_steps_without_shadow_count_for_each_source_in_shadow(tmp_path):
    steps = [
        teleoperator_step((Driver.POLICY, VLA)),
        teleoperator_step((Driver.POLICY,)),
        teleoperator_step((Driver.POLICY,)),
        teleoperator_step((VLA,)),
    ]
    record = write_record(tmp_path, steps)

    [run] = teleoperator_runs(record, OBSERVATIONS, [ARM])

    assert run.steps_without_shadow == {Driver.POLICY: 1, VLA: 2}
    assert step_numbers(run.episode[f'{RECORDED_SHADOW}.{VLA}.{ARM}']) == [0, 3]


def test_a_record_where_the_teleoperator_drives_no_step_has_no_episode(tmp_path):
    records = tmp_path / 'records'
    write_record(records, [])
    # The first label is a channel that only the teleoperator sends, so a record with no teleoperator step has none.
    write_record(records, [policy_step(), policy_step()])

    assert [teleoperator_runs(record, OBSERVATIONS, [f'{ARM}.pose']) for record in LocalDataset(records)] == [[], []]


def test_the_dagger_dataset_holds_the_runs_of_each_record_and_writes_as_a_positronic_dataset(tmp_path):
    records = tmp_path / 'records'
    write_record(records, [teleoperator_step(), policy_step(), teleoperator_step(shadow=())])
    write_record(records, [policy_step(), teleoperator_step(shadow=()), teleoperator_step()])
    write_record(records, [teleoperator_step(), teleoperator_step(shadow=())])
    data = DaggerDataset(LocalDataset(records), OBSERVATIONS, [ARM], RULE)

    assert [values(episode[ARM]) for episode in data] == [[10.0], [12.0], [11.0, 12.0], [10.0, 11.0]]
    assert dict(data.steps_without_shadow) == {Driver.POLICY: 3}
    write_training_data([data], tmp_path / 'training')
    for episode, written in zip(data, LocalDataset(tmp_path / 'training'), strict=True):
        assert set(written) == {*episode, DAGGER_ROUND}
        for name, signal in episode.signals.items():
            for timeline in (HARNESS_STEP, HARNESS_WORLD):
                assert list(written[name].timestamps(timeline)) == list(signal.timestamps(timeline))
            np.testing.assert_array_equal(written[name].values(), signal.values())


def test_the_dagger_dataset_skips_each_record_that_the_license_rule_drops_and_counts_it(tmp_path):
    records = tmp_path / 'records'
    write_record(records, [policy_step(), teleoperator_step()])
    write_record(
        records,
        [policy_step(), teleoperator_step(), teleoperator_step()],
        static={**LICENSED, f'{SOURCE_META[Driver.POLICY]}.{LICENSE}': 'gpl-3.0'},
    )
    write_record(records, [teleoperator_step(), teleoperator_step(), teleoperator_step()], static={})
    write_record(records, [teleoperator_step(), teleoperator_step(shadow=())])

    data = DaggerDataset(LocalDataset(records), OBSERVATIONS, [ARM], RULE)

    assert [values(episode[ARM]) for episode in data] == [[11.0], [10.0, 11.0]]
    assert data.dropped_records == 2
    assert dict(data.steps_without_shadow) == {Driver.POLICY: 1}
