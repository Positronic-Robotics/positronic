"""The task reference an eval plan names."""

from __future__ import annotations

import pytest
from platform_client.eval_plan import TaskNode
from platform_client.tasks import TaskRef
from pydantic import ValidationError

# A task id from each simulator catalogue, in the form the simulator gives it.
SIM_TASK_IDS = [
    'ToyInBinTask',
    'ball_tray_balancing',
    'molmospaces-bench-v2/procthor-10k/FrankaPickDroidMiniBench/FrankaPickDroidMiniBench_json_benchmark_20251231/0',
    'molmospaces-bench-v1/holodeck-objaverse/FrankaCloseHardBench/FrankaCloseHardBench_20260206_json_benchmark/45',
    'sim-suite-v0/sim-cup-on-plate/SuiteTask_cup_on_plate/v10/0',
]


def test_a_task_id_is_a_str_carrying_its_type():
    ref = TaskRef('eight-spoons-into-grey-tote')
    assert ref == 'eight-spoons-into-grey-tote'
    assert isinstance(ref, str)


@pytest.mark.parametrize('value', ['eight-spoons-into-grey-tote', 'pouring', 'fold-the-towel'])
def test_a_rig_task_id_is_a_task_id(value: str):
    assert TaskRef(value) == value


@pytest.mark.parametrize('value', SIM_TASK_IDS)
def test_a_sim_task_id_is_a_task_id_as_the_simulator_names_it(value: str):
    assert TaskRef(value) == value


@pytest.mark.parametrize(
    'value',
    [
        '',
        ' ',
        'two words',
        'Eight Spoons',
        '-lead',
        '_lead',
        '.hidden',
        '/lead',
        'trail/',
        'a//b',
        'a/../b',
        'a/./b',
        'task?x=1',
        'task#1',
        'task:1',
        'a\\b',
        'café',
        'tab\there',
        'line\nbreak',
    ],
)
def test_a_value_that_could_never_be_a_catalogue_key_is_refused_here(value: str):
    with pytest.raises(ValueError):
        TaskRef(value)


def test_an_id_this_client_has_never_heard_of_still_reaches_the_platform():
    # The catalogue lives on the server. A client with its own copy would refuse a new task until the
    # client is released again.
    assert TaskNode.model_validate({'task_id': 'a-task-added-this-morning'}).task_id == 'a-task-added-this-morning'


@pytest.mark.parametrize('value', SIM_TASK_IDS)
def test_a_plan_names_a_sim_task_by_its_catalogue_id(value: str):
    assert TaskNode.model_validate({'task_id': value}).task_id == value


def test_the_boundary_refuses_a_malformed_id():
    with pytest.raises(ValidationError):
        TaskNode.model_validate({'task_id': 'Eight Spoons'})
