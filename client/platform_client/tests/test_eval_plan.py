"""The plan's own rules: the count cascade, the bare-label shapes, and what each level may state."""

from __future__ import annotations

import dataclasses
import json
import os
import re
from pathlib import Path
from typing import Any

import pytest
from platform_client.enums import (
    EndpointKind,
    Placement,
    RequestType,
    RigShape,
    StartPose,
    StationName,
    TeleopOperator,
    Wire,
)
from platform_client.eval_plan import (
    _ENDPOINT_OVERRIDES,
    _PER_TASK_ONLY,
    ADDRESS_OF_WIRE,
    MAX_BEARER_TOKEN_LENGTH,
    MAX_PROMPT_CHARS,
    REVEAL_SECRETS,
    SESSION_ROUTE,
    Cascade,
    Endpoint,
    EndpointFile,
    EvalPlan,
    Host,
    HostPortAddress,
    NebiusCompetition,
    Port,
    PrivateEval,
    RegistryCredential,
    RoboarenaAddress,
    Sample,
    SessionPath,
    SessionQuery,
    SocketPath,
    TaskNode,
    UnixSocketAddress,
    credential_from_file,
    password_from_file,
    plan_of_image,
    plan_with_secrets_read,
    token_from_file,
)
from platform_client.ids import OrgSlug, SubmissionId
from platform_client.policy_images import PolicyImage
from platform_client.tasks import TaskRef
from positronic_evals.evals import EvalRef
from positronic_evals.slug import members_by_slug, slug_of
from positronic_wire import registry, wire
from pydantic import TypeAdapter, ValidationError

SPOONS = 'eight-spoons-into-grey-tote'
MUG = 'marker-in-mug'
PRIVATE = {'type': 'private_eval', 'org': 'acme'}
SESSION = SESSION_ROUTE


def remote(name: str, **over) -> dict:
    """A remote entry on the websocket wire, at ``name``'s own host."""
    address = {'host': f'{name}.example', 'port': 8000, 'path': SESSION}
    return {'name': name, 'wire': 'websocket', 'address': address, **over}


BASELINE = remote('baseline')
CANDIDATE = remote('candidate')


def a_plan(**over) -> EvalPlan:
    fields = {
        'request_type': PRIVATE,
        'tasks': [SPOONS],
        'endpoints': [BASELINE, CANDIDATE],
        'episodes_per_endpoint': 10,
    }
    return EvalPlan.model_validate({**fields, **over})


def test_the_plan_count_reaches_every_leaf():
    plan = a_plan(tasks=[SPOONS, MUG])
    assert plan.resolved_episodes_total == 40


def test_a_task_overrides_the_plan_and_an_endpoint_overrides_the_task():
    plan = a_plan(tasks=[SPOONS, {'task_id': MUG, 'episodes_per_endpoint': 2, 'endpoints': ['candidate']}])
    mug = plan.tasks[1]
    assert mug.endpoints is not None
    assert plan.task_endpoints(mug) == [Endpoint(name='candidate')]
    assert plan.episodes_on(mug, mug.endpoints[0]) == 2
    assert plan.resolved_episodes_total == 22


def test_a_plan_endpoint_count_beats_the_task_count_for_a_bare_label():
    """The definition the label names states the count for that endpoint on every task it runs."""
    plan = a_plan(
        tasks=[{'task_id': MUG, 'episodes_per_endpoint': 2, 'endpoints': ['candidate']}],
        endpoints=[BASELINE, {**CANDIDATE, 'episodes_per_endpoint': 12}],
    )
    mug = plan.tasks[0]
    assert mug.endpoints is not None
    assert plan.episodes_on(mug, mug.endpoints[0]) == 12


def test_a_stated_checksum_must_match_the_leaves():
    assert a_plan(episodes_total=20).episodes_total == 20
    with pytest.raises(ValidationError, match='leaves sum to 20'):
        a_plan(episodes_total=21)


def test_a_bare_task_id_and_a_bare_endpoint_label_are_the_short_forms():
    plan = a_plan(tasks=[{'task_id': SPOONS, 'endpoints': ['baseline']}])
    spoons = plan.tasks[0]
    assert spoons == TaskNode(task_id=TaskRef(SPOONS), endpoints=[Endpoint(name='baseline')])
    assert spoons.endpoints is not None and spoons.endpoints[0].kind is EndpointKind.remote


def test_a_plan_names_a_task():
    with pytest.raises(ValidationError, match='names at least one task'):
        a_plan(tasks=[])


def test_a_plan_states_a_count():
    with pytest.raises(ValidationError, match='states episodes_per_endpoint'):
        EvalPlan.model_validate({'request_type': PRIVATE, 'tasks': [SPOONS], 'endpoints': [BASELINE]})


def test_a_task_label_names_a_plan_endpoint():
    with pytest.raises(ValidationError, match='names phantom'):
        a_plan(tasks=[{'task_id': SPOONS, 'endpoints': ['phantom']}])


def test_an_endpoint_states_its_own_cap_and_preset():
    plan = a_plan(endpoints=[{**BASELINE, 'cap_per_episode_sec': 480, 'policy_preset': 'long'}, CANDIDATE])
    assert plan.endpoints[0].cap_per_episode_sec == 480 and plan.endpoints[0].policy_preset == 'long'
    assert plan.endpoints[1].cap_per_episode_sec is None and plan.endpoints[1].policy_preset is None


def test_a_task_entry_states_its_own_cap_and_preset():
    plan = a_plan(tasks=[{'task_id': SPOONS, 'endpoints': [{'name': 'baseline', 'cap_per_episode_sec': 480}]}])
    entries = plan.tasks[0].endpoints
    assert entries is not None and entries[0].cap_per_episode_sec == 480


def test_a_served_endpoint_names_its_spec_and_its_wire_and_no_address():
    served = Endpoint.model_validate({'name': 'pi05', 'kind': 'served', 'spec': 'pi05-droid', 'wire': 'grpc'})
    assert served.names_a_locator and served.provider is None and served.wire is Wire.grpc
    assert Endpoint.model_validate({'name': 'pi05', 'kind': 'served'}).names_a_locator is False
    with pytest.raises(ValidationError, match='the platform records the address it serves at'):
        Endpoint.model_validate({**remote('pi05'), 'kind': 'served', 'provider': 'cohost', 'spec': 's'})


def test_an_endpoint_states_only_a_locator_and_its_own_settings():
    # The check names what an endpoint may state, so a field added to `Cascade` is refused here
    # rather than accepted in silence, and the refusal names every field it found.
    with pytest.raises(ValidationError, match='which are per-task properties'):
        Endpoint.model_validate({**BASELINE, 'scene_seed': 'scene-a'})
    with pytest.raises(ValidationError, match='start_pose, tote_placement'):
        Endpoint.model_validate({**BASELINE, 'tote_placement': 'left', 'start_pose': 'droid_reset'})
    with pytest.raises(
        ValidationError, match='overrides only cap_per_episode_sec, episodes_per_endpoint, policy_preset'
    ):
        Endpoint.model_validate({**BASELINE, 'tote_placement': 'left', 'cap_per_episode_sec': 30})
    allowed = Endpoint.model_validate({**BASELINE, 'episodes_per_endpoint': 2})
    assert allowed.episodes_per_endpoint == 2


def test_an_endpoint_reads_back_from_its_own_dump():
    # A dump names every field, so the check reads what each one carries: a plan the client sends
    # is one the platform validates from that JSON.
    entry = Endpoint.model_validate({
        **BASELINE,
        'episodes_per_endpoint': 2,
        'cap_per_episode_sec': 480,
        'policy_preset': 'long',
    })
    assert Endpoint.model_validate(entry.model_dump(mode='json')) == entry


A_PER_TASK_VALUE = {
    'tote_placement': 'left',
    'camera_vantage': 'phail',
    'external_cameras': {'side': 'left'},
    'clutter': {'count_min': 1, 'count_max': 2},
    'clutter_objects': ['Steel spoon'],
    'scene_seed': 'scene-a',
    'start_pose': 'droid_reset',
}


def test_an_endpoint_refuses_every_per_task_property():
    """An endpoint refuses every property of `Cascade` but the ones it overrides. The equality assert keeps
    `A_PER_TASK_VALUE` complete, so a field added to `Cascade` fails here until it has a value."""
    assert _ENDPOINT_OVERRIDES <= set(Cascade.model_fields)
    assert set(A_PER_TASK_VALUE) == _PER_TASK_ONLY
    # A field of `Endpoint` itself does not cascade, so it is never per task.
    assert not _PER_TASK_ONLY & (set(Endpoint.model_fields) - set(Cascade.model_fields))
    for name, value in A_PER_TASK_VALUE.items():
        with pytest.raises(ValidationError, match='per-task properties'):
            Endpoint.model_validate({**BASELINE, name: value})


AN_ENDPOINT_SETTING = {'episodes_per_endpoint': 2, 'cap_per_episode_sec': 480, 'policy_preset': 'long'}


def test_an_endpoint_states_each_property_it_overrides():
    assert set(AN_ENDPOINT_SETTING) == _ENDPOINT_OVERRIDES
    for name, value in AN_ENDPOINT_SETTING.items():
        assert getattr(Endpoint.model_validate({**BASELINE, name: value}), name) == value


def test_a_scene_is_flat_on_every_level():
    plan = a_plan(
        tote_placement='random',
        camera_vantage='phail',
        external_cameras={'side': 'left'},
        tasks=[{'task_id': SPOONS, 'tote_placement': 'left'}],
    )
    assert plan.tote_placement is Placement.random
    assert plan.tasks[0].tote_placement is Placement.left
    assert plan.external_cameras == {'side': Placement.left}
    sent = plan.model_dump(mode='json')
    assert sent['tote_placement'] == 'random'
    assert sent['camera_vantage'] == 'phail'
    assert sent['external_cameras'] == {'side': 'left'}


def test_a_plan_and_a_task_each_state_a_start_pose():
    plan = a_plan(start_pose='droid_reset', tasks=[SPOONS, {'task_id': MUG, 'start_pose': 'nominal'}])
    assert plan.start_pose is StartPose.droid_reset
    assert plan.tasks[0].start_pose is None
    assert plan.tasks[1].start_pose is StartPose.nominal
    sent = plan.model_dump(mode='json')
    assert sent['start_pose'] == 'droid_reset'
    assert sent['tasks'][1]['start_pose'] == 'nominal'
    assert EvalPlan.model_validate(sent) == plan
    with pytest.raises(ValidationError):
        a_plan(start_pose='home')


def test_a_plan_and_a_task_each_state_a_scene_seed():
    plan = a_plan(scene_seed='scene-a', tasks=[SPOONS, {'task_id': MUG, 'scene_seed': 'scene-b'}])
    assert (plan.scene_seed, plan.tasks[0].scene_seed, plan.tasks[1].scene_seed) == ('scene-a', None, 'scene-b')
    sent = plan.model_dump(mode='json')
    assert sent['scene_seed'] == 'scene-a' and sent['tasks'][1]['scene_seed'] == 'scene-b'
    assert EvalPlan.model_validate(sent) == plan


def test_an_empty_scene_seed_is_refused_at_every_level():
    with pytest.raises(ValidationError, match='at least 1 character'):
        a_plan(scene_seed='')
    with pytest.raises(ValidationError, match='at least 1 character'):
        a_plan(tasks=[{'task_id': SPOONS, 'scene_seed': ''}])


@pytest.mark.parametrize('mode', ['python', 'json'])
def test_a_level_without_a_scene_seed_omits_it_from_its_dump(mode: str):
    """A platform that does not declare the field refuses it as unknown, so a plan that states no seed
    must send none."""
    sent = a_plan().model_dump(mode=mode)
    assert 'scene_seed' not in sent
    assert 'scene_seed' not in sent['tasks'][0]
    assert not any('scene_seed' in entry for entry in sent['endpoints'])
    stated = a_plan(tasks=[{'task_id': SPOONS, 'scene_seed': 'scene-a'}]).model_dump(mode=mode)
    assert stated['tasks'][0]['scene_seed'] == 'scene-a' and 'scene_seed' not in stated


@pytest.mark.parametrize('model', [Cascade, TaskNode, Endpoint, EndpointFile, EvalPlan])
def test_every_field_a_dump_omits_while_none_is_a_field_of_the_model(model: type[Cascade]):
    """The serializer reads these names off the dump, so a renamed field would be sent as null."""
    assert set(model._OMITTED_WHEN_NONE) <= set(model.model_fields)


def test_a_scene_value_outside_the_closed_set_is_refused():
    with pytest.raises(ValidationError):
        a_plan(tote_placement='middle')


def test_every_cap_sits_under_the_ceiling():
    with pytest.raises(ValidationError, match='over the plan ceiling'):
        a_plan(max_cap_per_episode_sec=100, tasks=[{'task_id': SPOONS, 'cap_per_episode_sec': 120}])
    assert a_plan(max_cap_per_episode_sec=100, cap_per_episode_sec=100).cap_per_episode_sec == 100


def test_the_ceiling_bounds_the_cap_of_a_plan_endpoint():
    with pytest.raises(ValidationError, match="endpoint 'baseline' takes 120 s per episode, over the plan ceiling"):
        a_plan(max_cap_per_episode_sec=100, endpoints=[{**BASELINE, 'cap_per_episode_sec': 120}, CANDIDATE])


def test_the_ceiling_bounds_the_cap_of_a_task_entry():
    entry = {'name': 'baseline', 'cap_per_episode_sec': 120}
    with pytest.raises(ValidationError, match="endpoint 'baseline' takes 120 s per episode, over the plan ceiling"):
        a_plan(max_cap_per_episode_sec=100, tasks=[{'task_id': SPOONS, 'endpoints': [entry]}])


def test_an_endpoint_cap_at_the_ceiling_passes():
    plan = a_plan(max_cap_per_episode_sec=100, endpoints=[{**BASELINE, 'cap_per_episode_sec': 100}, CANDIDATE])
    assert plan.endpoints[0].cap_per_episode_sec == 100


def test_a_plan_names_its_rig_shape_and_runs_on_a_franka_when_it_names_none():
    assert a_plan().rig_shape is RigShape.franka
    yam = a_plan(rig_shape='yam')
    assert yam.rig_shape is RigShape.yam
    assert yam.model_dump(mode='json')['rig_shape'] == 'yam'
    assert EvalPlan.model_validate(yam.model_dump(mode='json')) == yam


@pytest.mark.parametrize('dagger', [None, True])
def test_a_plan_carries_a_rig_shape_this_client_has_never_seen(dagger: bool | None):
    plan = a_plan(rig_shape='hexapod', dagger=dagger)
    assert plan.model_dump(mode='json')['rig_shape'] == 'hexapod'
    assert EvalPlan.model_validate_json(plan.model_dump_json()) == plan


def test_a_plan_carries_a_station_this_client_has_never_seen():
    plan = a_plan(station='bench-b')
    assert plan.model_dump(mode='json')['station'] == 'bench-b'
    assert EvalPlan.model_validate_json(plan.model_dump_json()) == plan


# A plan that a client with no `station` field dumped.
RECORDED_PLAN = Path(__file__).with_name('recorded_plan.json')


def test_a_recorded_plan_that_names_no_station_keeps_its_dump():
    """The platform compares a retry with the stored plan over this dump, so a new key in it breaks each stored plan."""
    recorded = json.loads(RECORDED_PLAN.read_text())
    assert EvalPlan.model_validate(recorded).model_dump(mode='json') == recorded


def test_a_plan_file_s_station_reaches_the_request():
    fields = {
        'request_type': PRIVATE,
        'tasks': [SPOONS],
        'endpoints': [BASELINE],
        'episodes_per_endpoint': 2,
        'station': 'bench-b',
    }
    plan = plan_with_secrets_read(EvalPlan[EndpointFile].model_validate(fields))
    assert plan.station == StationName('bench-b')


def test_a_plan_that_names_an_eval_names_no_station():
    with pytest.raises(ValidationError, match='only a plan that states its tasks names a station'):
        a_plan(tasks=[], eval='robolab.public_subset', station='bench-b')


@pytest.mark.parametrize('station', ['', 'two words', 1])
def test_a_plan_refuses_a_station_that_is_no_name(station: object):
    with pytest.raises(ValidationError, match='station'):
        a_plan(station=station)


@pytest.mark.parametrize('shape', ['', 'two words', 1, None])
def test_a_rig_shape_that_is_no_name_is_refused(shape: object):
    with pytest.raises(ValidationError, match='rig_shape'):
        a_plan(rig_shape=shape)


def test_a_plan_naming_an_eval_runs_on_the_embodiment_the_eval_pins():
    image = plan_of_image(PolicyImage('org/policy@sha256:abc'), EvalRef('robolab.public_subset'))
    stated = image.model_dump(mode='json')
    with pytest.raises(ValidationError, match='an eval runs on the embodiment it pins'):
        EvalPlan.model_validate({**stated, 'rig_shape': 'yam'})
    assert EvalPlan.model_validate(stated).rig_shape is RigShape.franka


def test_an_unknown_field_is_refused():
    with pytest.raises(ValidationError, match='extra'):
        a_plan(scene={'tote_placement': 'left'})


def test_an_endpoint_count_wins_and_one_without_takes_the_nearest_level():
    # The plan runs `own` at 3 and `bare` at its own 10. The task runs `bare` by label at the
    # task's 5, since the definition states none; `two` at its own 2; `five` at the task's 5.
    plan = a_plan(
        tasks=[
            'a',
            {
                'task_id': 'b',
                'episodes_per_endpoint': 5,
                'endpoints': ['bare', remote('two', episodes_per_endpoint=2), remote('five')],
            },
        ],
        endpoints=[remote('own', episodes_per_endpoint=3), remote('bare')],
    )
    first, second = plan.tasks
    assert [plan.episodes_on(first, entry) for entry in plan.task_endpoints(first)] == [3, 10]
    assert [plan.episodes_on(second, entry) for entry in plan.task_endpoints(second)] == [5, 2, 5]
    assert plan.resolved_episodes_total == 25
    # The count is serialized under its own field name and round-trips.
    sent = plan.endpoints[0].model_dump(mode='json')
    assert sent['episodes_per_endpoint'] == 3 and Endpoint.model_validate(sent) == plan.endpoints[0]


def test_a_remote_endpoint_names_no_bring_up():
    with pytest.raises(ValidationError, match='only a served or an image endpoint carries'):
        Endpoint(name='baseline', provider='droid_cohost')
    with pytest.raises(ValidationError, match='only a served or an image endpoint carries'):
        Endpoint(name='baseline', wire=Wire.websocket, image=PolicyImage('org/policy:v1'))


_IMAGE_ENTRY = {'name': 'policy', 'kind': 'image', 'image': 'org/p:v1', 'wire': 'websocket'}


def test_a_remote_endpoint_states_the_most_sessions_the_platform_opens_to_it():
    entry = Endpoint.model_validate(remote('baseline', max_concurrent_sessions=1))
    assert entry.max_concurrent_sessions == 1
    assert Endpoint.model_validate(entry.model_dump(mode='json')) == entry
    assert Endpoint.model_validate(BASELINE).max_concurrent_sessions is None


@pytest.mark.parametrize('limit', [0, -1])
def test_a_session_limit_below_one_is_refused(limit: int):
    with pytest.raises(ValidationError, match='greater than or equal to 1'):
        Endpoint.model_validate(remote('baseline', max_concurrent_sessions=limit))


def test_an_image_endpoint_states_the_most_sessions_the_platform_opens_to_it():
    entry = Endpoint.model_validate({**_IMAGE_ENTRY, 'max_concurrent_sessions': 1})
    assert entry.max_concurrent_sessions == 1
    assert Endpoint.model_validate(entry.model_dump(mode='json')) == entry
    assert Endpoint.model_validate(_IMAGE_ENTRY).max_concurrent_sessions is None


_SERVED_ENTRY = {'name': 'candidate', 'kind': 'served', 'spec': 'pi05', 'wire': 'grpc'}


def test_a_served_endpoint_states_the_most_sessions_the_platform_opens_to_it():
    entry = Endpoint.model_validate({**_SERVED_ENTRY, 'max_concurrent_sessions': 1})
    assert entry.max_concurrent_sessions == 1
    assert Endpoint.model_validate(entry.model_dump(mode='json')) == entry
    assert Endpoint.model_validate(_SERVED_ENTRY).max_concurrent_sessions is None


@pytest.mark.parametrize(
    'label', [{'name': 'baseline'}, {'name': 'baseline', 'kind': 'image'}, {'name': 'baseline', 'kind': 'served'}]
)
def test_a_label_states_no_session_limit_of_its_own(label: dict[str, str]):
    with pytest.raises(ValidationError, match='state it on the plan endpoint this label names'):
        a_plan(tasks=[{'task_id': SPOONS, 'endpoints': [{**label, 'max_concurrent_sessions': 1}]}])


def test_a_task_entry_that_names_its_address_states_a_session_limit():
    plan = a_plan(tasks=[{'task_id': SPOONS, 'endpoints': [remote('solo', max_concurrent_sessions=2)]}])
    assert plan.task_endpoints(plan.tasks[0])[0].max_concurrent_sessions == 2


@pytest.mark.parametrize('mode', ['python', 'json'])
def test_an_endpoint_without_a_session_limit_omits_it_from_its_dump(mode: str):
    assert 'max_concurrent_sessions' not in Endpoint.model_validate(BASELINE).model_dump(mode=mode)
    stated = Endpoint.model_validate(remote('baseline', max_concurrent_sessions=3)).model_dump(mode=mode)
    assert stated['max_concurrent_sessions'] == 3


@pytest.mark.parametrize('retries', [0, 3, 10])
def test_an_endpoint_of_a_private_plan_of_a_named_eval_states_its_retries_per_episode(retries: int):
    plan = EvalPlan.model_validate({
        'request_type': PRIVATE,
        'eval': 'molmo.x',
        'endpoints': [{**_IMAGE_ENTRY, 'retries_per_episode': retries}],
    })
    assert plan.endpoints[0].retries_per_episode == retries
    assert EvalPlan.model_validate(plan.model_dump(mode='json')) == plan


@pytest.mark.parametrize('retries', [-1, 11])
def test_retries_per_episode_outside_0_to_10_are_refused(retries: int):
    with pytest.raises(ValidationError, match='retries_per_episode'):
        Endpoint.model_validate({**_IMAGE_ENTRY, 'retries_per_episode': retries})


@pytest.mark.parametrize('mode', ['python', 'json'])
def test_an_endpoint_without_retries_per_episode_omits_them_from_its_dump(mode: str):
    assert 'retries_per_episode' not in Endpoint.model_validate(_IMAGE_ENTRY).model_dump(mode=mode)


def test_a_label_states_no_retries_per_episode_of_its_own():
    with pytest.raises(ValidationError, match='state it on the plan endpoint this label names'):
        Endpoint.model_validate({'name': 'policy', 'retries_per_episode': 2})


def test_a_plan_that_states_its_tasks_states_no_retries_per_episode():
    with pytest.raises(ValidationError, match='states retries_per_episode on solo'):
        a_plan(tasks=[{'task_id': SPOONS, 'endpoints': [remote('solo', retries_per_episode=2)]}])


def test_an_image_endpoint_states_the_least_gpu_memory_it_needs():
    entry = Endpoint.model_validate({**_IMAGE_ENTRY, 'min_vram_gb': 40})
    assert entry.min_vram_gb == 40
    assert Endpoint.model_validate(entry.model_dump(mode='json')) == entry
    assert Endpoint.model_validate(_IMAGE_ENTRY).min_vram_gb is None


@pytest.mark.parametrize('need', [0, -1])
def test_a_memory_need_below_one_gb_is_refused(need: int):
    with pytest.raises(ValidationError, match='greater than or equal to 1'):
        Endpoint.model_validate({**_IMAGE_ENTRY, 'min_vram_gb': need})


def test_a_remote_or_a_served_endpoint_states_no_memory_need():
    with pytest.raises(ValidationError, match='which only an image endpoint carries'):
        Endpoint.model_validate(remote('baseline', min_vram_gb=40))
    with pytest.raises(ValidationError, match='which only an image endpoint carries'):
        Endpoint(name='candidate', kind=EndpointKind.served, spec='pi05', wire=Wire.grpc, min_vram_gb=40)


@pytest.mark.parametrize('label', [{'name': 'policy'}, {'name': 'policy', 'kind': 'image'}])
def test_a_label_states_no_memory_need_of_its_own(label: dict[str, str]):
    with pytest.raises(ValidationError, match='state it on the plan endpoint this label names'):
        Endpoint.model_validate({**label, 'min_vram_gb': 40})


@pytest.mark.parametrize('mode', ['python', 'json'])
def test_an_endpoint_without_a_memory_need_omits_it_from_its_dump(mode: str):
    assert 'min_vram_gb' not in Endpoint.model_validate(_IMAGE_ENTRY).model_dump(mode=mode)
    assert Endpoint.model_validate({**_IMAGE_ENTRY, 'min_vram_gb': 48}).model_dump(mode=mode)['min_vram_gb'] == 48


def test_an_image_endpoint_states_the_session_params_of_its_image():
    entry = Endpoint.model_validate({**_IMAGE_ENTRY, 'query': 'horizon_sec=0.5'})
    assert entry.query == 'horizon_sec=0.5'
    assert Endpoint.model_validate(entry.model_dump(mode='json')) == entry
    assert Endpoint.model_validate(_IMAGE_ENTRY).query is None


@pytest.mark.parametrize('query', ['', '?horizon_sec=0.5', 'horizon_sec=0.5#x', 'prompt=a b'])
def test_an_image_query_holds_the_grammar_of_an_address_query(query: str):
    with pytest.raises(ValidationError):
        Endpoint.model_validate({**_IMAGE_ENTRY, 'query': query})


def test_a_remote_or_a_served_endpoint_states_no_image_query():
    with pytest.raises(ValidationError, match='only an image endpoint carries'):
        Endpoint.model_validate(remote('baseline', query='horizon_sec=0.5'))
    with pytest.raises(ValidationError, match='only an image endpoint carries'):
        Endpoint.model_validate({**_SERVED_ENTRY, 'query': 'horizon_sec=0.5'})


@pytest.mark.parametrize('label', [{'name': 'policy'}, {'name': 'policy', 'kind': 'image'}])
def test_a_label_states_no_image_query_of_its_own(label: dict[str, str]):
    with pytest.raises(ValidationError, match='state it on the plan endpoint this label names'):
        Endpoint.model_validate({**label, 'query': 'horizon_sec=0.5'})


@pytest.mark.parametrize('mode', ['python', 'json'])
def test_an_image_endpoint_without_a_query_omits_it_from_its_dump(mode: str):
    assert 'query' not in Endpoint.model_validate(_IMAGE_ENTRY).model_dump(mode=mode)
    stated = Endpoint.model_validate({**_IMAGE_ENTRY, 'query': 'horizon_sec=0.5'}).model_dump(mode=mode)
    assert stated['query'] == 'horizon_sec=0.5'


def test_a_private_plan_of_an_image_carries_its_memory_need():
    plan = plan_of_image(PolicyImage('org/policy:v1'), EvalRef('molmo.x'), org=OrgSlug('acme'), min_vram_gb=48)
    assert isinstance(plan.request_type, PrivateEval)
    assert [entry.min_vram_gb for entry in plan.endpoints] == [48]
    assert plan_of_image(PolicyImage('org/policy:v1'), EvalRef('molmo.x')).endpoints[0].min_vram_gb is None


def test_a_competition_plan_of_an_image_carries_its_query():
    plan = plan_of_image(PolicyImage('org/policy:v1'), EvalRef('molmo.x'), query='horizon_sec=0.5')
    assert isinstance(plan.request_type, NebiusCompetition)
    assert [entry.query for entry in plan.endpoints] == ['horizon_sec=0.5']
    assert plan_of_image(PolicyImage('org/policy:v1'), EvalRef('molmo.x')).endpoints[0].query is None


@pytest.mark.parametrize('model', [Endpoint, EndpointFile])
def test_a_remote_endpoint_states_the_policy_its_server_serves(model: type[Endpoint] | type[EndpointFile]):
    entry = model.model_validate(remote('baseline', policy_spec='pi05'))
    assert entry.policy_spec == 'pi05'
    assert model.model_validate(entry.model_dump(mode='json')) == entry
    assert model.model_validate(BASELINE).policy_spec is None


@pytest.mark.parametrize('mode', ['python', 'json'])
def test_a_remote_endpoint_without_a_policy_spec_omits_it_from_its_dump(mode: str):
    assert 'policy_spec' not in Endpoint.model_validate(BASELINE).model_dump(mode=mode)
    stated = Endpoint.model_validate(remote('baseline', policy_spec='pi05')).model_dump(mode=mode)
    assert stated['policy_spec'] == 'pi05'


@pytest.mark.parametrize('entry', [_SERVED_ENTRY, _IMAGE_ENTRY], ids=['served', 'image'])
def test_a_served_or_an_image_endpoint_states_no_policy_spec(entry: dict):
    with pytest.raises(ValidationError, match='only a remote endpoint carries'):
        Endpoint.model_validate({**entry, 'policy_spec': 'pi05'})


def test_a_label_states_no_policy_spec_of_its_own():
    with pytest.raises(ValidationError, match='state it on the plan endpoint this label names'):
        Endpoint.model_validate({'name': 'baseline', 'policy_spec': 'pi05'})


def test_a_policy_spec_is_not_empty():
    with pytest.raises(ValidationError):
        Endpoint.model_validate(remote('baseline', policy_spec=''))


@pytest.mark.parametrize('model', [Endpoint, EndpointFile])
@pytest.mark.parametrize('operator', list(members_by_slug(TeleopOperator).values()), ids=slug_of)
def test_a_remote_endpoint_states_who_drives_its_teleop_server(
    model: type[Endpoint] | type[EndpointFile], operator: TeleopOperator
):
    entry = model.model_validate(remote('operator', teleop=slug_of(operator)))
    assert entry.teleop is operator
    assert model.model_validate(entry.model_dump(mode='json')) == entry
    assert model.model_validate(BASELINE).teleop is None


@pytest.mark.parametrize('mode', ['python', 'json'])
def test_a_remote_endpoint_without_teleop_omits_it_from_its_dump(mode: str):
    assert 'teleop' not in Endpoint.model_validate(BASELINE).model_dump(mode=mode)
    assert Endpoint.model_validate(remote('operator', teleop='remote')).model_dump(mode=mode)['teleop'] == 'remote'


def test_a_teleop_endpoint_keeps_its_bearer_token():
    entry = Endpoint.model_validate(remote('operator', teleop='remote', auth_token='s3cret'))
    assert entry.teleop is TeleopOperator.remote
    assert entry.auth_token is not None


def test_a_plan_file_carries_teleop_into_the_plan_a_request_carries():
    plan = EvalPlan[EndpointFile].model_validate({
        'request_type': PRIVATE,
        'tasks': [SPOONS],
        'endpoints': [remote('operator', teleop='rig_operator')],
        'episodes_per_endpoint': 1,
    })
    assert [entry.teleop for entry in plan_with_secrets_read(plan).endpoints] == [TeleopOperator.rig_operator]


@pytest.mark.parametrize('entry', [_SERVED_ENTRY, _IMAGE_ENTRY], ids=['served', 'image'])
def test_a_served_or_an_image_endpoint_is_no_teleop_server(entry: dict):
    with pytest.raises(ValidationError, match='only a remote endpoint carries'):
        Endpoint.model_validate({**entry, 'teleop': 'rig_operator'})


def test_a_label_states_no_teleop_of_its_own():
    with pytest.raises(ValidationError, match='state it on the plan endpoint this label names'):
        Endpoint.model_validate({'name': 'operator', 'teleop': 'remote'})


@pytest.mark.parametrize('option', [True, 'true', 1, 'INVALID', 'operator'])
def test_teleop_takes_only_the_name_of_who_drives(option):
    with pytest.raises(ValidationError, match="'rig_operator' or 'remote'"):
        Endpoint.model_validate(remote('operator', teleop=option))


def test_an_image_endpoint_names_the_image_and_its_wire_and_nothing_else():
    entry = Endpoint(
        name='policy', kind=EndpointKind.image, wire=Wire.websocket, image=PolicyImage('org/policy@sha256:abc')
    )
    assert entry.names_a_locator and entry.address is None
    with pytest.raises(ValidationError, match='the platform runs the image'):
        Endpoint.model_validate({**BASELINE, 'kind': 'image', 'image': 'org/p:v1'})
    with pytest.raises(ValidationError, match='only an image endpoint carries'):
        Endpoint(name='policy', kind=EndpointKind.served, spec='pi05', wire=Wire.grpc, image=PolicyImage('org/p:v1'))


def test_an_image_endpoint_refuses_any_wire_but_the_websocket():
    with pytest.raises(ValidationError, match='an image endpoint takes the websocket wire'):
        Endpoint.model_validate({'name': 'policy', 'kind': 'image', 'image': 'org/p:v1', 'wire': 'grpc'})


def test_an_image_endpoint_on_the_websocket_wire_is_accepted():
    entry = Endpoint.model_validate({'name': 'policy', 'kind': 'image', 'image': 'org/p:v1', 'wire': 'websocket'})
    assert entry.wire is Wire.websocket


def test_a_plan_of_an_image_names_the_eval_and_states_no_task():
    # The catalogue expands the name into the tasks and the count each takes, so the plan states
    # neither.
    plan = plan_of_image(PolicyImage('org/policy@sha256:abc'), EvalRef('robolab.public_subset'), alias='demo')
    assert plan.names_an_eval and not plan.tasks and plan.episodes_per_endpoint is None
    assert [(entry.image, entry.wire) for entry in plan.endpoints] == [('org/policy@sha256:abc', Wire.websocket)]
    assert plan.alias == 'demo'
    assert EvalPlan.model_validate(plan.model_dump(mode='json')) == plan


def test_a_plan_of_an_image_names_an_eval_this_client_has_never_heard_of():
    # The set lives on the server; a client that curated its own copy would refuse a newly offered
    # eval until someone remembered to release it.
    plan = plan_of_image(PolicyImage('org/policy:v1'), EvalRef('an.eval.shipped.this.morning'))
    assert plan.eval == 'an.eval.shipped.this.morning'


def test_a_plan_refuses_an_empty_eval():
    with pytest.raises(ValidationError):
        EvalPlan.model_validate({'eval': '', 'endpoints': [{'name': 'policy', 'kind': 'image', 'image': 'org/p:v1'}]})


def test_a_plan_takes_its_tasks_from_itself_or_from_an_eval_and_not_from_both():
    with pytest.raises(ValidationError, match='it takes its tasks from one'):
        a_plan(eval='robolab.public_subset')
    with pytest.raises(ValidationError, match='names at least one task, or the eval'):
        EvalPlan.model_validate({'request_type': PRIVATE, 'endpoints': [BASELINE], 'episodes_per_endpoint': 1})


@pytest.mark.parametrize(
    ('wire', 'address', 'dialled'),
    [
        ('websocket_tls', {'host': 'h.example', 'port': 443, 'path': SESSION, 'query': 'mode=native'}, HostPortAddress),
        ('grpc', {'host': '::1', 'port': 50051, 'path': SESSION}, HostPortAddress),
        ('websocket_unix', {'uds': '/run/policy.sock', 'path': SESSION}, UnixSocketAddress),
        ('roboarena', {'host': 'h.example', 'port': 8000}, RoboarenaAddress),
    ],
)
def test_a_remote_endpoint_names_its_wire_then_the_fields_that_wire_dials(wire: str, address: dict, dialled: type):
    entry = Endpoint.model_validate({'name': 'baseline', 'wire': wire, 'address': address})
    assert type(entry.address) is dialled
    assert Endpoint.model_validate(entry.model_dump(mode='json')) == entry


def test_a_url_is_refused_with_the_fields_to_write_instead():
    with pytest.raises(
        ValidationError, match=r'names a url.*websocket: host, port, path, query.*roboarena: host, port'
    ):
        Endpoint.model_validate({'name': 'baseline', 'url': 'wss://baseline.example/ws'})


def test_an_address_carries_the_fields_its_wire_dials_and_no_other():
    with pytest.raises(
        ValidationError, match='roboarena wire, which dials host, port; the address carries host, port, path'
    ):
        Endpoint.model_validate(remote('baseline', wire='roboarena'))
    with pytest.raises(
        ValidationError, match='grpc wire, which dials host, port, path, query; the address carries host, port'
    ):
        Endpoint.model_validate({'name': 'baseline', 'wire': 'grpc', 'address': {'host': 'h', 'port': 1}})
    with pytest.raises(ValidationError, match='which dials host, port, path, query; the address carries uds'):
        Endpoint(name='baseline', wire=Wire.grpc, address=UnixSocketAddress(uds=Path('/run/p.sock'), path=SESSION))


def test_an_endpoint_that_runs_a_policy_names_its_wire():
    with pytest.raises(ValidationError, match='names no wire; name one of websocket, websocket_tls'):
        Endpoint.model_validate({'name': 'baseline', 'address': BASELINE['address']})
    with pytest.raises(ValidationError, match='names no wire'):
        Endpoint.model_validate({'name': 'pi05', 'kind': 'served', 'spec': 'pi05-droid'})
    with pytest.raises(ValidationError, match='names no wire'):
        Endpoint.model_validate(IMAGE_ENDPOINT[0] | {'wire': None})
    with pytest.raises(ValidationError, match='names a wire and nothing that runs on it'):
        Endpoint.model_validate({'name': 'baseline', 'wire': 'grpc'})


# The address field grammar in the client README, row by row. `None` marks an accepted value.
NO_HOSTNAME = 'is no hostname and no IP address'
FRAGMENT = 'carries `#`, which starts a URL fragment: write it as `%23`'
NOT_VISIBLE = 'holds a space or a character outside visible ASCII: percent-encode it'


def assert_field(field_type: object, value: object, refused: str | None) -> None:
    adapter = TypeAdapter(field_type)
    if refused is None:
        assert adapter.validate_python(value) == value
    else:
        with pytest.raises(ValidationError, match=re.escape(refused)):
            adapter.validate_python(value)


@pytest.mark.parametrize(
    ('host', 'refused'),
    [
        ('baseline.example', None),
        ('baseline.example.', None),
        ('localhost', None),
        ('policy_server', None),
        ('10.0.0.1', None),
        ('::1', None),
        ('2001:db8::1', None),
        ('', NO_HOSTNAME),
        ('wss://baseline.example', NO_HOSTNAME),
        ('baseline.example/ws', NO_HOSTNAME),
        ('baseline.example:443', NO_HOSTNAME),
        ('[::1]', NO_HOSTNAME),
        ('[::1]:443', NO_HOSTNAME),
        ('user@baseline.example', NO_HOSTNAME),
        ('baseline.example?x=1', NO_HOSTNAME),
        ('baseline.example#x', NO_HOSTNAME),
        ('baseline example', NO_HOSTNAME),
        ('baseline..example', NO_HOSTNAME),
        ('.baseline.example', NO_HOSTNAME),
        ('bücher.example', NO_HOSTNAME),
        ('fe80::1%eth0', 'carries an IPv6 zone index'),
    ],
)
def test_a_host_is_a_hostname_or_an_ip_address_alone(host: str, refused: str | None):
    assert_field(Host, host, refused)


@pytest.mark.parametrize(
    ('port', 'refused'),
    [
        (1, None),
        (443, None),
        (65535, None),
        (0, 'greater than or equal to 1'),
        (65536, 'less than or equal to 65535'),
        ('https', 'valid integer'),
    ],
)
def test_a_port_is_an_integer_from_1_to_65535(port: object, refused: str | None):
    assert_field(Port, port, refused)


@pytest.mark.parametrize(
    ('path', 'refused'),
    [
        (SESSION, None),
        (f'{SESSION}/org/model', 'is not the session route'),
        (f'{SESSION}/10000', 'is not the session route'),
        (f'{SESSION}/', 'is not the session route'),
        ('/', 'is not the session route'),
        ('', 'is not the session route'),
        ('api/v1/session', 'is not the session route'),
        ('wss://h/ws', 'is not the session route'),
        (f'{SESSION}?fps=10', 'write the params in `query`'),
    ],
)
def test_a_path_is_the_one_session_route(path: str, refused: str | None):
    assert_field(SessionPath, path, refused)


def test_the_session_route_is_the_one_the_server_serves():
    assert SESSION_ROUTE == wire.SESSION_PATH


@pytest.mark.parametrize(
    ('query', 'refused'),
    [
        ('', None),
        ('mode=native', None),
        ('codec.fps=10&pad=false', None),
        ('name="s3"', None),
        ('offsets=[-0.5,0.0]', None),
        ('mode=native%23debug', None),
        ('?mode=native', 'starts with `?`: write the params alone'),
        ('mode=native#debug', FRAGMENT),
        ('offsets=[-0.5, 0.0]', NOT_VISIBLE),
        ('name=é', NOT_VISIBLE),
        ('a=1\nb=2', NOT_VISIBLE),
    ],
)
def test_a_query_is_the_bare_params_in_visible_ascii(query: str, refused: str | None):
    assert_field(SessionQuery, query, refused)


@pytest.mark.parametrize(
    ('uds', 'refused'),
    [
        (Path('/run/policy.sock'), None),
        (Path('/tmp/a policy#1.sock'), None),
        (Path('policy.sock'), 'relative socket path'),
        (Path('/run/p\0.sock'), 'holds a NUL byte'),
    ],
)
def test_a_socket_path_is_absolute_and_holds_no_nul(uds: Path, refused: str | None):
    assert_field(SocketPath, uds, refused)


def test_each_wire_dials_the_fields_its_registry_member_declares():
    # A field the platform client carries and the wire does not is one a caller writes and no dial reads.
    declared = {}
    for name, member in registry.CLIENT_WIRES.items():
        assert dataclasses.is_dataclass(member.ADDRESS)
        declared[name] = [field.name for field in dataclasses.fields(member.ADDRESS)]
    carried = {slug_of(wire): list(address.model_fields) for wire, address in ADDRESS_OF_WIRE.items()}
    assert carried == declared


@pytest.mark.parametrize('entry', [{'name': 'bare'}, {'name': 'bare', 'kind': 'served'}])
def test_a_plan_endpoint_states_where_its_policy_comes_from(entry: dict):
    with pytest.raises(ValidationError, match='states where its policy comes from'):
        a_plan(endpoints=[entry])


def test_an_endpoint_says_whether_it_names_a_locator():
    assert Endpoint(name='baseline').names_a_locator is False
    assert Endpoint.model_validate(BASELINE).names_a_locator is True


def test_a_plan_names_each_endpoint_once():
    with pytest.raises(ValidationError, match='more than once'):
        a_plan(endpoints=[BASELINE, BASELINE])
    with pytest.raises(ValidationError, match='more than once'):
        TaskNode.model_validate({'task_id': SPOONS, 'endpoints': [{'name': 'e'}, {'name': 'e'}]})


def test_a_plan_may_name_one_task_twice():
    """Two nodes of one task, each with its own scene, is a plan the platform runs. The list keeps
    them apart and in order; the id cannot."""
    plan = a_plan(tasks=[SPOONS, {'task_id': SPOONS, 'episodes_per_endpoint': 2}])

    assert [task.task_id for task in plan.tasks] == [SPOONS, SPOONS]
    assert [task.episodes_per_endpoint for task in plan.tasks] == [None, 2]
    assert plan.resolved_episodes_total == 24


def test_a_task_endpoint_naming_no_locator_names_one_the_plan_defines():
    with pytest.raises(ValidationError, match='name no endpoint the plan defines'):
        a_plan(tasks=[{'task_id': SPOONS, 'endpoints': ['elsewhere']}])
    # An entry that carries its own address needs no definition.
    a_plan(endpoints=[], tasks=[{'task_id': SPOONS, 'endpoints': [remote('elsewhere')]}])


def test_every_task_runs_on_at_least_one_endpoint():
    with pytest.raises(ValidationError, match='runs on no endpoint'):
        a_plan(endpoints=[])
    with pytest.raises(ValidationError):
        TaskNode.model_validate({'task_id': SPOONS, 'endpoints': []})


IMAGE_ENDPOINT = [{'name': 'policy', 'kind': 'image', 'image': 'org/p:v1', 'wire': 'websocket'}]


def test_a_plan_naming_an_eval_states_the_policy_that_runs_it():
    # The catalogue supplies a named eval's tasks, so `tasks` is empty and every check that iterates
    # them reads nothing. Without this the plan files with no policy at all.
    with pytest.raises(ValidationError, match='defines no endpoint'):
        EvalPlan.model_validate({'request_type': PRIVATE, 'eval': 'robolab.public_subset'})
    # One plan-level endpoint is enough, which is the shape `plan_of_image` builds.
    EvalPlan.model_validate({'request_type': PRIVATE, 'eval': 'robolab.public_subset', 'endpoints': IMAGE_ENDPOINT})


def test_the_plan_own_cap_is_checked_against_the_ceiling_with_no_task_to_carry_it():
    # The same empty-`tasks` seam: the cap a catalogue task would inherit is stated on the plan, so
    # it is checked there rather than through a task the plan does not have.
    with pytest.raises(ValidationError, match='over its own ceiling'):
        EvalPlan.model_validate({
            'request_type': PRIVATE,
            'eval': 'robolab.public_subset',
            'endpoints': IMAGE_ENDPOINT,
            'cap_per_episode_sec': 120,
            'max_cap_per_episode_sec': 100,
        })
    # A cap under the ceiling passes, and a task's own override is still checked.
    EvalPlan.model_validate({
        'request_type': PRIVATE,
        'eval': 'robolab.public_subset',
        'endpoints': IMAGE_ENDPOINT,
        'cap_per_episode_sec': 90,
        'max_cap_per_episode_sec': 100,
    })


def test_a_count_below_one_is_refused_at_every_level():
    with pytest.raises(ValidationError):
        a_plan(episodes_per_endpoint=0)
    with pytest.raises(ValidationError):
        a_plan(tasks=[{'task_id': SPOONS, 'episodes_per_endpoint': 0}])
    with pytest.raises(ValidationError):
        Endpoint(name='e', episodes_per_endpoint=0)


def test_a_clutter_draw_needs_a_range():
    with pytest.raises(ValidationError, match='which is no range'):
        a_plan(clutter={'count_min': 8, 'count_max': 4})


def test_a_plan_and_a_task_each_name_clutter_objects():
    plan = a_plan(clutter_objects=['Bowl'], tasks=[SPOONS, {'task_id': MUG, 'clutter_objects': ['Steel fork', 'Bowl']}])
    assert (plan.clutter_objects, plan.tasks[0].clutter_objects) == (['Bowl'], None)
    assert plan.tasks[1].clutter_objects == ['Steel fork', 'Bowl']
    sent = plan.model_dump(mode='json')
    assert sent['clutter_objects'] == ['Bowl'] and sent['tasks'][1]['clutter_objects'] == ['Steel fork', 'Bowl']
    assert 'clutter_objects' not in sent['tasks'][0]
    assert EvalPlan.model_validate(sent) == plan


@pytest.mark.parametrize('mode', ['python', 'json'])
def test_a_level_that_names_no_clutter_objects_omits_them_from_its_dump(mode: str):
    """A platform that does not declare the field refuses it as unknown, so a plan that names no clutter object
    must send none."""
    sent = a_plan().model_dump(mode=mode)
    assert 'clutter_objects' not in sent
    assert 'clutter_objects' not in sent['tasks'][0]
    assert not any('clutter_objects' in entry for entry in sent['endpoints'])


@pytest.mark.parametrize(
    ('names', 'match'),
    [
        ([], 'at least 1 item'),
        ([''], 'at least 1 character'),
        (['Bowl', 'Steel fork', 'Bowl'], 'clutter_objects names Bowl more than once'),
    ],
)
def test_clutter_objects_name_each_object_once_and_name_at_least_one(names: list[str], match: str):
    with pytest.raises(ValidationError, match=match):
        a_plan(clutter_objects=names)
    with pytest.raises(ValidationError, match=match):
        a_plan(tasks=[{'task_id': SPOONS, 'clutter_objects': names}])


A_PROMPT = 'Put the steel spoon in the grey tote'


def test_a_task_node_states_its_own_prompt_and_a_dump_sends_it_on_that_node_alone():
    plan = a_plan(tasks=[SPOONS, {'task_id': SPOONS, 'prompt': A_PROMPT}])
    assert (plan.tasks[0].prompt, plan.tasks[1].prompt) == (None, A_PROMPT)
    for mode in ('python', 'json'):
        sent = plan.model_dump(mode=mode)
        assert 'prompt' not in sent['tasks'][0] and sent['tasks'][1]['prompt'] == A_PROMPT
    assert EvalPlan.model_validate(plan.model_dump(mode='json')) == plan


def test_a_prompt_drops_its_outer_whitespace():
    plan = a_plan(tasks=[{'task_id': SPOONS, 'prompt': f'  {A_PROMPT}\n'}])
    assert plan.tasks[0].prompt == A_PROMPT


@pytest.mark.parametrize(
    ('prompt', 'match'),
    [('', 'at least 1 character'), ('   ', 'at least 1 character'), ('x' * (MAX_PROMPT_CHARS + 1), 'at most')],
)
def test_a_prompt_states_some_words_and_stays_under_the_bound(prompt: str, match: str):
    with pytest.raises(ValidationError, match=match):
        a_plan(tasks=[{'task_id': SPOONS, 'prompt': prompt}])


def test_only_a_task_node_states_a_prompt():
    with pytest.raises(ValidationError, match='prompt'):
        a_plan(prompt=A_PROMPT)
    with pytest.raises(ValidationError, match='prompt'):
        a_plan(endpoints=[{**BASELINE, 'prompt': A_PROMPT}, CANDIDATE])


# No assertion below may find this value in a rendering of a plan.
A_PASSWORD = 'the-registry-password'


@pytest.fixture
def password_file(tmp_path: Path) -> Path:
    """The file a caller names. It ends in a newline, as one written with `echo` does."""
    path = tmp_path / 'registry-password'
    path.write_text(f'{A_PASSWORD}\n')
    return path


@pytest.fixture
def credential(password_file: Path) -> dict:
    """What a request carries. A caller states the file, and `credential_from_file` reads it."""
    return {'username': 'a-reader', 'password': password_from_file(password_file)}


def an_image_endpoint(**over) -> dict:
    return {'name': 'policy', 'kind': 'image', 'wire': 'websocket', 'image': 'org/policy:v1', **over}


def a_plan_with(credential: dict) -> EvalPlan:
    return EvalPlan.model_validate({
        'request_type': PRIVATE,
        'eval': 'robolab.public_subset',
        'endpoints': [an_image_endpoint(image_credential=credential)],
    })


def test_an_image_endpoint_carries_a_credential_for_a_private_registry(credential: dict):
    endpoint = Endpoint.model_validate(an_image_endpoint(image_credential=credential))
    assert endpoint.image_credential is not None
    assert endpoint.image_credential.username == 'a-reader'
    assert endpoint.image_credential.plaintext_password() == A_PASSWORD


def test_an_entry_that_names_no_image_may_state_no_credential(credential: dict):
    with pytest.raises(ValidationError, match='names no image'):
        Endpoint.model_validate(remote('remote', image_credential=credential))
    with pytest.raises(ValidationError, match='names no image'):
        Endpoint.model_validate({'name': 'policy', 'image_credential': credential})


def test_a_per_task_entry_states_a_credential_for_the_image_it_names(credential: dict):
    assert 'image_credential' not in _PER_TASK_ONLY
    plan = EvalPlan.model_validate({
        'request_type': PRIVATE,
        'tasks': [{'task_id': SPOONS, 'endpoints': [an_image_endpoint(image_credential=credential)]}],
        'episodes_per_endpoint': 4,
    })
    entry = plan.tasks[0].endpoints[0] if plan.tasks[0].endpoints else None
    assert entry is not None and entry.image_credential is not None


def test_no_rendering_of_a_plan_carries_the_password(credential: dict):
    plan = a_plan_with(credential)
    assert A_PASSWORD not in repr(plan)
    assert A_PASSWORD not in str(plan)
    assert A_PASSWORD not in plan.model_dump_json()
    assert A_PASSWORD not in str(plan.model_dump())
    assert A_PASSWORD not in str(plan.model_dump(mode='json'))


def test_an_empty_half_of_a_credential_is_refused(credential: dict):
    with pytest.raises(ValidationError):
        Endpoint.model_validate(an_image_endpoint(image_credential={**credential, 'username': ''}))
    with pytest.raises(ValidationError):
        Endpoint.model_validate(an_image_endpoint(image_credential={'username': 'a-reader', 'password': ''}))


def test_a_password_file_naming_no_such_file_is_refused(tmp_path: Path):
    with pytest.raises(ValueError, match='names no file'):
        password_from_file(tmp_path / 'never-written')


def test_a_password_file_naming_a_directory_is_refused(tmp_path: Path):
    with pytest.raises(ValueError, match='names no file'):
        password_from_file(tmp_path)


def test_an_empty_password_file_is_refused(tmp_path: Path):
    empty = tmp_path / 'registry-password'
    empty.write_text('')
    with pytest.raises(ValueError, match='holds no password'):
        password_from_file(empty)


def test_a_password_file_of_only_whitespace_is_refused(tmp_path: Path):
    blank = tmp_path / 'registry-password'
    blank.write_text('  \n')
    with pytest.raises(ValueError, match='holds no password'):
        password_from_file(blank)


# Root reads and searches past every mode bit, so a mode cannot refuse it.
runs_as_root = pytest.mark.skipif(hasattr(os, 'geteuid') and os.geteuid() == 0, reason='root ignores file modes')


@runs_as_root
def test_a_password_file_nothing_may_read_is_refused(tmp_path: Path):
    unreadable = tmp_path / 'registry-password'
    unreadable.write_text('a-password\n')
    unreadable.chmod(0o000)
    try:
        with pytest.raises(ValueError, match='cannot be read'):
            password_from_file(unreadable)
    finally:
        unreadable.chmod(0o600)


@runs_as_root
def test_a_password_file_in_a_directory_nothing_may_search_is_refused(tmp_path: Path):
    closed = tmp_path / 'closed'
    closed.mkdir()
    (closed / 'registry-password').write_text('a-password\n')
    closed.chmod(0o000)
    try:
        with pytest.raises(ValueError, match='cannot be read'):
            password_from_file(closed / 'registry-password')
    finally:
        closed.chmod(0o700)


def test_the_password_keeps_the_spaces_at_its_own_edges(tmp_path: Path):
    padded = tmp_path / 'registry-password'
    padded.write_text('  a password with edges  \n')
    assert password_from_file(padded) == '  a password with edges  '


def test_a_file_with_no_trailing_newline_is_the_password_whole(tmp_path: Path):
    bare = tmp_path / 'registry-password'
    bare.write_text('no-newline-here')
    assert password_from_file(bare) == 'no-newline-here'


def test_a_windows_line_ending_goes_with_the_newline(tmp_path: Path):
    written_on_windows = tmp_path / 'registry-password'
    written_on_windows.write_bytes(b'a-password\r\n')
    assert password_from_file(written_on_windows) == 'a-password'


def test_a_tilde_path_is_read_from_the_home_it_names(tmp_path: Path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    (tmp_path / 'registry-password').write_text(f'{A_PASSWORD}\n')
    assert password_from_file(Path('~/registry-password')) == A_PASSWORD


def test_a_tilde_naming_no_user_is_refused():
    with pytest.raises(ValueError, match='names no home directory'):
        password_from_file(Path('~no-such-user-on-this-machine/registry-password'))


def test_a_request_refuses_a_credential_that_names_a_file(password_file: Path):
    # A request names no path: only a plan file reads one.
    with pytest.raises(ValidationError, match='password_file'):
        a_plan_with({'username': 'a-reader', 'password_file': str(password_file)})


def a_plan_file_with(credential: dict, *, on_task: dict | None = None) -> EvalPlan[EndpointFile]:
    task = (
        SPOONS if on_task is None else {'task_id': SPOONS, 'endpoints': [an_image_endpoint(image_credential=on_task)]}
    )
    return EvalPlan[EndpointFile].model_validate({
        'request_type': PRIVATE,
        'tasks': [task],
        'endpoints': [an_image_endpoint(image_credential=credential)],
        'episodes_per_endpoint': 2,
    })


@pytest.mark.parametrize('stated', [[], 1])
def test_a_plan_file_refuses_a_password_file_that_is_no_path(stated: object):
    with pytest.raises(ValidationError, match=r'image_credential\.password_file'):
        a_plan_file_with({'username': 'a-reader', 'password_file': stated})


def test_a_plan_file_refuses_a_password_it_states():
    with pytest.raises(ValidationError, match=r'image_credential\.password\n'):
        a_plan_file_with({'username': 'a-reader', 'password': A_PASSWORD})


def test_each_password_file_of_a_plan_is_read_into_its_credential(tmp_path: Path, password_file: Path):
    on_task = tmp_path / 'task-password'
    on_task.write_text('the-task-password\n')
    stated = a_plan_file_with(
        {'username': 'a-reader', 'password_file': str(password_file)},
        on_task={'username': 'a-reader', 'password_file': str(on_task)},
    )

    plan = plan_with_secrets_read(stated)

    task_endpoints = plan.tasks[0].endpoints
    assert task_endpoints is not None
    read = [plan.endpoints[0].image_credential, task_endpoints[0].image_credential]
    assert all(isinstance(credential, RegistryCredential) for credential in read)
    assert [credential.plaintext_password() for credential in read if credential is not None] == [
        A_PASSWORD,
        'the-task-password',
    ]
    assert plan.model_fields_set == stated.model_fields_set


def test_a_password_file_that_is_not_there_is_refused_at_its_credential(tmp_path: Path, password_file: Path):
    stated = a_plan_file_with(
        {'username': 'a-reader', 'password_file': str(password_file)},
        on_task={'username': 'a-reader', 'password_file': str(tmp_path / 'never-written')},
    )
    with pytest.raises(ValidationError, match=r'tasks\.0\.endpoints\.0\.image_credential\.password') as caught:
        plan_with_secrets_read(stated)
    assert A_PASSWORD not in str(caught.value)


def test_plan_of_image_carries_the_credential_onto_its_one_endpoint(password_file: Path):
    plan = plan_of_image(
        PolicyImage('org/policy:v1'),
        EvalRef('robolab.public_subset'),
        credential=credential_from_file('a-reader', password_file),
    )
    read = plan.endpoints[0].image_credential
    assert read is not None
    assert read.plaintext_password() == A_PASSWORD


def test_a_refused_endpoint_reports_no_password(credential: dict):
    with pytest.raises(ValidationError) as caught:
        Endpoint.model_validate(an_image_endpoint(spec='pi05-droid', image_credential=credential))
    error = caught.value
    assert A_PASSWORD not in str(error)
    assert A_PASSWORD not in repr(error)
    # The message survives the hidden input.
    assert 'the platform runs the image' in str(error)


def test_a_refused_plan_reports_no_password(credential: dict):
    with pytest.raises(ValidationError) as caught:
        EvalPlan.model_validate({
            'request_type': PRIVATE,
            'eval': 'robolab.public_subset',
            'endpoints': [an_image_endpoint(spec='pi05-droid', image_credential=credential)],
        })
    error = caught.value
    assert A_PASSWORD not in str(error)
    assert A_PASSWORD not in repr(error)
    assert 'endpoints.0' in str(error)


def test_a_python_dump_of_a_plan_holds_no_password(credential: dict):
    assert A_PASSWORD not in str(a_plan_with(credential).model_dump())


def test_the_wire_shape_reads_back_as_the_same_credential(credential: dict):
    """The platform validates a request as an `EvalPlan`, so what the send path dumps must be a plan
    this model accepts."""
    plan = a_plan_with(credential)
    sent = plan.model_dump(mode='json', context={REVEAL_SECRETS: True})

    received = EvalPlan.model_validate(sent)

    read = received.endpoints[0].image_credential
    assert read is not None
    assert read.plaintext_password() == A_PASSWORD


def test_only_the_send_path_serialises_the_password_as_itself(credential: dict):
    """The `REVEAL_SECRETS` context dumps the password as plaintext; every other dump
    masks it."""
    plan = a_plan_with(credential)
    sent = plan.model_dump(mode='json', context={REVEAL_SECRETS: True})
    assert sent['endpoints'][0]['image_credential'] == {'username': 'a-reader', 'password': A_PASSWORD}
    assert A_PASSWORD not in json.dumps(plan.model_dump(mode='json'))
    assert A_PASSWORD not in plan.model_dump_json()


# No assertion below may find this value, or the path of the file that holds it, in a rendering or a refusal.
A_TOKEN = 'the-endpoint-token'


@pytest.fixture
def token_file(tmp_path: Path) -> Path:
    """The file a plan names. It ends in a newline, as one written with `echo` does."""
    path = tmp_path / 'endpoint-token'
    path.write_text(f'{A_TOKEN}\n')
    return path


def a_plan_file_of(endpoints: list[dict]) -> EvalPlan[EndpointFile]:
    return EvalPlan[EndpointFile].model_validate({
        'request_type': PRIVATE,
        'tasks': [SPOONS],
        'endpoints': endpoints,
        'episodes_per_endpoint': 2,
    })


def a_plan_carrying(token: str) -> EvalPlan:
    return a_plan(endpoints=[remote('baseline', auth_token=token), CANDIDATE])


def test_a_plan_file_s_token_file_is_read_into_the_request(token_file: Path):
    plan = plan_with_secrets_read(a_plan_file_of([remote('baseline', auth_token_file=str(token_file))]))

    token = plan.endpoints[0].auth_token
    assert token is not None and token.get_secret_value() == A_TOKEN


def test_only_the_endpoint_that_states_a_token_carries_one(token_file: Path):
    stated = a_plan_file_of([remote('baseline', auth_token_file=str(token_file)), CANDIDATE])

    plan = plan_with_secrets_read(stated)

    first, second = plan.endpoints
    assert first.auth_token is not None and first.auth_token.get_secret_value() == A_TOKEN
    assert second.auth_token is None


def test_a_token_dumps_as_itself_only_on_the_send_path():
    plan = a_plan_carrying(A_TOKEN)

    sent = plan.model_dump(mode='json', context={REVEAL_SECRETS: True})

    assert sent['endpoints'][0]['auth_token'] == A_TOKEN
    assert A_TOKEN not in json.dumps(plan.model_dump(mode='json'))
    assert A_TOKEN not in plan.model_dump_json()
    assert A_TOKEN not in str(plan.model_dump())
    assert A_TOKEN not in repr(plan)
    assert A_TOKEN not in str(plan)
    received = EvalPlan.model_validate(sent).endpoints[0].auth_token
    assert received is not None and received.get_secret_value() == A_TOKEN


@pytest.mark.parametrize('context', [None, {REVEAL_SECRETS: True}])
def test_a_plan_with_no_token_dumps_no_token_field(context: dict | None):
    sent = a_plan().model_dump(mode='json', context=context)
    assert not any('auth_token' in entry for entry in sent['endpoints'])
    stated = a_plan_file_of([BASELINE]).model_dump(mode='json', context=context)
    assert not any('auth_token_file' in entry for entry in stated['endpoints'])


@pytest.mark.parametrize(
    'entry',
    [
        {'name': 'pi05', 'kind': 'served', 'spec': 'pi05-droid', 'wire': 'grpc'},
        an_image_endpoint(),
        {'name': 'baseline'},
        {'name': 'local', 'wire': 'websocket_unix', 'address': {'uds': '/run/policy.sock', 'path': SESSION}},
        {
            'name': 'modal',
            'wire': 'modal_websocket_tls',
            'address': {'host': 'h.example', 'port': 443, 'path': SESSION},
        },
    ],
    ids=['served', 'image', 'bare label', 'websocket_unix', 'modal_websocket_tls'],
)
def test_a_token_is_refused_where_the_platform_cannot_present_it(token_file: Path, entry: dict):
    with pytest.raises(ValidationError, match='bearer token') as caught:
        EndpointFile.model_validate({**entry, 'auth_token_file': str(token_file)})
    assert str(token_file) not in str(caught.value)
    with pytest.raises(ValidationError, match='bearer token') as caught:
        Endpoint.model_validate({**entry, 'auth_token': A_TOKEN})
    assert A_TOKEN not in str(caught.value)


@pytest.mark.parametrize(
    'wire, address',
    [
        ('websocket', {'host': 'h.example', 'port': 8000, 'path': SESSION}),
        ('grpc', {'host': 'h.example', 'port': 8001, 'path': SESSION}),
        ('roboarena', {'host': 'h.example', 'port': 8000}),
    ],
)
def test_a_token_is_taken_on_a_wire_with_no_tls(token_file: Path, wire: str, address: dict):
    entry = {'name': 'baseline', 'wire': wire, 'address': address, 'auth_token_file': str(token_file)}
    assert EndpointFile.model_validate(entry).states_a_token


def test_a_plan_file_refuses_a_token_it_states():
    with pytest.raises(ValidationError, match=r'endpoints\.0\.auth_token\n') as caught:
        a_plan_file_of([remote('baseline', auth_token=A_TOKEN)])
    assert A_TOKEN not in str(caught.value)


def test_a_request_refuses_a_token_that_names_a_file(token_file: Path):
    # A request names no path: only a plan file reads one.
    with pytest.raises(ValidationError, match='auth_token_file'):
        a_plan(endpoints=[remote('baseline', auth_token_file=str(token_file))])


def a_token_file_holding(tmp_path: Path, text: str) -> Path:
    path = tmp_path / 'endpoint-token'
    path.write_text(text)
    return path


@pytest.mark.parametrize(
    ('held', 'refusal'),
    [
        ('', 'empty'),
        ('a token\n', 'outside visible ASCII'),
        ('a\ttoken', 'outside visible ASCII'),
        ('a\ntoken\n', 'outside visible ASCII'),
        ('t' * (MAX_BEARER_TOKEN_LENGTH + 1), f'longer than {MAX_BEARER_TOKEN_LENGTH}'),
    ],
    ids=['empty', 'space', 'tab', 'line feed', 'too long'],
)
def test_a_token_file_that_holds_no_valid_token_is_refused(tmp_path: Path, held: str, refusal: str):
    path = a_token_file_holding(tmp_path, held)
    with pytest.raises(ValueError, match=refusal) as caught:
        token_from_file(path)
    assert str(path) not in str(caught.value)
    if held:
        assert held.strip() not in str(caught.value)


@pytest.mark.parametrize('token', ['', 'a token', 'a\ttoken', 'a\ntoken', 't' * (MAX_BEARER_TOKEN_LENGTH + 1)])
def test_a_request_refuses_a_token_outside_the_valid_set(token: str):
    with pytest.raises(ValidationError) as caught:
        a_plan_carrying(token)
    if token:
        assert token not in str(caught.value)


def test_a_token_file_that_is_not_there_is_refused(tmp_path: Path):
    with pytest.raises(ValueError, match='names no file') as caught:
        token_from_file(tmp_path / 'never-written')
    assert str(tmp_path) not in str(caught.value)
    with pytest.raises(ValueError, match='names no file'):
        token_from_file(tmp_path)


def test_the_longest_token_of_visible_ascii_is_read_whole(tmp_path: Path):
    longest = ('!~' + 'a-Token.0' * MAX_BEARER_TOKEN_LENGTH)[:MAX_BEARER_TOKEN_LENGTH]
    path = a_token_file_holding(tmp_path, f'{longest}\n')

    assert token_from_file(path) == longest
    assert a_plan_carrying(longest).endpoints[0].auth_token is not None


def test_a_token_file_that_is_not_there_is_refused_at_its_endpoint(tmp_path: Path):
    stated = a_plan_file_of([remote('baseline', auth_token_file=str(tmp_path / 'never-written'))])
    with pytest.raises(ValidationError, match=r'endpoints\.0\.auth_token') as caught:
        plan_with_secrets_read(stated)
    assert str(tmp_path) not in str(caught.value)


def test_a_plan_states_its_request_type():
    with pytest.raises(ValidationError, match='request_type'):
        EvalPlan.model_validate({'tasks': [SPOONS], 'endpoints': [BASELINE], 'episodes_per_endpoint': 1})
    plan = a_plan()
    assert isinstance(plan.request_type, PrivateEval) and plan.request_type.org == 'acme'
    assert plan.request_type.kind is RequestType.private_eval
    assert EvalPlan.model_validate(plan.model_dump(mode='json')) == plan


def test_a_competition_plan_names_an_eval_and_states_no_tasks():
    with pytest.raises(ValidationError, match='nebius_competition plan names an eval'):
        a_plan(request_type={'type': 'nebius_competition'})
    with pytest.raises(ValidationError, match='org'):
        a_plan(request_type={'type': 'nebius_competition', 'org': 'acme'})


@pytest.mark.parametrize('entry', [_IMAGE_ENTRY, _SERVED_ENTRY])
def test_a_competition_plan_states_no_session_limit(entry: dict[str, str]):
    limited = {**entry, 'max_concurrent_sessions': 1}
    with pytest.raises(
        ValidationError, match=f'nebius_competition plan states max_concurrent_sessions on {entry["name"]}'
    ):
        EvalPlan.model_validate({
            'request_type': {'type': 'nebius_competition'},
            'eval': 'molmo.x',
            'endpoints': [limited],
        })


@pytest.mark.parametrize('entry', [_IMAGE_ENTRY, _SERVED_ENTRY])
def test_a_competition_plan_states_no_retries_per_episode(entry: dict[str, str]):
    with pytest.raises(ValidationError, match=f'nebius_competition plan states retries_per_episode on {entry["name"]}'):
        EvalPlan.model_validate({
            'request_type': {'type': 'nebius_competition'},
            'eval': 'molmo.x',
            'endpoints': [{**entry, 'retries_per_episode': 2}],
        })


@pytest.mark.parametrize('entry', [_IMAGE_ENTRY, _SERVED_ENTRY])
def test_a_private_plan_of_a_named_eval_states_a_session_limit_on_its_endpoint(entry: dict[str, str]):
    plan = EvalPlan.model_validate({
        'request_type': PRIVATE,
        'eval': 'molmo.x',
        'endpoints': [{**entry, 'max_concurrent_sessions': 1}],
    })
    assert plan.endpoints[0].max_concurrent_sessions == 1


def test_an_image_plan_is_a_competition_run_unless_it_names_an_org():
    image = PolicyImage('org/policy:v1')
    assert isinstance(plan_of_image(image, EvalRef('molmo.x')).request_type, NebiusCompetition)
    private = plan_of_image(image, EvalRef('molmo.x'), org=OrgSlug('acme')).request_type
    assert isinstance(private, PrivateEval) and private.org == 'acme'


@pytest.mark.parametrize('mode', ['python', 'json'])
def test_a_plan_without_a_trial_sample_omits_it_from_its_dump(mode):
    plan = plan_of_image(PolicyImage('org/policy:v1'), EvalRef('molmo.x'))
    assert plan.sample is None
    assert 'sample' not in plan.model_dump(mode=mode)


def test_a_plan_serialization_schema_describes_its_fields():
    schema = EvalPlan.model_json_schema(mode='serialization')
    assert schema['additionalProperties'] is False
    properties = schema['properties']
    assert properties.keys() == EvalPlan.model_fields.keys()
    assert properties['endpoints']['type'] == 'array'
    assert properties['sample']['anyOf'] == [{'$ref': '#/$defs/Sample'}, {'type': 'null'}]


def test_a_sample_of_a_named_eval_survives_a_round_trip():
    plan = plan_of_image(PolicyImage('org/policy:v1'), EvalRef('molmo.x'), sample=Sample(percent=10, seed=7))
    assert EvalPlan.model_validate_json(plan.model_dump_json()).sample == Sample(percent=10, seed=7)


@pytest.mark.parametrize('sizes', [{}, {'count': 5, 'percent': 10}], ids=['neither', 'both'])
def test_a_sample_states_its_size_as_a_count_or_a_percent(sizes: dict):
    with pytest.raises(ValidationError, match='exactly one of the two'):
        Sample.model_validate({'seed': 7, **sizes})


def test_a_layout_set_of_a_named_eval_survives_a_round_trip():
    plan = a_plan(tasks=[], eval='robodojo.x', layout_set=1)
    assert plan.model_dump(mode='json')['layout_set'] == 1
    assert EvalPlan.model_validate_json(plan.model_dump_json()) == plan


def test_a_plan_with_no_layout_set_leaves_it_out_of_its_dump():
    assert 'layout_set' not in a_plan(tasks=[], eval='robodojo.x').model_dump(mode='json')


@pytest.mark.parametrize('layout_set', [-1, True, '1', 1.5, [0, 1]])
def test_a_plan_refuses_a_layout_set_that_is_no_set_number(layout_set: object):
    with pytest.raises(ValidationError, match='layout_set'):
        a_plan(tasks=[], eval='robodojo.x', layout_set=layout_set)


def test_a_plan_that_states_its_tasks_takes_no_layout_set():
    with pytest.raises(ValidationError, match='only a plan that names an eval takes one'):
        a_plan(layout_set=0)


def test_a_plan_that_states_its_tasks_takes_no_sample():
    with pytest.raises(ValidationError, match='a sample draws from the trials of the eval a plan names'):
        a_plan(sample={'count': 1})


@pytest.mark.parametrize(
    'other', [{'eval': 'fake.smoke', 'tasks': []}, {'request_type': {'type': 'nebius_competition'}}]
)
def test_dagger_requires_a_private_plan_with_explicit_tasks(other: dict[str, Any]):
    with pytest.raises(ValidationError, match='DAgger needs a private plan with explicit tasks'):
        a_plan(**other, dagger=True)


@pytest.mark.parametrize('option', ['true', 1, {'address': 'example.org'}])
def test_a_dagger_request_takes_only_a_boolean(option):
    with pytest.raises(ValidationError, match='dagger'):
        EvalPlan.model_validate({
            'request_type': PRIVATE,
            'endpoints': [remote('base')],
            'tasks': [SPOONS],
            'episodes_per_endpoint': 1,
            'dagger': option,
        })


@pytest.mark.parametrize(
    'over',
    [
        {'endpoints': [remote('person', teleop='remote')]},
        {'tasks': [{'task_id': SPOONS, 'endpoints': [remote('person', teleop='rig_operator')]}]},
        {
            'endpoints': [remote('person', teleop='remote')],
            'tasks': [{'task_id': SPOONS, 'endpoints': [{'name': 'person'}]}],
        },
    ],
    ids=['plan', 'task', 'reference'],
)
def test_a_human_cannot_be_the_endpoint_of_a_model_correction(over):
    a_plan(**over)
    with pytest.raises(ValidationError, match='DAgger needs model endpoints'):
        a_plan(**over, dagger=True, dagger_operator='remote')


@pytest.mark.parametrize('operator', list(members_by_slug(TeleopOperator)))
def test_a_dagger_plan_names_the_headset_wearer_separately_from_its_models(operator):
    plan = a_plan(dagger=True, dagger_operator=operator)
    assert plan.model_dump(mode='json')['dagger_operator'] == operator
    assert 'dagger_operator' not in a_plan(dagger=True).model_dump(mode='json')
    assert 'dagger_operator' not in a_plan().model_dump(mode='json')


@pytest.mark.parametrize('option', [None, False])
def test_only_an_attended_plan_can_name_a_correction_operator(option):
    with pytest.raises(ValidationError, match='dagger_operator requires'):
        a_plan(dagger=option, dagger_operator='remote')


@pytest.mark.parametrize('operator', [True, 1, 'partner', ''])
def test_the_correction_operator_must_name_who_wears_the_headset(operator):
    with pytest.raises(ValidationError, match='dagger_operator'):
        a_plan(dagger=True, dagger_operator=operator)


def a_resume(**over) -> EvalPlan:
    fields = {'request_type': PRIVATE, 'eval': 'molmo.x', 'endpoints': [_IMAGE_ENTRY], 'resumes': '2a'}
    return EvalPlan.model_validate({**fields, **over})


def test_a_private_plan_of_a_named_eval_resumes_a_run_by_its_id():
    plan = a_resume()
    assert plan.resumes == SubmissionId(0x2A)
    assert EvalPlan.model_validate_json(plan.model_dump_json()).resumes == SubmissionId(0x2A)
    assert plan.model_dump(mode='json')['resumes'] == '2a'


@pytest.mark.parametrize('mode', ['python', 'json'])
def test_a_plan_that_resumes_no_run_omits_the_field_from_its_dump(mode: str):
    assert 'resumes' not in plan_of_image(PolicyImage('org/policy:v1'), EvalRef('molmo.x')).model_dump(mode=mode)


def test_a_resume_states_its_retries_per_episode():
    plan = a_resume(endpoints=[{**_IMAGE_ENTRY, 'retries_per_episode': 2}])
    assert plan.resumes is not None and plan.endpoints[0].retries_per_episode == 2


def test_a_competition_plan_resumes_no_run():
    with pytest.raises(ValidationError, match='a nebius_competition plan resumes the run 2a'):
        a_resume(request_type={'type': 'nebius_competition'})


def test_a_plan_that_states_its_tasks_resumes_a_failed_rig_plan():
    plan = a_plan(resumes='2a')
    assert plan.resumes == SubmissionId(0x2A)
    assert EvalPlan.model_validate_json(plan.model_dump_json()).resumes == SubmissionId(0x2A)


def test_a_sampled_plan_resumes_no_run():
    with pytest.raises(ValidationError, match='states a sample and resumes the run 2a'):
        a_resume(sample={'count': 5})


def test_a_resume_names_the_run_by_its_hex_id():
    with pytest.raises(ValidationError, match='resumes'):
        a_resume(resumes='not-hex')
