"""`positronic eval run` with a plan file: the plan is filed with the platform, over a stub transport."""

import json
from pathlib import Path

import pytest
from platform_client import routes
from platform_client.enums import RigShape, TeleopOperator
from platform_client.ids import SubmissionId
from positronic_evals.slug import members_by_slug

from positronic.cli.account.gateway import CommandFailed, Fault
from positronic.cli.conftest import KEY, runs_of_four
from positronic.cli.eval.plan import given, read_plan
from positronic.cli.eval.run import run

SPOONS = 'eight-spoons-into-grey-tote'
FILED = {'submission_id': '2a', 'status': 'pending'}
BASELINE = {'host': 'baseline.example', 'port': 443, 'path': '/api/v1/session'}


def a_plan_file(directory: Path, name: str, payload: str) -> str:
    path = directory / name
    path.write_text(payload)
    return str(path)


PLAN_YAML = f"""
request_type:
  type: private_eval
  org: acme
tasks:
  - {SPOONS}
endpoints:
  - name: baseline
    wire: websocket_tls
    address: {{host: baseline.example, port: 443, path: /api/v1/session}}
episodes_per_endpoint: 4
"""

PLAN_JSON = json.dumps({
    'request_type': {'type': 'private_eval', 'org': 'acme'},
    'tasks': [SPOONS],
    'endpoints': [{'name': 'baseline', 'wire': 'websocket_tls', 'address': BASELINE}],
    'episodes_per_endpoint': 4,
})


@pytest.mark.parametrize(('name', 'payload'), [('plan.yaml', PLAN_YAML), ('plan.json', PLAN_JSON)])
def test_a_plan_file_is_filed_whole(platform, run_command, tmp_path: Path, capsys, name: str, payload: str):
    platform.answer(FILED)

    filed = run_command(run, from_file=a_plan_file(tmp_path, name, payload))

    # Returned as well as printed, so a caller holding the function has the id without scraping stdout.
    assert filed.submission_id == SubmissionId(0x2A)
    assert platform.request.url.path == routes.SUBMISSIONS_CREATE
    assert platform.request.headers['authorization'] == f'Bearer {KEY}'
    assert platform.body['episodes_per_endpoint'] == 4
    assert 'dagger' not in platform.body
    assert [task['task_id'] for task in platform.body['tasks']] == [SPOONS]
    assert [(entry['wire'], entry['address']) for entry in platform.body['endpoints']] == [
        ('websocket_tls', {**BASELINE, 'query': ''})
    ]
    assert json.loads(capsys.readouterr().out)['submission_id'] == '2a'


REAL_SHAPES = [slug for slug, shape in members_by_slug(RigShape).items() if shape.is_real_robot]
OPERATORS = [None, *members_by_slug(TeleopOperator)]
# Each shape and each operator are in one case at least. The full product checks no other path.
SHAPE_OPERATOR_PAIRS = [
    (REAL_SHAPES[i % len(REAL_SHAPES)], OPERATORS[i % len(OPERATORS)])
    for i in range(max(len(REAL_SHAPES), len(OPERATORS)))
]


@pytest.mark.parametrize(('shape', 'operator'), SHAPE_OPERATOR_PAIRS)
def test_a_dagger_plan_keeps_one_model_endpoint_and_one_count(platform, run_command, tmp_path: Path, shape, operator):
    platform.answer(FILED)
    plan = PLAN_YAML + f'rig_shape: {shape}\ndagger: true\n'
    if operator is not None:
        plan += f'dagger_operator: {operator}\n'
    run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', plan))
    assert platform.body.get('dagger_operator') == operator
    assert 'teleop' not in platform.body['endpoints'][0]
    assert platform.body['rig_shape'] == shape

    assert platform.body['dagger'] is True
    assert platform.body['episodes_per_endpoint'] == 4
    assert [entry['name'] for entry in platform.body['endpoints']] == ['baseline']


def test_a_plan_file_s_scene_seed_is_filed_with_the_plan(platform, run_command, tmp_path: Path):
    platform.answer(FILED)
    seeded = PLAN_YAML.replace(f'  - {SPOONS}\n', f'  - {{task_id: {SPOONS}, scene_seed: scene-b}}\n')

    run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', seeded + 'scene_seed: scene-a\n'))

    assert platform.body['scene_seed'] == 'scene-a'
    assert platform.body['tasks'][0]['scene_seed'] == 'scene-b'


def test_a_plan_file_naming_a_url_is_refused_before_it_is_filed(platform, run_command, tmp_path: Path):
    by_url = PLAN_YAML.replace(
        '    wire: websocket_tls\n    address: {host: baseline.example, port: 443, path: /api/v1/session}\n',
        '    url: wss://baseline.example/api/v1/session\n',
    )
    with pytest.raises(SystemExit, match='names a url'):
        run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', by_url))
    assert platform.seen is None


def test_a_plan_file_giving_a_key_twice_is_refused(platform, run_command, tmp_path: Path):
    # A YAML reader keeps the last of two equal keys, so the count the author meant would be lost.
    twice = PLAN_YAML + 'episodes_per_endpoint: 40\n'
    with pytest.raises(SystemExit, match="'episodes_per_endpoint' is given twice"):
        run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', twice))


def test_a_transaction_key_beside_a_plan_file_is_filed_with_the_plan(platform, run_command, tmp_path: Path):
    platform.answer(FILED)

    run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', PLAN_YAML), transaction_key='round-1')

    assert platform.body['transaction_key'] == 'round-1'


def test_a_plan_file_carrying_a_transaction_key_takes_no_flag(platform, run_command, tmp_path: Path):
    keyed = PLAN_YAML + 'transaction_key: round-1\n'
    with pytest.raises(SystemExit, match='carries transaction_key; drop --transaction-key'):
        run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', keyed), transaction_key='round-2')
    assert platform.seen is None


def test_an_alias_beside_a_plan_file_is_filed_with_the_plan(platform, run_command, tmp_path: Path):
    platform.answer(FILED)

    run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', PLAN_YAML), alias='nightly')

    assert platform.body['alias'] == 'nightly'


def test_a_plan_file_carrying_an_alias_takes_no_flag(platform, run_command, tmp_path: Path):
    named = PLAN_YAML + 'alias: nightly\n'
    with pytest.raises(SystemExit, match='carries alias; drop --alias'):
        run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', named), alias='other')
    assert platform.seen is None


def test_a_plan_file_beside_a_policy_image_is_refused(platform, run_command, tmp_path: Path):
    # The platform runs an eval of its own by name, so it has no plan file to read.
    named = a_plan_file(tmp_path, 'plan.yaml', PLAN_YAML)
    with pytest.raises(SystemExit, match='a platform run has no --from-file'):
        run_command(run, from_file=named, policy_image='org/p:v1')
    assert platform.seen is None


@pytest.mark.parametrize('eval', ['fake.smoke', 'plan.yaml'])
def test_an_eval_beside_a_plan_file_is_refused(platform, run_command, tmp_path: Path, eval: str):
    # A name and a second file alike: the file carries the whole plan, and `--eval` would be dropped.
    named = a_plan_file(tmp_path, 'plan.yaml', PLAN_YAML)
    with pytest.raises(SystemExit, match='carries the whole plan; drop --eval'):
        run_command(run, from_file=named, eval=named if eval == 'plan.yaml' else eval)
    assert platform.seen is None


def test_a_file_that_is_not_a_plan_names_the_field(platform, run_command, tmp_path: Path):
    with pytest.raises(SystemExit, match='episodes_per_endpoint'):
        run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', f'tasks: [{SPOONS}]\n'), org='acme')
    assert platform.seen is None


def test_a_file_that_reads_as_neither_yaml_nor_json_says_so(platform, run_command, tmp_path: Path):
    with pytest.raises(SystemExit, match='neither YAML nor JSON'):
        run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', 'tasks: [a\n  - ]]]\n'))
    assert platform.seen is None


# No run of this appears in a temp path or in the words a refusal is built from, so a match is the
# password and nothing else. It repeats its own start so a secret scanner reads it as a fixture.
REGISTRY_PASSWORD = 'Zx9QvT7Zx9Qv'


# Each puts the password somewhere PyYAML quotes what it read: on the error's mark, or inside the
# message as the alias, anchor, tag or repeated key it could not resolve.
BROKEN_CREDENTIALS = {
    'given twice': f'      password: {REGISTRY_PASSWORD}\n      password: {REGISTRY_PASSWORD}\n',
    'a tab before the value': f'      password:\t{REGISTRY_PASSWORD}\n',
    'an unclosed quote': f'      password: "{REGISTRY_PASSWORD}\n',
    'a flow sequence left open': f'      password: [{REGISTRY_PASSWORD}\n',
    'an undefined alias': f'      password: *{REGISTRY_PASSWORD}\n',
    'a duplicate anchor': f'      password: &{REGISTRY_PASSWORD} x\n      other: &{REGISTRY_PASSWORD} y\n',
    'an unknown tag': f'      password: !{REGISTRY_PASSWORD} x\n',
    'a tag carrying a URI escape': f"      password: !a%22b'{REGISTRY_PASSWORD} x\n",
    'a repeated mapping key': f'      password:\n        {REGISTRY_PASSWORD}: a\n        {REGISTRY_PASSWORD}: b\n',
}


def a_plan_with_a_broken_credential(how: str) -> str:
    """A plan carrying a password a caller pasted into it, where the parser would quote it back.

    A plan names a password file, so this is a caller's mistake. The refusal still prints none of it.
    """
    broken = BROKEN_CREDENTIALS[how]
    return (
        f'tasks:\n  - {SPOONS}\nendpoints:\n  - name: baseline\n'
        '    image: registry.example/policy:v1\n    image_credential:\n      username: reader\n'
        f'{broken}episodes_per_endpoint: 4\n'
    )


@pytest.mark.parametrize('how', sorted(BROKEN_CREDENTIALS))
def test_a_malformed_plan_prints_no_part_of_its_registry_password(platform, run_command, tmp_path: Path, how: str):
    # A refusal is built from this file's own words and a position, so no run of the password can
    # reach it. Four characters catch a partial echo that a search for the whole string would miss.
    payload = a_plan_with_a_broken_credential(how)
    with pytest.raises(SystemExit) as refusal:
        run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', payload))
    message = str(refusal.value)
    assert not [
        run_of_the_password for run_of_the_password in runs_of_four(REGISTRY_PASSWORD) if run_of_the_password in message
    ]
    assert platform.seen is None


def test_a_password_pasted_as_its_file_is_not_printed(platform, run_command, tmp_path: Path):
    payload = a_plan_with_credentials(a_credential_naming(REGISTRY_PASSWORD))
    with pytest.raises(SystemExit, match=r'image_credential\.password: .*names no file') as refusal:
        run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', payload))
    message = str(refusal.value)
    assert not [
        run_of_the_password for run_of_the_password in runs_of_four(REGISTRY_PASSWORD) if run_of_the_password in message
    ]
    assert platform.seen is None


def test_a_malformed_plan_still_says_where_the_fault_is(platform, run_command, tmp_path: Path):
    # The redaction keeps the position: a refusal naming no line sends the author hunting.
    payload = a_plan_with_a_broken_credential('given twice')
    with pytest.raises(SystemExit, match=r'line \d+, column \d+'):
        run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', payload))


def test_a_scalar_where_a_plan_lists_its_tasks_is_refused(platform, run_command, tmp_path: Path):
    payload = f'tasks: 1\nendpoints:\n  - name: baseline\n    url: {BASELINE}\nepisodes_per_endpoint: 4\n'
    with pytest.raises(SystemExit, match='tasks: Input should be a valid list'):
        run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', payload))
    assert platform.seen is None


def a_plan_with_credentials(on_plan: str, on_task: str | None = None) -> str:
    """A plan whose image endpoint states `on_plan` as its credential, and whose task states `on_task`."""

    def endpoint(credential: str, indent: str) -> str:
        lines = [
            '- name: private',
            '  kind: image',
            '  wire: websocket',
            '  image: registry.example/policy:v1',
            '  image_credential:',
        ]
        lines += [f'    {line}' for line in credential.splitlines()]
        return ''.join(f'{indent}{line}\n' for line in lines)

    task = (
        f'  - {SPOONS}\n'
        if on_task is None
        else f'  - task_id: {SPOONS}\n    endpoints:\n' + endpoint(on_task, '      ')
    )
    request_type = 'request_type:\n  type: private_eval\n  org: acme\n'
    return f'{request_type}tasks:\n{task}endpoints:\n{endpoint(on_plan, "  ")}episodes_per_endpoint: 4\n'


def a_credential_naming(password_file: Path | str) -> str:
    return f'username: reader\npassword_file: {password_file}'


def test_a_plan_file_sends_the_password_each_of_its_files_holds(platform, run_command, tmp_path: Path):
    platform.answer(FILED)
    on_plan = tmp_path / 'plan-password'
    on_plan.write_text(f'{REGISTRY_PASSWORD}\n')
    on_task = tmp_path / 'task-password'
    on_task.write_text('the-task-password\n')

    run_command(
        run,
        from_file=a_plan_file(
            tmp_path, 'plan.yaml', a_plan_with_credentials(a_credential_naming(on_plan), a_credential_naming(on_task))
        ),
    )

    body = platform.body
    assert body['endpoints'][0]['image_credential'] == {'username': 'reader', 'password': REGISTRY_PASSWORD}
    assert body['tasks'][0]['endpoints'][0]['image_credential'] == {
        'username': 'reader',
        'password': 'the-task-password',
    }


@pytest.mark.parametrize('stated', ['[]', '1'])
def test_a_password_file_that_is_no_path_is_refused(platform, run_command, tmp_path: Path, stated: str):
    payload = a_plan_with_credentials(a_credential_naming(stated))
    with pytest.raises(SystemExit, match=r'image_credential\.password_file: Input is not a valid path'):
        run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', payload))
    assert platform.seen is None


def test_a_plan_file_stating_a_password_is_refused_at_it(platform, run_command, tmp_path: Path):
    payload = a_plan_with_credentials(f'username: reader\npassword: {REGISTRY_PASSWORD}')
    with pytest.raises(SystemExit, match=r'image_credential\.password: Extra inputs are not permitted') as refusal:
        run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', payload))
    assert REGISTRY_PASSWORD not in str(refusal.value)
    assert platform.seen is None


def test_a_password_file_under_no_such_home_is_refused(platform, run_command, tmp_path: Path):
    payload = a_plan_with_credentials(a_credential_naming('~no-such-user-on-this-machine/registry-password'))
    with pytest.raises(SystemExit, match='names no home directory'):
        run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', payload))
    assert platform.seen is None


def test_a_password_file_that_is_not_there_is_refused_at_its_credential(platform, run_command, tmp_path: Path):
    on_plan = tmp_path / 'plan-password'
    on_plan.write_text(f'{REGISTRY_PASSWORD}\n')
    payload = a_plan_with_credentials(a_credential_naming(on_plan), a_credential_naming(tmp_path / 'never-written'))
    with pytest.raises(
        SystemExit, match=r'tasks\.0\.endpoints\.0\.image_credential\.password: .*names no file'
    ) as refusal:
        run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', payload))
    assert REGISTRY_PASSWORD not in str(refusal.value)
    assert platform.seen is None


# No run of this appears in a temp path or in the words a refusal is built from. It repeats its own start so a
# secret scanner reads it as a fixture.
ENDPOINT_TOKEN = 'Qw8NpZ3Qw8Np'


def a_plan_file_stating(directory: Path, token_line: str) -> Path:
    """A plan file whose one remote endpoint states `token_line`."""
    assert PLAN_YAML.count('    address:') == 1
    payload = PLAN_YAML.replace('    address:', f'    {token_line}\n    address:')
    return Path(a_plan_file(directory, 'plan.yaml', payload))


def test_read_plan_reads_the_token_file_into_the_plan(tmp_path: Path):
    token_file = tmp_path / 'endpoint-token'
    token_file.write_text(f'{ENDPOINT_TOKEN}\n')

    plan = read_plan(a_plan_file_stating(tmp_path, f'auth_token_file: {token_file}'))

    token = plan.endpoints[0].auth_token
    assert token is not None and token.get_secret_value() == ENDPOINT_TOKEN


def test_a_plan_file_sends_the_token_its_file_holds(platform, run_command, tmp_path: Path):
    platform.answer(FILED)
    token_file = tmp_path / 'endpoint-token'
    token_file.write_text(f'{ENDPOINT_TOKEN}\n')

    run_command(run, from_file=str(a_plan_file_stating(tmp_path, f'auth_token_file: {token_file}')))

    assert platform.body['endpoints'][0]['auth_token'] == ENDPOINT_TOKEN


@pytest.mark.parametrize('held', [None, '', 'a token with spaces\n'], ids=['absent', 'empty', 'not a token'])
def test_a_token_file_that_gives_no_token_is_a_usage_fault(tmp_path: Path, held: str | None):
    token_file = tmp_path / 'endpoint-token'
    if held is not None:
        token_file.write_text(held)
    with pytest.raises(CommandFailed, match=r'endpoints\.0\.auth_token: ') as refusal:
        read_plan(a_plan_file_stating(tmp_path, f'auth_token_file: {token_file}'))
    assert refusal.value.fault is Fault.USAGE
    message = str(refusal.value)
    assert str(token_file) not in message
    assert 'with spaces' not in message


def test_a_plan_file_stating_a_token_is_refused_at_it(tmp_path: Path):
    with pytest.raises(CommandFailed, match=r'endpoints\.0\.auth_token: Extra inputs are not permitted') as refusal:
        read_plan(a_plan_file_stating(tmp_path, f'auth_token: {ENDPOINT_TOKEN}'))
    assert refusal.value.fault is Fault.USAGE
    message = str(refusal.value)
    assert not [run_of_the_token for run_of_the_token in runs_of_four(ENDPOINT_TOKEN) if run_of_the_token in message]


def test_a_plan_file_naming_the_sim_rig_shape_is_refused_with_the_shapes_it_takes(tmp_path: Path):
    with pytest.raises(
        CommandFailed, match=r"rig_shape: .*'franka', 'yam', 'molmospaces', 'robolab', 'abc', 'trossen' or 'yam_d405'"
    ) as refusal:
        read_plan(Path(a_plan_file(tmp_path, 'plan.yaml', f'rig_shape: sim\n{PLAN_YAML}')))
    assert refusal.value.fault is Fault.USAGE


def test_a_plan_file_that_is_not_there_names_it(platform, run_command, tmp_path: Path):
    with pytest.raises(SystemExit, match='absent.yaml'):
        run_command(run, from_file=str(tmp_path / 'absent.yaml'))
    assert platform.seen is None


@pytest.mark.parametrize(
    'elsewhere',
    [
        {'timing': True},
        {'output_dir': '/tmp/x'},
        {'inference_charge': 'server'},
        {'sample_count': 5},
        {'policy_query': 'horizon_sec=0.5'},
        {'min_vram_gb': 48},
    ],
)
def test_a_rig_run_refuses_what_only_another_place_can_mean(platform, run_command, tmp_path: Path, elsewhere: dict):
    with pytest.raises(SystemExit, match='a rig run has no'):
        run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', PLAN_YAML), **elsewhere)
    assert platform.seen is None


@pytest.mark.parametrize('switch', [{'timing': False}, {'inference_charge': 'wall'}])
def test_a_rig_run_takes_a_switch_stated_at_what_it_already_does(platform, run_command, tmp_path: Path, switch: dict):
    # A switch stated at what a rig run already does reads as one left at its default, so the rig
    # takes it.
    platform.answer(FILED)

    run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', PLAN_YAML), **switch)

    assert platform.request.url.path == routes.SUBMISSIONS_CREATE


def test_a_run_naming_no_policy_is_told_the_three_places(platform, run_command):
    with pytest.raises(SystemExit, match='--policy is required'):
        run_command(run)
    assert platform.seen is None


@pytest.mark.parametrize(('value', 'is_given'), [(None, False), (False, True), (0, True), ('', True), (True, True)])
def test_a_flag_is_given_unless_it_is_unset(value: object, is_given: bool):
    assert given(value) is is_given


def test_a_rig_run_states_the_org_it_runs_for(platform, run_command, tmp_path: Path):
    platform.answer(FILED)
    bare = PLAN_YAML.replace('request_type:\n  type: private_eval\n  org: acme\n', '')
    run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', bare), org='other')
    assert platform.body['request_type'] == {'type': 'private_eval', 'org': 'other'}
    with pytest.raises(SystemExit, match='drop --org'):
        run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', PLAN_YAML), org='other')


def test_an_empty_org_is_refused_in_one_line(platform, run_command, tmp_path: Path):
    bare = PLAN_YAML.replace('request_type:\n  type: private_eval\n  org: acme\n', '')
    with pytest.raises(SystemExit, match=r'plan\.yaml: .*org'):
        run_command(run, from_file=a_plan_file(tmp_path, 'plan.yaml', bare), org='')
    assert platform.seen is None


EXAMPLE_PLANS = sorted((Path(__file__).resolve().parents[2] / 'examples').glob('*_plan.yaml'))


@pytest.mark.parametrize('path', EXAMPLE_PLANS, ids=lambda path: path.name)
def test_an_example_plan_states_a_preset_and_a_cap_for_every_task(path: Path):
    # The platform refuses a rig plan whose task resolves no preset or no cap at any level.
    plan = read_plan(path, org='acme')
    for task in plan.tasks:
        assert (task.policy_preset or plan.policy_preset) is not None, task.task_id
        assert (task.cap_per_episode_sec or plan.cap_per_episode_sec) is not None, task.task_id
