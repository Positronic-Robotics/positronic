"""Descriptions are ordinary JSON data, independent of the component implementation."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from positronic_model_server.spec import (
    ARGS,
    LATEST,
    NAME,
    PAR,
    SEQ,
    VERSION,
    component,
    parallel,
    resolve_params,
    sequence,
    validate,
)


def test_changes_only_server_declaration_and_restore_with_only_the_standard_library():
    subprocess.run(
        [
            sys.executable,
            '-E',
            '-S',
            '-c',
            """from positronic_model_server.changes_only import RetainedFields
fields = RetainedFields(['goal_image'])
spec = fields.client_spec(comparators={'goal_image': 'array_equal'})
assert spec['args']['comparators'] == {'goal_image': 'array_equal'}
fields.restore({'goal_image': b'image'})
assert fields.restore({}) == {'goal_image': b'image'}
""",
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
    )


# rules-allow: hardcoded-keys — the test pins the existing client's description grammar.
def test_composition_uses_the_client_wire_format():
    spec = sequence(component('scheduler', version=2, fps=20), parallel(component('left'), component('right')))
    assert json.loads(json.dumps(spec)) == {
        'seq': [
            {'name': 'scheduler', 'version': 2, 'args': {'fps': 20}},
            {
                'par': [
                    {'name': 'left', 'version': 'latest', 'args': {}},
                    {'name': 'right', 'version': 'latest', 'args': {}},
                ]
            },
        ]
    }


def test_omitted_versions_request_latest():
    saved = json.loads(json.dumps(component('vendor-owned')))
    validate(saved)
    assert saved[VERSION] == LATEST


@pytest.mark.parametrize('version', [LATEST, 1, 17])
def test_explicit_versions_survive_json_and_validation(version):
    saved = json.loads(json.dumps(component('vendor-owned', version=version)))
    validate(saved)
    assert saved[VERSION] == version


def test_arguments_are_normalized_to_json():
    arguments = {'offsets': (-0.1, 0), 'nested': {'values': [1, None, True]}}
    spec = component('vendor-owned', **arguments)
    assert spec[ARGS] == json.loads(json.dumps(arguments))
    arguments['nested']['values'].append(3)
    assert spec[ARGS]['nested']['values'] == [1, None, True]


@pytest.mark.parametrize('value', [object(), float('inf'), float('nan')])
def test_non_json_arguments_fail_at_construction(value):
    with pytest.raises((TypeError, ValueError)):
        component('vendor-owned', value=value)


@pytest.mark.parametrize('version', [0, -1, True, '1', 'newest', None])
def test_invalid_versions_are_rejected(version):
    with pytest.raises(ValueError, match='positive integer'):
        component('vendor-owned', version=version)


@pytest.mark.parametrize('compose', [sequence, parallel])
def test_empty_composition_is_rejected(compose):
    with pytest.raises(ValueError):
        compose()


@pytest.mark.parametrize(
    'node',
    [
        {},
        {SEQ: []},
        {PAR: []},
        {SEQ: [component('x')], NAME: 'x'},
        {NAME: 'x', VERSION: False},
        {NAME: 'chunked_schedule', VERSION: None},
        {NAME: 'x', ARGS: []},
        {NAME: 'x', ARGS: {'value': float('nan')}},
    ],
)
def test_invalid_description_structure_is_rejected(node):
    with pytest.raises(ValueError):
        validate(node)


def test_structural_validation_does_not_need_a_component_registry():
    validate(sequence(component('unknown-vendor-component', version=17), parallel(component('another'))))


def test_validation_preserves_unversioned_wire_descriptions():
    node = {NAME: 'chunked_schedule', ARGS: {'fps': 20}}
    validate(node)
    assert VERSION not in node


def test_parameter_resolution_refuses_unknown_names_and_copies_defaults():
    defaults = {'options': {'steps': [1, 2]}, 'fps': 20}
    effective = resolve_params(defaults, {'fps': 10})
    effective['options']['steps'].append(3)
    assert defaults['options']['steps'] == [1, 2]
    assert effective['fps'] == 10
    with pytest.raises(ValueError, match='Unknown session parameters'):
        resolve_params(defaults, {'typo': 1})
