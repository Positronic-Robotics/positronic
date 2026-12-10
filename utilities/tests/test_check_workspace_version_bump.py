"""The gate that keeps each workspace member's code, its version, and the root's pin on it in step."""

from pathlib import PurePosixPath

import pytest

from utilities import check_workspace_version_bump as gate

CLIENT, EVALS, WIRE, MODEL_SERVER, VOCABULARY, POLICY = gate.MEMBERS


def test_a_later_version_is_later():
    assert gate.is_later_version('0.1.0', '0.2.0', CLIENT.manifest)
    assert gate.is_later_version('0.1.0', '0.1.1', CLIENT.manifest)
    assert gate.is_later_version('0.9.0', '0.10.0', CLIENT.manifest)  # numeric, so 10 is not read as older than 9


def test_an_unchanged_or_backwards_version_is_not_later():
    assert not gate.is_later_version('0.2.0', '0.2.0', CLIENT.manifest)
    assert not gate.is_later_version('0.2.0', '0.1.0', CLIENT.manifest)


def test_a_padded_zero_is_the_same_version():
    # packaging reads 1.0 and 1.0.0 as one version, so a release "bumped" that way ships as its
    # predecessor and `skip-existing` skips it.
    assert not gate.is_later_version('1.0', '1.0.0', CLIENT.manifest)
    assert not gate.is_later_version('1.0.0', '1.0', CLIENT.manifest)


def test_pre_releases_order_the_way_the_index_orders_them():
    # PEP 440, which a hand-rolled tuple gets backwards in both directions: a release candidate
    # PRECEDES its release, and rc10 FOLLOWS rc2.
    assert gate.is_later_version('1.0rc1', '1.0', CLIENT.manifest)
    assert not gate.is_later_version('1.0', '1.0rc1', CLIENT.manifest)
    assert gate.is_later_version('1.0rc2', '1.0rc10', CLIENT.manifest)
    assert not gate.is_later_version('1.0rc10', '1.0rc2', CLIENT.manifest)


def test_a_version_the_index_could_not_read_fails_closed():
    with pytest.raises(SystemExit):
        gate.is_later_version('0.1.0', 'not-a-version', CLIENT.manifest)


def test_the_declared_version_is_read_from_a_manifest():
    assert gate.declared_version('[project]\nname = "x"\nversion = "0.3.1"\n') == '0.3.1'
    assert gate.declared_version('[project]\nname = "x"\n') is None
    # Parsed, so only `[project].version` is the project's own: a version under a tool's section is
    # that tool's, and to a text scan both read the same.
    assert gate.declared_version('[project]\nname = "x"\n\n[tool.bumper]\nversion = "9.9.9"\n') is None


def test_a_base_side_manifest_that_does_not_parse_abstains():
    # The base's copy is one this gate cannot judge, and an unjudgeable base has never blocked a
    # commit: `check` prints a NOTE and skips, so an offline or shallow checkout stays workable.
    assert gate.declared_version('[project\nname = "x"\n') is None


def test_this_repositorys_own_manifest_that_does_not_parse_fails_closed():
    # Named as guarded, it is the file the gate protects: present and unreadable is corrupt, not
    # absent, and reading it as "no version declared" would skip the bump check on a broken client.
    with pytest.raises(SystemExit):
        gate.declared_version('[project\nname = "x"\n', guarded=CLIENT.manifest)


def manifest(*dependencies: str, trailing: str = '') -> str:
    """A root manifest declaring these dependencies, and whatever else the case needs after them."""
    listed = ''.join(f'    "{entry}",\n' for entry in dependencies)
    return f'[project]\nname = "positronic"\nversion = "0.2.1"\ndependencies = [\n{listed}{trailing}]\n'


def test_the_root_pin_is_read_from_a_dependency_list():
    assert gate.pinned_version(manifest('positronic-platform-client==0.1.0', 'httpx'), CLIENT.distribution) == '0.1.0'
    assert (
        gate.pinned_version(manifest('httpx', 'positronic-platform-client == 2.10.3'), CLIENT.distribution) == '2.10.3'
    )
    # The name is matched as a distribution, so the spelling variants an index treats as one match.
    assert gate.pinned_version(manifest('Positronic_Platform_Client==0.1.0'), CLIENT.distribution) == '0.1.0'


def test_a_relaxed_or_absent_pin_reads_as_no_pin():
    # Read as absent, and `check` treats that as a FAILURE rather than a reason to skip: deleting
    # the pin reaches the same stale-or-incompatible install as letting it lag.
    assert gate.pinned_version(manifest('httpx', 'pydantic>=2'), CLIENT.distribution) is None
    assert gate.pinned_version(manifest('positronic-platform-client'), CLIENT.distribution) is None
    assert gate.pinned_version(manifest('positronic-platform-client>=0.1.0'), CLIENT.distribution) is None
    assert gate.pinned_version(manifest('positronic-platform-client>=0.1.0,==0.1.0'), CLIENT.distribution) is None


def test_a_conditional_pin_is_no_pin():
    # A marker that is false on every supported interpreter installs the client nowhere, while the
    # CLI imports `platform_client` unconditionally — so a fresh install fails at startup.
    assert (
        gate.pinned_version(manifest("positronic-platform-client==0.2.0; python_version < '3'"), CLIENT.distribution)
        is None
    )
    assert (
        gate.pinned_version(manifest("positronic-platform-client==0.2.0; python_version >= '3'"), CLIENT.distribution)
        is None
    )
    assert gate.pinned_version(manifest('positronic-platform-client==0.2.0'), CLIENT.distribution) == '0.2.0'


def test_a_deleted_dependency_left_behind_as_a_comment_is_no_pin():
    # The shape a deletion actually leaves: the line commented out rather than removed. Scanned as
    # text it reads as a live pin, which passes the missing-dependency case this gate exists to
    # refuse — so the dependency list is parsed, where a comment does not exist at all.
    left_behind = manifest('httpx', trailing='    # "positronic-platform-client==0.1.0",\n')
    assert gate.pinned_version(left_behind, CLIENT.distribution) is None


def test_a_manifest_that_does_not_parse_fails_closed():
    # Present and unreadable is a corrupt guarded file, not an absence to skip past.
    with pytest.raises(SystemExit):
        gate.pinned_version('[project\nname = "positronic"\n', CLIENT.distribution)


def test_only_shipped_paths_under_the_client_demand_a_bump():
    paths = [
        PurePosixPath('client/platform_client/responses.py'),
        PurePosixPath('client/README.md'),
        PurePosixPath('positronic/cli/eval/submit.py'),
        PurePosixPath('pyproject.toml'),
    ]
    # The README ships in the wheel but cannot change what an install runs; the two paths outside
    # `client/` belong to the root distribution, which carries its own version.
    assert gate.shipped_changes(paths, CLIENT) == [PurePosixPath('client/platform_client/responses.py')]


def test_a_client_test_counts_as_shipped():
    # It sits inside the package directory, so two revisions behind one version would differ.
    test = PurePosixPath('client/platform_client/tests/test_models.py')
    assert gate.shipped_changes([test], CLIENT) == [test]


def test_the_wire_pin_is_read_beside_the_client_pin():
    root = manifest('positronic-platform-client==0.8.4', 'positronic-wire==0.1.0')
    assert gate.pinned_version(root, CLIENT.distribution) == '0.8.4'
    assert gate.pinned_version(root, WIRE.distribution) == '0.1.0'


def test_a_change_under_one_member_is_that_members_alone():
    wire, readme, client = (
        PurePosixPath('wire/positronic_wire/grpc.py'),
        PurePosixPath('wire/README.md'),
        PurePosixPath('client/platform_client/routes.py'),
    )
    assert gate.shipped_changes([wire, readme, client], WIRE) == [wire]
    assert gate.shipped_changes([wire, readme, client], CLIENT) == [client]


def test_a_sibling_directory_sharing_the_prefix_is_not_the_member():
    assert gate.shipped_changes([PurePosixPath('wireless/x.py'), PurePosixPath('wire.py')], WIRE) == []


def test_model_server_changes_require_its_own_version_and_pin():
    source = PurePosixPath('model_server/positronic_model_server/serialization.py')
    assert gate.shipped_changes([source], MODEL_SERVER) == [source]
    assert gate.shipped_changes([source], WIRE) == []
    assert gate.pinned_version(manifest('positronic-model-server==0.1.0'), MODEL_SERVER.distribution) == '0.1.0'


def test_policy_changes_require_its_own_version_and_pin():
    source = PurePosixPath('policy/positronic_policy/executor.py')
    assert gate.shipped_changes([source], POLICY) == [source]
    assert gate.shipped_changes([source], MODEL_SERVER) == []
    assert gate.pinned_version(manifest('positronic-policy==0.1.0'), POLICY.distribution) == '0.1.0'
