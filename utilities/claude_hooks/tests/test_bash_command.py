import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bash_command  # noqa: E402
from bash_command import Invocation, Tool  # noqa: E402


def parse(cmd, **kwargs):
    return bash_command.parse_invocations(cmd, '/start', path_exists=lambda path: True, **kwargs)


@pytest.mark.parametrize('separator', ['\n', ' \n', '\n\n', ' # a comment\n', '# a comment\n'])
def test_a_command_on_the_next_line_runs_in_the_directory_of_a_cd_before_it(separator):
    assert parse(f'cd /repo{separator}git push origin HEAD') == [
        Invocation(Tool.GIT, ['push', 'origin', 'HEAD'], '/repo')
    ]


def test_each_line_is_a_command_of_its_own():
    assert parse('git status\ngh pr create --fill\n') == [
        Invocation(Tool.GIT, ['status'], '/start'),
        Invocation(Tool.GH, ['pr', 'create', '--fill'], '/start'),
    ]


def test_a_newline_inside_quotes_does_not_end_the_command():
    assert parse('git commit -m "one\ntwo" --amend') == [
        Invocation(Tool.GIT, ['commit', '-m', 'one\ntwo', '--amend'], '/start')
    ]


def test_a_quoted_heredoc_body_is_text():
    assert parse("cat <<'EOF' > notes.md\ngit push origin main\nEOF\ngit status") == [
        Invocation(Tool.GIT, ['status'], '/start')
    ]


def test_an_unquoted_heredoc_body_is_read_as_commands_unless_the_parse_drops_it():
    cmd = 'cat <<EOF > notes.md\ngit push origin main\nEOF\ngit status'
    assert Invocation(Tool.GIT, ['push', 'origin', 'main'], '/start') in parse(cmd)
    assert parse(cmd, dropped_heredocs=bash_command.ANY_HEREDOC) == [Invocation(Tool.GIT, ['status'], '/start')]


@pytest.mark.parametrize(
    'opener, opening',
    [
        (bash_command.ANY_HEREDOC, '<<PR-BODY'),
        (bash_command.ANY_HEREDOC, "<<-'PR-BODY'"),
        (bash_command.QUOTED_HEREDOC, '<<"PR-BODY"'),
    ],
    ids=['any-unquoted', 'any-quoted', 'quoted'],
)
def test_a_heredoc_body_ends_at_a_delimiter_that_is_not_a_name(opener, opening):
    cmd = f'cat {opening} > body.md\ngit push origin main\nPR-BODY\ngit status'
    assert parse(cmd, dropped_heredocs=opener) == [Invocation(Tool.GIT, ['status'], '/start')]


@pytest.mark.parametrize('opening', ['<<E"O"F', "<<'EOF'x", '<<\\EOF'])
def test_a_heredoc_delimiter_that_the_parse_cannot_read_leaves_the_body_as_commands(opening):
    cmd = f'cat {opening}\ngit push origin main\nEOF\ngit status'
    assert Invocation(Tool.GIT, ['push', 'origin', 'main'], '/start') in parse(
        cmd, dropped_heredocs=bash_command.ANY_HEREDOC
    )


@pytest.mark.parametrize('opener', [bash_command.QUOTED_HEREDOC, bash_command.ANY_HEREDOC])
def test_a_here_string_opens_no_heredoc(opener):
    cmd = "cat <<< 'EOF'\ngit push origin main\nEOF"
    assert Invocation(Tool.GIT, ['push', 'origin', 'main'], '/start') in parse(cmd, dropped_heredocs=opener)


@pytest.mark.parametrize(
    'words, other',
    [
        (['pr', 'create', '--fill'], ['--fill']),
        (['-R', 'owner/repo', 'pr', 'create', '--fill'], ['-R', 'owner/repo', '--fill']),
        (['pr', '--repo', 'owner/repo', 'create'], ['--repo', 'owner/repo']),
        (['--repo=owner/repo', 'pr', 'create', 'extra'], ['--repo=owner/repo', 'extra']),
    ],
)
def test_gh_command_reads_the_command_words_past_a_repository_flag(words, other):
    assert bash_command.gh_command(words, depth=2) == (['pr', 'create'], other)
