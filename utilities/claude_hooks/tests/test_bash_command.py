import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bash_command  # noqa: E402
from bash_command import Invocation, Tool  # noqa: E402

START = Path('/start')


def parse(cmd, **kwargs):
    return bash_command.parse_invocations(cmd, START, path_exists=lambda path: True, **kwargs)


@pytest.mark.parametrize('separator', ['\n', ' \n', '\n\n', ' # a comment\n', '# a comment\n'])
def test_a_command_on_the_next_line_runs_in_the_directory_of_a_cd_before_it(separator):
    assert parse(f'cd /repo{separator}git push origin HEAD') == [
        Invocation(Tool.GIT, ['push', 'origin', 'HEAD'], Path('/repo'))
    ]


def test_each_line_is_a_command_of_its_own():
    assert parse('git status\ngh pr create --fill\n') == [
        Invocation(Tool.GIT, ['status'], START),
        Invocation(Tool.GH, ['pr', 'create', '--fill'], START),
    ]


def test_a_newline_inside_quotes_does_not_end_the_command():
    assert parse('git commit -m "one\ntwo" --amend') == [
        Invocation(Tool.GIT, ['commit', '-m', 'one\ntwo', '--amend'], START)
    ]


def test_a_quoted_heredoc_body_is_text():
    assert parse("cat <<'EOF' > notes.md\ngit push origin main\nEOF\ngit status") == [
        Invocation(Tool.GIT, ['status'], START)
    ]


def test_an_unquoted_heredoc_body_is_read_as_commands_unless_the_parse_drops_it():
    cmd = 'cat <<EOF > notes.md\ngit push origin main\nEOF\ngit status'
    assert Invocation(Tool.GIT, ['push', 'origin', 'main'], START) in parse(cmd)
    assert parse(cmd, dropped_heredocs=bash_command.ANY_HEREDOC) == [Invocation(Tool.GIT, ['status'], START)]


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
    assert parse(cmd, dropped_heredocs=opener) == [Invocation(Tool.GIT, ['status'], START)]


@pytest.mark.parametrize('opening', ['<<E"O"F', "<<'EOF'x", '<<\\EOF'])
def test_a_heredoc_delimiter_that_the_parse_cannot_read_leaves_the_body_as_commands(opening):
    cmd = f'cat {opening}\ngit push origin main\nEOF\ngit status'
    assert Invocation(Tool.GIT, ['push', 'origin', 'main'], START) in parse(
        cmd, dropped_heredocs=bash_command.ANY_HEREDOC
    )


@pytest.mark.parametrize('opener', [bash_command.QUOTED_HEREDOC, bash_command.ANY_HEREDOC])
def test_a_here_string_opens_no_heredoc(opener):
    cmd = "cat <<< 'EOF'\ngit push origin main\nEOF"
    assert Invocation(Tool.GIT, ['push', 'origin', 'main'], START) in parse(cmd, dropped_heredocs=opener)


@pytest.mark.parametrize(
    'text',
    [
        '"Use <<EOF for input"',
        "'Use <<EOF for input'",
        "$'it\\'s <<EOF here'",
        '$((1 <<EOF))',
        '${x:- <<EOF }',
        '"${x:-"Use <<EOF here"}"',
        '# <<EOF',
        "# don't\necho 'Use <<EOF for input'",
    ],
    ids=[
        'double-quote',
        'single-quote',
        'ansi-c-quote',
        'arithmetic',
        'parameter',
        'quote-in-parameter-in-quote',
        'comment',
        'apostrophe-in-comment',
    ],
)
def test_a_heredoc_opener_that_the_shell_reads_as_text_drops_no_line(text):
    cmd = f"printf '%s' {text} > body.md\ngh pr create --body-file body.md\nEOF"
    assert bash_command.strip_heredoc_bodies(cmd, bash_command.ANY_HEREDOC) == cmd


def test_a_heredoc_body_with_no_terminator_drops_no_line():
    cmd = "cat <<'EOF'\ngit push origin main"
    assert bash_command.strip_heredoc_bodies(cmd) == cmd


def test_a_heredoc_in_a_command_substitution_in_double_quotes_has_its_body_dropped():
    cmd = "git commit -m \"$(cat <<'EOF'\nWe don't git push origin main\nEOF\n)\"\ngit status"
    assert bash_command.strip_heredoc_bodies(cmd) == 'git commit -m "$(cat <<\'EOF\'\n)"\ngit status'


def test_a_heredoc_body_starts_after_the_line_that_a_backslash_continues():
    cmd = "cat <<'EOF' \\\n> body.md\ngit push origin main\nEOF\ngit status"
    assert bash_command.strip_heredoc_bodies(cmd) == "cat <<'EOF' \\\n> body.md\ngit status"


@pytest.mark.parametrize(
    'opening, body',
    [('<<EOF', 'E\\\nOF'), ("<<'EOF'", 'E\\\nOF\nEOF'), ('<<EOF', 'E\\\\\nOF\nEOF')],
    ids=['unquoted', 'quoted', 'escaped-backslash'],
)
def test_a_backslash_at_the_end_of_a_line_of_an_unquoted_heredoc_body_joins_the_next_line(opening, body):
    cmd = f'cat {opening}\n{body}\ngh pr create --fill'
    assert bash_command.strip_heredoc_bodies(cmd, bash_command.ANY_HEREDOC) == f'cat {opening}\ngh pr create --fill'


def test_no_line_after_a_heredoc_delimiter_that_the_parse_cannot_read_is_dropped():
    cmd = "cat <<\\EOF\n<<'X'\nEOF\ngit push origin main\nX"
    assert bash_command.strip_heredoc_bodies(cmd) == cmd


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


@pytest.mark.parametrize(
    'cmd, values',
    [
        ('gh pr create --fill', []),
        ('GH_REPO=owner/repo gh pr create --fill', ['owner/repo']),
        ("export G''H_REPO=owner/repo; gh pr ready", ['owner/repo']),
        ("cat > body.md <<'EOF'\nGH_REPO=owner/repo\nEOF\ngh pr create --body-file body.md", []),
        ('GH_REPO=owner/repo gh pr create --title "x', [bash_command.SUBST]),
    ],
)
def test_gh_repo_values_reads_each_assignment_of_the_variable(cmd, values):
    assert bash_command.gh_repo_values(cmd) == values
