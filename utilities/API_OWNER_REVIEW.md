# API owner review

The `API owner review` check finds the changes in a pull request that need an approval from an API owner.
`api_owner_review.toml` names the owners and the guarded code. The check reads the pull request head and its
merge base with `main` as git data, and parses the Python files with `ast`. It does not run the code.

## What the check finds

- **A guarded class changes.** A public method is added, removed, or has a changed signature or body. A
  dunder method is public. A field (an annotated class attribute, such as a dataclass field) is added, removed,
  or has a changed type or default, or the fields have a changed order. A class decorator, a base or a class
  keyword changes, such as `@dataclass` to `@dataclass(frozen=True)` or a removed `ABC` base. A docstring, a
  comment or the layout is not a change.
- **A new subclass.** A class subclasses a root in `new_subclasses_of`, directly or through other classes, in
  any module. The check follows imports, re-exports and aliases such as `Policy = Processor[...]`. When a
  module binds a name more than once, in any scope, the check follows each binding. A class that was a
  subclass in the same file at the merge base is not new. A base that is not a name, such as a call, is not
  followed.
- **A guarded file changes.** The path matches a glob in `guarded_paths`, such as `pimm/*`. The check's own
  files are in this list, so a change that weakens the check needs an approval too.
- **A Python file does not parse.** The check cannot read it, so an owner must.

A path that matches `exempt_paths` never needs an approval: tests, `tests/` directories and
`positronic/vendors/`.

## The verdict

The check passes when it finds nothing. When it finds something, it passes when an owner approved the
current head commit, or when the author is an owner. An approval of an earlier commit does not count. Each
owner's latest approval, request for changes or dismissal is their verdict. Otherwise the check fails and
posts one comment that lists the findings. Later runs update that comment.

A review runs the check again. On a pull request from a fork, run the check again from the Checks tab.

## Before you change a guarded API

The guarded APIs are the core that every robot, model and eval uses. Each one states its contract in its own
document: `Codec` and `Processor` in `positronic/policy/DESIGN.md`, the eval dataclasses in
`positronic/eval/__init__.py`, and pimm in `pimm/README.md`. Read that contract first. Then do these steps:

1. Write the problem and the planned change. Agree on them with an API owner before you write the code. A call is
   faster than a review.
2. Look for a way that keeps the guarded API as it is: a parameter of an existing class, a composition with `|` or
   `&`, a transport or a signal that exists, or code outside the core, such as a vendor module or a driver. Use it
   if it does the work.
3. For each finding that stays, write in the pull request body the problem it solves, and why the current API
   cannot solve it.

An owner refuses these shapes:

- **A second source for a value or a decision**, as the rule `second-source` of `CODE_RULES.md` says. For example,
  the run connects one instruction source to `harness.instruction`, and `Embodiment` carries no instruction. A server
  decides what it predicts, and the local stack decides how the robot acts on it.
- **A wider contract for one feature**, as the rule `widened-contract` says. Add no method to `Codec` or `Processor`
  for one feature. Make a variant a constructor argument, and compose codecs with `|` and `&`.
- **A command that only holds the last target.** In pimm, no command keeps the last command, so a policy yields an
  empty `Step`.
- **Compatibility code in a core class.** An old wire format lives in `positronic/policy/compatibility.py`.

A Claude Code hook, `utilities/claude_hooks/advise_api_owner_review.py`, gives this advice when an agent edits a
guarded file. When an agent opens a pull request or marks one ready, the hook runs the check on `HEAD` and shows the
findings to the agent.

## Extend the lists

Edit `api_owner_review.toml`:

- add a class to `guarded_classes` or `new_subclasses_of` as `module:Class`, for example
  `positronic.policy.base:Processor`;
- add `module:*dataclasses` to `guarded_classes` to guard each top-level dataclass of a module, for example
  `positronic.eval:*dataclasses`. A new dataclass in that module, or a class that stops being a dataclass, is
  a finding;
- add a file or a directory to `guarded_paths` as a glob, for example `positronic/policy/base.py` or
  `positronic/dataset/*`. A `*` also matches a `/`;
- add a GitHub login to `owners`.

A change to this file needs an owner approval. `test_each_class_in_the_config_exists_in_this_repository`
fails when a listed class is not in the repository.

Run the check on a local branch:

```bash
python3 utilities/check_api_owner_review.py --base origin/main --head HEAD
```
