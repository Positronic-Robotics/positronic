"""Fail a change that makes a struct a near-copy of another struct, in this tree or in another tree.

A pair passes when one struct carries `# NOLINT(dup_struct): <reason>` with the name of the other, or when the list
names it as a twin that waits for clean-up. The list only shrinks, and the change that adds the list lists only
the pairs that match at its base. An entry covers no struct that the change alters, and a pair leaves the list only
when it no longer matches or one of its structs marks it. A file that git sees renamed keeps its structs: they compare
with the file at its old path, and the list names the new path.

Usage, in a git checkout:
  check_struct_twins.py --base REF [--direct] [--tree PATH[@REV]]... [--list FILE]   # the pairs the range creates
  check_struct_twins.py [--tree PATH[@REV]]... [--list FILE] FILE...                  # the pairs FILE creates vs HEAD
  --tree PATH   also index the checkout at PATH; with @REV, also judge its changes since REV
  --list FILE   TOML: a [[pair]] for each twin, with `structs` (two `repo:path:Class` refs) and a `reason`
  exit 0 no finding; exit 1 a new pair, or a new or stale entry of the list
  a new pair with no struct in this checkout only warns, since only the tree of its structs can mark it
"""

import argparse
import math
import sys
import tomllib
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from utilities.struct_twins import RULE, Ref, Struct, Tree, files_at, git_answer, git_paths, marked, score

MIN_SCORE = 0.8


class Pair(NamedTuple):
    changed: Struct
    other: Struct
    score: float
    shared: frozenset[str]


def base_rev(base: str | None, cwd: Path) -> str | None:
    """The merge base of `base` with HEAD (and MERGE_HEAD in a merge), HEAD without a base, or None where none is."""
    if base is None:
        return 'HEAD'
    merging = git_answer('rev-parse', '--verify', '--quiet', 'MERGE_HEAD', cwd=cwd) is not None
    found = git_answer('merge-base', base, 'HEAD', *(['MERGE_HEAD'] if merging else []), cwd=cwd)
    return found.decode().strip() if found else None


def changed_files(base: str, direct: bool, cwd: Path) -> list[PurePosixPath]:
    rev = [base, 'HEAD'] if direct else [f'{base}...HEAD']
    return git_paths('diff', '--name-only', '-z', '--diff-filter=d', *rev, cwd=cwd)


def repo_path(path: str, cwd: Path) -> PurePosixPath:
    """`path` as the repository at `cwd` spells it; a path outside the repository as it came."""
    try:
        return PurePosixPath((cwd / path).resolve().relative_to(cwd.resolve()))
    except ValueError:
        return PurePosixPath(path)


def twins(text: str, name: str) -> list[frozenset[Ref]]:
    """The pairs of the list. An entry that does not name two structs and a reason is an error."""
    pairs = []
    for entry in tomllib.loads(text).get('pair', []):
        try:
            refs = frozenset(Ref.parse(ref) for ref in entry.get('structs', []))
        except ValueError as error:
            raise SystemExit(f'{name}: {error}: {entry}') from error
        if len(refs) != 2 or not str(entry.get('reason', '')).strip():
            raise SystemExit(f'{name}: an entry needs two different `structs` and a `reason`: {entry}')
        pairs.append(refs)
    return pairs


def new_pairs(now: dict[Ref, Struct], then: dict[Ref, Struct], weight: dict[str, float]) -> list[Pair]:
    """Each pair that matches now and did not match at the base, with a struct that is new or scores otherwise."""
    holders: dict[str, list[Ref]] = {}
    for s in now.values():
        for name in s.fields:
            holders.setdefault(name, []).append(s.ref)
    found: dict[frozenset[Ref], Pair] = {}
    for s in now.values():
        old = then.get(s.ref)
        if old is not None and old.shape == s.shape:
            continue
        # A pair shares two names at least, so only the structs that hold two of these names can pair.
        near = Counter(ref for name in s.fields for ref in holders[name])
        for other in (now[ref] for ref, n in near.items() if n >= 2 and ref != s.ref):
            value, shared = score(s, other, weight)
            if value < MIN_SCORE or marked(s, other):
                continue
            old_other = then.get(other.ref)
            if old is None or old_other is None or score(old, old_other, weight)[0] < MIN_SCORE:
                found.setdefault(frozenset({s.ref, other.ref}), Pair(s, other, value, shared))
    return [found[refs] for refs in sorted(found, key=sorted)]


def entry_line(list_name: str, refs: frozenset[Ref], what: str) -> str:
    return f'{list_name}: {RULE}: the pair {[str(ref) for ref in sorted(refs)]} {what}'


def report(lines: list[str]) -> int:
    for line in lines:
        print(line)
    if lines:
        print(f'\n{len(lines)} finding(s).')
    return 1 if lines else 0


STALE = 'no longer matches; remove its entry'
NOT_AT_BASE = 'does not match at the base; the change that adds the list lists only the pairs of the base'
TOUCHED = 'covers a struct that the change alters; remove the entry, and use one type or mark the pair'
DROPPED = 'leaves the list, but it still matches; use one type or mark the pair'
RENAMED = 'names a file that the change renames to {}; write the new path'


def check(trees: list[Tree], listed: list[frozenset[Ref]], base: list[frozenset[Ref]] | None, list_name: str) -> int:
    """Report each new pair, and each entry that the change adds, that covers a struct the change alters, or that
    leaves the list while its pair still matches.

    `base` is the list at the base, None where the change adds the list: each entry of a new list must match at the
    base. Only a change that alters a class, adds the list or removes an entry can make or shelter a pair, so only then
    are the trees read whole.
    """
    by_tree = {tree.name: tree for tree in trees}

    def moved(refs: frozenset[Ref]) -> frozenset[Ref]:
        """`refs` with the path that each file has now: an entry follows a file that the change renames."""
        return frozenset(by_tree[ref.tree].moved(ref) if ref.tree in by_tree else ref for ref in refs)

    def judged(pairs: list[frozenset[Ref]]) -> list[frozenset[Ref]]:
        """The pairs of `pairs` whose trees this run reads: an entry of another tree is not judged."""
        return [refs for refs in pairs if all(ref.tree in by_tree for ref in refs)]

    lines = [
        entry_line(list_name, refs, RENAMED.format(' and '.join(sorted(new))))
        for refs in listed
        if (new := {str(ref.path) for ref in moved(refs) - refs})
    ]
    listed = [moved(refs) for refs in listed]
    base = None if base is None else [moved(refs) for refs in base]
    dropped = [] if base is None else judged([refs for refs in base if refs not in listed])
    added = [] if base is None else [refs for refs in listed if refs not in base]
    lines += [entry_line(list_name, refs, 'is new here; the list only shrinks') for refs in added]
    if base is not None and not dropped and not any(tree.touched() for tree in trees):
        for refs in judged(listed):
            if not all(ref.name in {raw.name for raw in by_tree[ref.tree].classes(ref.path)} for ref in refs):
                lines.append(entry_line(list_name, refs, STALE))
        return report(lines)
    now = {ref: s for tree in trees for ref, s in tree.structs(tree.files).items()}
    then = {ref: s for tree in trees for ref, s in tree.structs_at_rev().items()}
    counts = Counter(name for s in now.values() for name in s.fields)
    weight = {name: math.log((len(now) + 1) / (n + 0.5)) for name, n in counts.items()}
    subject = trees[0].name
    for s, other, value, shared in new_pairs(now, then, weight):
        if frozenset({s.ref, other.ref}) in listed:
            continue
        where = s.ref.path if s.ref.tree == subject else f'{s.ref.tree}:{s.ref.path}'
        pair = (
            f'{s.ref.name} has the fields of {other.ref.tree}:{other.ref.path}:{other.line} '
            f'{other.ref.name} (shared: {", ".join(sorted(shared))}; score {value:.2f})'
        )
        if subject in (s.ref.tree, other.ref.tree):
            lines.append(f'{where}:{s.line}: {RULE}: {pair}')
        else:
            owners = ' and '.join(sorted({s.ref.tree, other.ref.tree}))
            print(
                f'::warning title={RULE}::{where}:{s.line}: {pair}. '
                f'Neither struct is in {subject}, so {owners} must mark or fix the pair.'
            )

    def matches(refs: frozenset[Ref], structs: dict[Ref, Struct]) -> bool:
        a, b = (structs.get(ref) for ref in sorted(refs))
        return a is not None and b is not None and score(a, b, weight)[0] >= MIN_SCORE

    for refs in judged(listed):
        if base is None and not matches(refs, then):
            lines.append(entry_line(list_name, refs, NOT_AT_BASE))
        # Like a new pair, a listed pair is scored again only where the change alters one of its structs.
        if any(ref not in now or ref not in then or then[ref].shape != now[ref].shape for ref in refs):
            lines.append(entry_line(list_name, refs, TOUCHED if matches(refs, now) else STALE))
    for refs in dropped:
        a, b = (now.get(ref) for ref in sorted(refs))
        if matches(refs, now) and not marked(a, b):
            lines.append(entry_line(list_name, refs, DROPPED))
    return report(lines)


def list_entries(listing: Path, rev: str | None, cwd: Path) -> tuple[list[frozenset[Ref]], list[frozenset[Ref]] | None]:
    """The pairs of the list, and those of the list at the base: None where the change adds the list.

    A list of another checkout is the same at the base."""
    listed = twins(listing.read_text(), listing.name) if listing.exists() else []
    if rev is None or not listing.is_relative_to(cwd.resolve()):
        return listed, listed
    path = PurePosixPath(listing.relative_to(cwd.resolve()))
    blob = files_at(rev, [path], cwd).get(path)
    return listed, None if blob is None else twins(blob.decode(), listing.name)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='*')
    ap.add_argument('--base', help='judge the range from merge-base(REF, HEAD) instead of the files against HEAD')
    ap.add_argument('--direct', action='store_true', help='compare with REF itself, for a push')
    ap.add_argument('--tree', action='append', default=[], help='PATH or PATH@REV of another checkout to index')
    ap.add_argument('--list', type=Path, help='the TOML list of the twins that wait for clean-up')
    args = ap.parse_args(argv)
    cwd = Path.cwd()
    given = [repo_path(p, cwd) for p in args.paths] or (changed_files(args.base, args.direct, cwd) if args.base else [])
    rev = args.base if args.direct else base_rev(args.base, cwd)
    trees = [Tree(cwd, rev, given)]
    for spec in args.tree:
        root, _, since = spec.partition('@')
        trees.append(Tree(Path(root), since or None, changed_files(since, True, Path(root)) if since else []))
    listing = args.list.resolve() if args.list else None
    listed, base = list_entries(listing, rev, cwd) if listing else ([], [])
    return check(trees, listed, base, listing.name if listing else '')


RULE_LINE = 'Rule: a new struct does not copy the field names of another struct.'
FIX = (
    'Fix: use the existing type, or make one type that both sides import. Where the two are not one value, '
    'put `# NOLINT(dup_struct): <reason that names the other struct>` on the class line of one of them. '
    'Remove an entry of the list whose pair no longer matches; the list takes no new entry.'
)

if __name__ == '__main__':
    status = main()
    if status:
        print(RULE_LINE, FIX, sep='\n', file=sys.stderr)
    sys.exit(status)
