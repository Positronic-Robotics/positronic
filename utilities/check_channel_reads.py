"""Fail a read of a channel key outside the channel's codec.

A channel is data that crosses a boundary: a message, a file, the statics of an episode. A registry names the key
constants of each channel, its codec modules and its round-trip test. A read of a key (`x[K]`, `x.get(K)`,
`x.pop(K)`, `x.setdefault(K)`, `K in x`) outside the codec modules and the tests is a hand read, and it fails. The
hand reads that exist when a channel joins the registry go on a list. An entry of the list can only go down.

Usage, in a git checkout:
  check_channel_reads.py --registry FILE --list FILE [--base REF]   # check the working tree
  check_channel_reads.py --registry FILE --list FILE --write        # write the list from the working tree

The registry is TOML, one table for each channel:
  [channels.<name>]
  keys = ["package.module:NAME", "package.module:*"]   # `*` is each upper-case string constant of the module
  codec = ["path/to/codec.py"]
  test = "path/to/tests/test_codec.py::test_round_trip"

The list is JSON: {path: {"package.module:NAME": count}}. With `--base`, an entry that holds more reads than at the
merge base fails, unless the base registry has no channel with the key. A file that git saw renamed keeps the
entries of its old path.
"""

import argparse
import ast
import json
import os
import subprocess
import sys
import tomllib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

READ_CALLS = frozenset({'get', 'pop', 'setdefault'})
TEST_DIRS = frozenset({'tests', 'test'})

Owner = tuple[str, str]  # (path of the module that defines the constant, its name)
Reads = dict[str, Counter[str]]  # path -> key -> count


@dataclass(frozen=True)
class Channel:
    name: str
    keys: tuple[str, ...]
    codec: tuple[str, ...]
    test: str


def git(*argv: str) -> str:
    return subprocess.run(['git', *argv], check=True, capture_output=True, text=True).stdout


def is_test(path: str) -> bool:
    p = PurePosixPath(path)
    return bool(TEST_DIRS & set(p.parts[:-1])) or p.name.startswith('test_') or p.name == 'conftest.py'


def string_constants(tree: ast.Module) -> set[str]:
    names = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            target, value = stmt.target, stmt.value
        else:
            continue
        text = isinstance(value, ast.JoinedStr) or (isinstance(value, ast.Constant) and isinstance(value.value, str))
        if isinstance(target, ast.Name) and text:
            names.add(target.id)
    return names


class Tree:
    """The Python files of the checkout, and the module that each import names."""

    def __init__(self, paths: list[str]) -> None:
        self.paths = set(paths)
        self.by_module: dict[str, list[str]] = defaultdict(list)
        for path in paths:
            parts = path.removesuffix('.py').split('/')
            parts = parts[:-1] if parts[-1] == '__init__' else parts
            for i in range(len(parts)):
                self.by_module['.'.join(parts[i:])].append(path)
        self._parsed: dict[str, ast.Module | None] = {}
        self._constants: dict[str, set[str]] = {}
        self._imports: dict[str, dict[str, tuple[str, str | None]]] = {}

    def parsed(self, path: str) -> ast.Module | None:
        if path not in self._parsed:
            try:
                self._parsed[path] = ast.parse(Path(path).read_bytes(), path)
            except SyntaxError:
                self._parsed[path] = None  # the linters of the repo report it
        return self._parsed[path]

    def constants(self, path: str) -> set[str]:
        if path not in self._constants:
            parsed = self.parsed(path)
            self._constants[path] = string_constants(parsed) if parsed is not None else set()
        return self._constants[path]

    def module(self, name: str) -> str | None:
        found = self.by_module.get(name, [])
        return found[0] if len(found) == 1 else None

    def imports(self, path: str) -> dict[str, tuple[str, str | None]]:
        """Each name that the file binds by an import: (module path, None) or (module path, constant name)."""
        if path in self._imports:
            return self._imports[path]
        bound: dict[str, tuple[str, str | None]] = {}
        package = path.removesuffix('.py').split('/')[:-1]
        for node in ast.walk(self.parsed(path) or ast.Module(body=[], type_ignores=[])):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if (found := self.module(alias.name)) is not None:
                        bound[alias.asname or alias.name] = (found, None)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ''
                if node.level:
                    base = '.'.join(package[: len(package) - node.level + 1] + ([base] if base else []))
                for alias in node.names:
                    if (found := self.module(f'{base}.{alias.name}' if base else alias.name)) is not None:
                        bound[alias.asname or alias.name] = (found, None)
                    elif (found := self.module(base)) is not None:
                        bound[alias.asname or alias.name] = (found, alias.name)
        self._imports[path] = bound
        return bound

    def owner(self, path: str, name: str, depth: int = 0) -> Owner | None:
        """The module that defines the string constant `name` of `path`, through re-exports."""
        if name in self.constants(path):
            return path, name
        bound = self.imports(path).get(name)
        if bound is None or bound[1] is None or depth > 8:
            return None
        return self.owner(bound[0], bound[1], depth + 1)


def load_registry(text: str) -> list[Channel]:
    tables = tomllib.loads(text).get('channels', {})
    return [Channel(name, tuple(t['keys']), tuple(t['codec']), t['test']) for name, t in sorted(tables.items())]


def resolve(channels: list[Channel], tree: Tree) -> tuple[dict[Owner, tuple[str, Channel]], list[str]]:
    """The key of each owner constant that a channel names, and each fault of the registry."""
    keys: dict[Owner, tuple[str, Channel]] = {}
    faults = []
    for ch in channels:
        faults += [f'channel {ch.name}: codec {p} is not a file of this tree' for p in ch.codec if p not in tree.paths]
        test_path, _, test_name = ch.test.partition('::')
        test_tree = tree.parsed(test_path) if test_path in tree.paths else None
        tests = ast.walk(test_tree) if test_tree is not None else ()
        if not any(isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name == test_name for n in tests):
            faults.append(f'channel {ch.name}: no test {test_name} in {test_path}')
        for key in ch.keys:
            module, _, name = key.partition(':')
            path = tree.module(module)
            if path is None:
                faults.append(f'channel {ch.name}: {module} names no single module of this tree')
                continue
            names = sorted(n for n in tree.constants(path) if n.isupper()) if name == '*' else [name]
            for one in names:
                if (owner := tree.owner(path, one)) is None:
                    faults.append(f'channel {ch.name}: {module} has no string constant {one}')
                elif owner in keys:
                    faults.append(f'{module}:{one} is in channels {keys[owner][1].name} and {ch.name}')
                else:
                    keys[owner] = (f'{module}:{one}', ch)
    return keys, faults


def key_sites(tree: ast.Module) -> list[ast.expr]:
    """The key expression of each read: a subscript load, a get, pop or setdefault call, an `in` test."""
    sites = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            sites.append(node.slice)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
            if node.func.attr in READ_CALLS:
                sites.append(node.args[0])
        elif isinstance(node, ast.Compare) and isinstance(node.ops[0], ast.In | ast.NotIn):
            sites.append(node.left)
    return sites


def hand_reads(tree: Tree, keys: dict[Owner, tuple[str, Channel]]) -> Reads:
    reads: Reads = defaultdict(Counter)
    for path in sorted(p for p in tree.paths if not is_test(p)):
        parsed = tree.parsed(path)
        if parsed is None:
            continue
        own = tree.constants(path)
        bound = tree.imports(path)
        for site in key_sites(parsed):
            for node in ast.walk(site):
                ref: tuple[str, str | None] | None = None
                if isinstance(node, ast.Name):
                    ref = (path, node.id) if node.id in own else bound.get(node.id)
                elif isinstance(node, ast.Attribute) and (module := bound.get(ast.unparse(node.value))):
                    ref = (module[0], node.attr) if module[1] is None else None
                owner = tree.owner(ref[0], ref[1]) if ref is not None and ref[1] is not None else None
                if owner in keys and path not in keys[owner][1].codec:
                    reads[path][keys[owner][0]] += 1
    return reads


def compare(reads: Reads, listed: dict[str, dict[str, int]], keys: dict[Owner, tuple[str, Channel]]) -> list[str]:
    codec = dict(keys.values())
    faults = []
    for path in sorted(reads.keys() | listed.keys()):
        found, allowed = reads.get(path, Counter()), listed.get(path, {})
        for key in sorted(found.keys() | allowed.keys()):
            if found[key] > allowed.get(key, 0):
                ch = codec[key]
                faults.append(
                    f'{path}: {found[key]} reads of {key} outside the codec of channel {ch.name}, the list allows '
                    f'{allowed.get(key, 0)}. Read the channel through {", ".join(ch.codec)}.'
                )
            elif found[key] < allowed[key]:
                faults.append(f'{path}: the list allows {allowed[key]} reads of {key}, the code has {found[key]}.')
    return faults


def at_base(rev: str, path: str) -> str | None:
    return git('show', f'{rev}:{path}') if git('ls-tree', rev, '--', path).strip() else None


def grown(base: str, registry: str, listing: str, listed: dict[str, dict[str, int]]) -> list[str]:
    """Each entry that holds more reads than at the merge base, for a key that the base registry has."""
    rev = git('merge-base', base, 'HEAD').strip()
    base_keys = {k for ch in load_registry(at_base(rev, registry) or '') for k in ch.keys}
    before = json.loads(at_base(rev, listing) or '{}')
    renamed = {}
    for line in git('diff', '-M', '--name-status', rev).splitlines():
        status, *paths = line.split('\t')
        if status.startswith('R'):
            renamed[paths[1]] = paths[0]
    faults = []
    for path, entries in sorted(listed.items()):
        for key, count in sorted(entries.items()):
            was = before.get(renamed.get(path, path), {}).get(key, 0)
            if count > was and (key in base_keys or f'{key.partition(":")[0]}:*' in base_keys):
                faults.append(f'{path}: the list grows from {was} to {count} reads of {key}. Call the codec.')
    return faults


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--registry', required=True, help='the TOML file of the channels')
    ap.add_argument('--list', required=True, dest='listing', help='the JSON file of the hand reads that may stay')
    ap.add_argument('--base', help='also fail an entry that grows since the merge base with REF')
    ap.add_argument('--write', action='store_true', help='write the list from the working tree')
    args = ap.parse_args()

    registry, listing = Path(args.registry).resolve(), Path(args.listing).resolve()
    root = Path(git('rev-parse', '--show-toplevel').strip())
    os.chdir(root)
    tree = Tree([p for p in git('ls-files', '-z', '*.py').split('\0') if p and Path(p).is_file()])
    keys, faults = resolve(load_registry(registry.read_text()), tree)
    reads = hand_reads(tree, keys) if keys else {}
    if args.write and not faults:
        found = {path: dict(sorted(counts.items())) for path, counts in sorted(reads.items())}
        listing.write_text(json.dumps(found, indent=2) + '\n')
        return 0
    if not args.write:
        listed = json.loads(listing.read_text())
        faults += compare(reads, listed, keys)
        if args.base:
            rel = registry.relative_to(root).as_posix(), listing.relative_to(root).as_posix()
            faults += grown(args.base, *rel, listed)
    for fault in faults:
        print(fault)
    if faults:
        print(
            f'channel reads: {len(faults)} faults. Fix a hand read by a call of the codec; after a fix, run '
            f'`check_channel_reads.py --registry {args.registry} --list {args.listing} --write`.'
        )
    return 1 if faults else 0


if __name__ == '__main__':
    sys.exit(main())
