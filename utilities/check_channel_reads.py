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
from typing import NamedTuple

TEST_DIRS = frozenset({'tests', 'test'})


class KeyRef(NamedTuple):
    """A key as the registry and the list write it: `package.module:NAME`, or `package.module:*`."""

    module: str
    name: str

    @classmethod
    def parse(cls, text: str) -> 'KeyRef':
        module, _, name = text.partition(':')
        return cls(module, name)

    def __str__(self) -> str:
        return f'{self.module}:{self.name}'


Reads = dict[PurePosixPath, Counter[KeyRef]]
Listed = dict[PurePosixPath, dict[KeyRef, int]]


@dataclass(frozen=True)
class Channel:
    name: str
    keys: tuple[KeyRef, ...]
    codec: tuple[PurePosixPath, ...]
    test: PurePosixPath
    test_name: str


class Owner(NamedTuple):
    path: PurePosixPath  # the module that defines the constant
    name: str


class Binding(NamedTuple):
    module: PurePosixPath
    name: str | None  # the constant that the import names; None where it names the module


class Key(NamedTuple):
    ref: KeyRef
    channel: Channel


def git(*argv: str) -> str:
    return subprocess.run(['git', *argv], check=True, capture_output=True, text=True).stdout


def is_test(path: PurePosixPath) -> bool:
    return bool(TEST_DIRS & set(path.parent.parts)) or path.name.startswith('test_') or path.name == 'conftest.py'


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

    def __init__(self, paths: list[PurePosixPath]) -> None:
        self.paths = set(paths)
        self.by_module: dict[str, list[PurePosixPath]] = defaultdict(list)
        for path in paths:
            parts = path.parent.parts if path.stem == '__init__' else path.with_suffix('').parts
            for i in range(len(parts)):
                self.by_module['.'.join(parts[i:])].append(path)
        self._parsed: dict[PurePosixPath, ast.Module] = {}
        self._constants: dict[PurePosixPath, set[str]] = {}
        self._imports: dict[PurePosixPath, dict[str, Binding]] = {}

    def parsed(self, path: PurePosixPath) -> ast.Module:
        if path not in self._parsed:
            self._parsed[path] = ast.parse(Path(path).read_bytes(), str(path))
        return self._parsed[path]

    def constants(self, path: PurePosixPath) -> set[str]:
        if path not in self._constants:
            self._constants[path] = string_constants(self.parsed(path))
        return self._constants[path]

    def module(self, name: str) -> PurePosixPath | None:
        found = self.by_module.get(name, [])
        return found[0] if len(found) == 1 else None

    def imports(self, path: PurePosixPath) -> dict[str, Binding]:
        """Each name that the file binds by an import."""
        if path in self._imports:
            return self._imports[path]
        bound: dict[str, Binding] = {}
        package = list(path.parent.parts)
        for node in ast.walk(self.parsed(path)):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if (found := self.module(alias.name)) is not None:
                        bound[alias.asname or alias.name] = Binding(found, None)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ''
                if node.level:
                    base = '.'.join(package[: len(package) - node.level + 1] + ([base] if base else []))
                for alias in node.names:
                    if (found := self.module(f'{base}.{alias.name}' if base else alias.name)) is not None:
                        bound[alias.asname or alias.name] = Binding(found, None)
                    elif (found := self.module(base)) is not None:
                        bound[alias.asname or alias.name] = Binding(found, alias.name)
        self._imports[path] = bound
        return bound

    def owner(self, path: PurePosixPath, name: str, depth: int = 0) -> Owner | None:
        """The module that defines the string constant `name` of `path`, through re-exports."""
        if name in self.constants(path):
            return Owner(path, name)
        bound = self.imports(path).get(name)
        if bound is None or bound.name is None or depth > 8:
            return None
        return self.owner(bound.module, bound.name, depth + 1)


def load_registry(text: str) -> list[Channel]:
    channels = []
    for name, table in sorted(tomllib.loads(text).get('channels', {}).items()):
        test, _, test_name = table['test'].partition('::')
        codec = tuple(PurePosixPath(p) for p in table['codec'])
        keys = tuple(KeyRef.parse(key) for key in table['keys'])
        channels.append(Channel(name, keys, codec, PurePosixPath(test), test_name))
    return channels


def read_list(text: str) -> Listed:
    listed = json.loads(text)
    return {PurePosixPath(p): {KeyRef.parse(k): n for k, n in entries.items()} for p, entries in listed.items()}


def file_faults(ch: Channel, tree: Tree) -> list[str]:
    """A codec file or a test function that the channel names and the tree does not have."""
    faults = [f'channel {ch.name}: codec {p} is not a file of this tree' for p in ch.codec if p not in tree.paths]
    tests = ast.walk(tree.parsed(ch.test)) if ch.test in tree.paths else ()
    if not any(isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name == ch.test_name for n in tests):
        faults.append(f'channel {ch.name}: no test {ch.test_name} in {ch.test}')
    return faults


def key_owners(ch: Channel, tree: Tree) -> tuple[dict[Owner, KeyRef], list[str]]:
    """The key of each owner constant that the channel names, and each key that names none."""
    owned: dict[Owner, KeyRef] = {}
    faults = []
    for ref in ch.keys:
        path = tree.module(ref.module)
        if path is None:
            faults.append(f'channel {ch.name}: {ref.module} names no single module of this tree')
            continue
        for one in sorted(n for n in tree.constants(path) if n.isupper()) if ref.name == '*' else [ref.name]:
            if (owner := tree.owner(path, one)) is None:
                faults.append(f'channel {ch.name}: {ref.module} has no string constant {one}')
            else:
                owned[owner] = KeyRef(ref.module, one)
    return owned, faults


def resolve(channels: list[Channel], tree: Tree) -> tuple[dict[Owner, Key], list[str]]:
    """The key of each owner constant that a channel names, and each fault of the registry."""
    keys: dict[Owner, Key] = {}
    faults = []
    for ch in channels:
        owned, key_faults = key_owners(ch, tree)
        faults += file_faults(ch, tree) + key_faults
        faults += [
            f'{ref} is in channels {keys[o].channel.name} and {ch.name}' for o, ref in owned.items() if o in keys
        ]
        keys |= {o: Key(ref, ch) for o, ref in owned.items() if o not in keys}
    return keys, faults


READ_CALLS = frozenset({'get', 'pop', 'setdefault'})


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


def key_of(node: ast.AST, path: PurePosixPath, tree: Tree, keys: dict[Owner, Key]) -> Key | None:
    """The channel key that a name or an attribute in `path` refers to."""
    bound = tree.imports(path)
    ref = None
    if isinstance(node, ast.Name):
        ref = Binding(path, node.id) if node.id in tree.constants(path) else bound.get(node.id)
    elif isinstance(node, ast.Attribute) and (module := bound.get(ast.unparse(node.value))) and module.name is None:
        ref = Binding(module.module, node.attr)
    owner = tree.owner(ref.module, ref.name) if ref is not None and ref.name is not None else None
    return keys.get(owner) if owner is not None else None


def hand_reads(tree: Tree, keys: dict[Owner, Key]) -> Reads:
    reads: Reads = {}
    for path in sorted(p for p in tree.paths if not is_test(p)):
        nodes = (node for site in key_sites(tree.parsed(path)) for node in ast.walk(site))
        found = [key for node in nodes if (key := key_of(node, path, tree, keys)) and path not in key.channel.codec]
        if found:
            reads[path] = Counter(key.ref for key in found)
    return reads


def compare(reads: Reads, listed: Listed, keys: dict[Owner, Key]) -> list[str]:
    channel_of = {key.ref: key.channel for key in keys.values()}
    faults = []
    for path in sorted(reads.keys() | listed.keys()):
        found, allowed = reads.get(path, Counter()), listed.get(path, {})
        for key in sorted(found.keys() | allowed.keys()):
            if found[key] > allowed.get(key, 0):
                ch = channel_of[key]
                faults.append(
                    f'{path}: {found[key]} reads of {key} outside the codec of channel {ch.name}, the list allows '
                    f'{allowed.get(key, 0)}. Read the channel through {", ".join(map(str, ch.codec))}.'
                )
            elif found[key] < allowed[key]:
                faults.append(f'{path}: the list allows {allowed[key]} reads of {key}, the code has {found[key]}.')
    return faults


def at_base(rev: str, path: PurePosixPath) -> str | None:
    return git('show', f'{rev}:{path}') if git('ls-tree', rev, '--', str(path)).strip() else None


def grown(base: str, registry: PurePosixPath, listing: PurePosixPath, listed: Listed) -> list[str]:
    """Each entry that holds more reads than at the merge base, for a key that the base registry has."""
    rev = git('merge-base', base, 'HEAD').strip()
    base_keys = {k for ch in load_registry(at_base(rev, registry) or '') for k in ch.keys}
    before = read_list(at_base(rev, listing) or '{}')
    renamed = {}
    for line in git('diff', '-M', '--name-status', rev).splitlines():
        status, *paths = line.split('\t')
        if status.startswith('R'):
            renamed[PurePosixPath(paths[1])] = PurePosixPath(paths[0])
    faults = []
    for path, entries in sorted(listed.items()):
        for key, count in sorted(entries.items()):
            was = before.get(renamed.get(path, path), {}).get(key, 0)
            if count > was and (key in base_keys or KeyRef(key.module, '*') in base_keys):
                faults.append(f'{path}: the list grows from {was} to {count} reads of {key}. Call the codec.')
    return faults


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--registry', required=True, help='the TOML file of the channels')
    ap.add_argument('--list', required=True, dest='listing', help='the JSON file of the hand reads that may stay')
    ap.add_argument('--base', help='also fail an entry that grows since the merge base with REF')
    ap.add_argument('--write', action='store_true', help='write the list from the working tree')
    args = ap.parse_args(argv)

    registry, listing = Path(args.registry).resolve(), Path(args.listing).resolve()
    root = Path(git('rev-parse', '--show-toplevel').strip())
    os.chdir(root)
    tree = Tree([PurePosixPath(p) for p in git('ls-files', '-z', '*.py').split('\0') if p and Path(p).is_file()])
    keys, faults = resolve(load_registry(registry.read_text()), tree)
    reads = hand_reads(tree, keys) if keys else {}
    if args.write and not faults:
        found = {str(path): {str(k): n for k, n in sorted(counts.items())} for path, counts in sorted(reads.items())}
        listing.write_text(json.dumps(found, indent=2) + '\n')
        return 0
    if not args.write:
        listed = read_list(listing.read_text())
        faults += compare(reads, listed, keys)
        if args.base:
            rel = PurePosixPath(registry.relative_to(root)), PurePosixPath(listing.relative_to(root))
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
