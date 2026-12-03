"""Check the MolmoSpaces environment against the requirements that MolmoSpaces declares for its installed extras.

Runs in the MolmoSpaces interpreter, so that each marker of a requirement evaluates for that interpreter.
"""

import argparse
import importlib.metadata

from packaging.requirements import Requirement

_DISTRIBUTION = 'molmo-spaces'


def unmet_requirements(extras: list[str]) -> list[str]:
    """The requirements of MolmoSpaces and of ``extras`` that the installed packages do not meet."""
    unmet = []
    for requirement in map(Requirement, importlib.metadata.requires(_DISTRIBUTION) or []):
        marker = requirement.marker
        if marker is not None and not any(marker.evaluate({'extra': extra}) for extra in ('', *extras)):
            continue
        try:
            version = importlib.metadata.version(requirement.name)
        except importlib.metadata.PackageNotFoundError:
            unmet.append(f'{requirement}: {requirement.name} is not installed')
            continue
        if not requirement.specifier.contains(version, prereleases=True):
            unmet.append(f'{requirement}: {requirement.name} {version} is installed')
    return unmet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('extras', nargs='*', help='the extras of the MolmoSpaces install')
    unmet = unmet_requirements(parser.parse_args().extras)
    if unmet:
        raise SystemExit(f'The MolmoSpaces environment does not meet what MolmoSpaces declares: {"; ".join(unmet)}')


if __name__ == '__main__':
    main()
