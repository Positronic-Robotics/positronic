"""Every module of ``positronic_policy`` imports without Positronic and without its heavy dependencies.

A fresh interpreter refuses each blocked package with ``ImportError`` and then imports every module of this package.
"""

import subprocess
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
BLOCKED = ('positronic', 'pimm', 'mujoco', 'cv2', 'av', 'pyarrow', 'rerun', 'aiortc', 'scipy', 'torch')

SCRIPT = """
import importlib
import sys

blocked = {blocked!r}
loaded = sorted(name for name in sys.modules if name.split('.')[0] in blocked)
assert not loaded, f'loaded before the check: {{loaded}}'


class Refuse:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in blocked:
            raise ImportError(f'positronic_policy must not import {{name}}')
        return None


sys.meta_path.insert(0, Refuse())
for module in {modules!r}:
    importlib.import_module(module)
"""


def package_modules() -> list[str]:
    """The dotted name of each ``.py`` file under this package."""
    modules = []
    for path in sorted(PACKAGE.rglob('*.py')):
        parts = path.relative_to(PACKAGE.parent).with_suffix('').parts
        modules.append('.'.join(parts[:-1] if parts[-1] == '__init__' else parts))
    return modules


def test_every_module_imports_without_the_blocked_packages():
    modules = package_modules()
    assert 'positronic_policy.serve' in modules

    script = SCRIPT.format(blocked=BLOCKED, modules=modules)
    result = subprocess.run([sys.executable, '-I', '-c', script], capture_output=True, text=True, timeout=120)

    assert result.returncode == 0, result.stderr
