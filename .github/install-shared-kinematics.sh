#!/usr/bin/env bash
# Build shared-kinematics at a pinned commit and install it in the uv environment of this checkout.
# shared-kinematics has no wheels on PyPI yet. Its build needs scikit-build-core>=0.10, and this project pins
# scikit-build-core<0.10 for its own builds, so the wheel builds outside this project.
set -euo pipefail

REF=e6cab5ae034a2d00d3904f2a9e93b36d97fd2fcb
SRC="${RUNNER_TEMP:-/tmp}/shared-kinematics"
git clone --quiet https://github.com/Positronic-Robotics/shared-kinematics "$SRC"
git -C "$SRC" checkout --quiet "$REF"
(cd "$SRC" && uv build --wheel --out-dir dist)
uv pip install "$SRC"/dist/*.whl
