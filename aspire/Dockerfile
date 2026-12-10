# syntax=docker/dockerfile:1.7
# The ASPIRE example as a policy image the platform can run. docs/submit-a-policy-image.md says what the platform
# requires of an image and how to test it; aspire/README.md gives the commands.
#
# It builds from the checkout, so the image has the `positronic-policy` of this checkout. It does not install
# `positronic`: ASPIRE needs only the policy layer, the model server and the platform client.
#
# The base is a Python 3.13 image with uv. It needs no libgl1: nothing in the image installs OpenCV.
FROM ghcr.io/astral-sh/uv:python3.13-bookworm

ENV PYTHONUNBUFFERED=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy

WORKDIR /positronic
COPY . .
# The locked sync installs `positronic-policy` and its dependencies from this checkout, and nothing else of the
# workspace. ASPIRE is outside the workspace, so it installs after the sync, with the versions of the lock as
# constraints. Its `pyproject.toml` names the members by path, so the install keeps what the sync installed and adds
# the platform client, configuronic and uvicorn.
RUN uv sync --locked --python 3.13 --no-dev --package positronic-policy \
 && uv export --locked --no-dev --no-emit-workspace --no-hashes --no-annotate --no-header \
      --output-file /tmp/locked-requirements.txt > /dev/null \
 && uv pip install --constraint /tmp/locked-requirements.txt ./aspire \
 && rm /tmp/locked-requirements.txt && uv cache clean

EXPOSE 8000

# The server starts with no flags and serves on 0.0.0.0:8000. Nothing runs uv at start, so it needs no network.
ENTRYPOINT ["/positronic/.venv/bin/python", "-m", "positronic_aspire.example"]
