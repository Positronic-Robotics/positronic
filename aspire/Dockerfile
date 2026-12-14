# syntax=docker/dockerfile:1.7
# The ASPIRE example as a policy image the platform can run. docs/submit-a-policy-image.md says what the platform
# requires of an image and how to test it; aspire/README.md gives the commands.
#
# It builds from the checkout, so the image has the `positronic` of this checkout.
#
# The base is a Python 3.13 image with uv. It needs no libgl1: the core of positronic installs
# opencv-python-headless, and with no extra, no opencv-python, whose cv2 loads libGL.
FROM ghcr.io/astral-sh/uv:python3.13-bookworm

ENV PYTHONUNBUFFERED=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy

WORKDIR /positronic
COPY . .
# ASPIRE is outside the workspace, so it installs after the locked sync. The sync installed `positronic` from this
# checkout already, so the install keeps it and adds only the other dependencies of `aspire/pyproject.toml`.
RUN uv sync --locked --python 3.13 --no-dev && uv pip install ./aspire && uv cache clean

EXPOSE 8000

# The server starts with no flags and serves on 0.0.0.0:8000. Nothing runs uv at start, so it needs no network.
ENTRYPOINT ["/positronic/.venv/bin/python", "-m", "positronic_aspire.example"]
