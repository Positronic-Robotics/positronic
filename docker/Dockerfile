FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    cmake \
    libpoco-dev \
    libpcre3-dev \
    portaudio19-dev \
    libeigen3-dev \
    libturbojpeg \
    libfmt-dev \
    libconsole-bridge-dev \
    libtinyxml2-dev \
    lsb-release \
    libhidapi-dev  # Spacemouse
RUN apt-get update && apt-get install -y software-properties-common

RUN add-apt-repository ppa:ubuntu-toolchain-r/test -y
RUN apt-get update && apt-get install -y \
    gcc-13 \
    g++-13
RUN update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-13 100 \
    && update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-13 100

RUN mkdir -p /etc/apt/keyrings
RUN curl -fsSL http://robotpkg.openrobots.org/packages/debian/robotpkg.asc | tee /etc/apt/keyrings/robotpkg.asc
RUN echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/robotpkg.asc] http://robotpkg.openrobots.org/packages/debian/pub $(lsb_release -cs) robotpkg" \
 | tee /etc/apt/sources.list.d/robotpkg.list

RUN apt-get update
RUN apt-get install -y robotpkg-pinocchio

# Ensure CMake and runtime can find robotpkg installs (e.g., Pinocchio)
ENV ROBOTPKG_PREFIX=/opt/openrobots
ENV CMAKE_PREFIX_PATH=${ROBOTPKG_PREFIX}
ENV LD_LIBRARY_PATH=${ROBOTPKG_PREFIX}/lib:$LD_LIBRARY_PATH
ENV PKG_CONFIG_PATH=${ROBOTPKG_PREFIX}/lib/pkgconfig

ENV UV_LINK_MODE=copy
RUN uv venv --python 3.13

# activate venv to be used in docker run
ENV VIRTUAL_ENV=/.venv/
ENV PATH=/$VIRTUAL_ENV/bin:$PATH

# The robot's system version sets the libfranka version: 0.15.3 for 5.7.2 up to 5.9.0, 0.21.3 from 5.9.0.
ARG LIBFRANKA_VERSION=0.15.3
RUN git clone --single-branch --recurse-submodules --branch ${LIBFRANKA_VERSION} https://github.com/frankarobotics/libfranka
RUN mkdir libfranka/build && cd libfranka/build && cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF .. && cmake --build . && cmake --install .
ENV LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH

ENV PIP_DEFAULT_TIMEOUT=600
ENV UV_HTTP_TIMEOUT=600

# Copy project metadata for deps
COPY pyproject.toml uv.lock ./
COPY client/ client/
COPY wire/ wire/
COPY model_server/ model_server/
COPY vocabulary/ vocabulary/
COPY evals/ evals/
COPY examples/toy_reach/ examples/toy_reach/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra hardware --extra franka --no-install-project

WORKDIR /positronic

ENV PYTHONPATH=/positronic
# Default command
CMD ["bash"]
