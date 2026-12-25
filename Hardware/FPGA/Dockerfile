# The installation steps from README.md, written down so that Docker can repeat them for you.
FROM docker.io/library/ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
# Lets apt work in rootless Podman without subordinate user ids. Docker does not need it.
RUN echo 'APT::Sandbox::User "root";' > /etc/apt/apt.conf.d/99rootless

# Step 1: helper programs
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git wget time \
      build-essential cmake bison flex pkg-config gawk python3-dev python3-venv \
      libtbb-dev libreadline-dev tcl-dev libffi-dev zlib1g-dev iverilog

# Step 2: the VTR source code, version 9.0.0
RUN git clone --depth 1 --branch v9.0.0 --recurse-submodules --shallow-submodules \
      https://github.com/verilog-to-routing/vtr-verilog-to-routing.git /opt/vtr
WORKDIR /opt/vtr

# Step 3: Python packages, kept inside VTR's own folder
RUN python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# Step 4: compile
ARG JOBS=4
RUN PATH="$PWD/.venv/bin:$PATH" make -j${JOBS} CMAKE_PARAMS="-DVPR_USE_EZGL=off"

ENV VTR_ROOT=/opt/vtr
WORKDIR /work
