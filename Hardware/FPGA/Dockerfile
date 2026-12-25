# Open-source 130 nm FPGA energy flow: VTR 9.0.0 (synthesis, place, route, power).
FROM docker.io/library/ubuntu:24.04
ARG DEBIAN_FRONTEND=noninteractive
ARG JOBS=8
# Sandbox::User=root lets apt work in rootless Podman without subordinate user ids.
RUN echo 'APT::Sandbox::User "root";' > /etc/apt/apt.conf.d/99rootless \
 && apt-get update -qq \
 && apt-get install -y -qq --no-install-recommends ca-certificates git make cmake ninja-build \
      g++ bison flex pkg-config python3 python3-venv python3-dev wget libtbb-dev libreadline-dev \
      tcl-dev libffi-dev zlib1g-dev gawk time iverilog \
 && rm -rf /var/lib/apt/lists/*
RUN git clone -q --depth 1 --branch v9.0.0 --recurse-submodules --shallow-submodules \
      https://github.com/verilog-to-routing/vtr-verilog-to-routing.git /opt/vtr
WORKDIR /opt/vtr
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install -q -r requirements.txt
ENV PATH=/opt/venv/bin:/opt/vtr/vtr_flow/scripts:$PATH VTR_ROOT=/opt/vtr
RUN make -j${JOBS} CMAKE_PARAMS="-DVPR_USE_EZGL=off -DVTR_IPO_BUILD=off -DWITH_PARMYS=ON"
WORKDIR /work
