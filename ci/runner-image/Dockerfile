# The cloud runner's userland for Brae's gpu-smoke job on an x86-64 NVIDIA H100/H200: the GB10 runner's toolchain
# reproduced at the same versions (Ubuntu 24.04, GCC 13.3, CMake 3.28.3, Open MPI 4.1.6, SCOTCH 7.0.4, CUDA 13.0 with
# nvcc 13.0.88, NVSHMEM 3.6.5, OpenFOAM v2412 patch 250814 from the openfoam.com repository, numpy 2.4.6) and the
# GitHub Actions runner, unregistered. Only the NVIDIA driver comes from the host (>= 580 for CUDA 13.0).
#
# Built on the rented machine, or prebuilt by brae's .github/workflows/runner-image.yml and pulled from GHCR by digest,
# used only when its brae.ci.context label is the hash of this file and brae-prejob.sh. No credential is ever baked in:
# the runner is registered at start-up with a just-in-time configuration that runs exactly one job.
#
# Every version below matches the GB10's and is pinned so that a rebuild reproduces it: the base image by digest,
# Ubuntu's packages by archive snapshot, NVIDIA's and OpenFOAM's by version.
# The OpenFOAM patch level is checked because a newer patch would change every oracle.

FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09

ARG DEBIAN_FRONTEND=noninteractive
ARG CUDA_COMPONENT=13.0.88-1
ARG CUDA_CCCL=13.0.85-1
ARG CUDA_NVTX=13.0.85-1
ARG NVSHMEM=3.6.5-1
ARG OPENFOAM=2412.250814-1
ARG NUMPY=2.4.6
ARG RUNNER_VERSION=2.339.1
ARG RUNNER_SHA256=54f810059f43463d2caf9d57fec2fc04fab8f57fd207c6d77be57ff7f07ba11f
ARG CUDA_COMPAT=
# Ubuntu's archive as of this moment (snapshot.ubuntu.com): GCC 13.3.0-6ubuntu2~24.04.2, CMake 3.28.3-1build7,
# Open MPI 4.1.6-7ubuntu2, SCOTCH 7.0.4-1ubuntu2, ccache 4.9.1-1. The GB10 has GCC build ~24.04, no longer indexed.
ARG UBUNTU_SNAPSHOT=20261220T000000Z

# 1. Ubuntu 24.04 packages: the same names ci.yml installs, plus what the tests call (flock, zstd, m4, flex, git
#    for the version stamp in src/applications/solvers/CMakeLists.txt:11, bc, procps). gdb for hang backtraces,
#    strace for recording OpenFOAM's reads.
RUN apt-get update --snapshot "${UBUNTU_SNAPSHOT}" && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates curl wget gnupg file xz-utils \
        libopenmpi-dev openmpi-bin zlib1g-dev libscotch-dev libptscotch-dev libcurl4-openssl-dev \
        python3 python3-venv zstd flex m4 bc procps util-linux libicu74 ccache gdb strace \
    && rm -rf /var/lib/apt/lists/*

# 2. CUDA 13.0 from NVIDIA's ubuntu2404/x86_64 repository, pinned to the GB10's component versions. brae links only
#    cudart (static), CUDA::nvrtc and CUDA::cuda_driver; of the toolkit's headers it also includes CCCL's and NVTX's
#    (nvtx3/nvToolsExt.h, src/applications/solvers/rhoSimpleFoam/rhoSimpleFoam.cu:22).
#    NVSHMEM 3.6.5 is the version the GB10 links (HPC SDK 26.5 comm_libs/13.2/nvshmem).
RUN wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
    && dpkg -i cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb \
    && apt-get update --snapshot "${UBUNTU_SNAPSHOT}" && apt-get install -y --no-install-recommends \
        cuda-nvcc-13-0=${CUDA_COMPONENT} cuda-cudart-dev-13-0=${CUDA_COMPONENT} \
        cuda-nvrtc-dev-13-0=${CUDA_COMPONENT} cuda-driver-dev-13-0=${CUDA_COMPONENT} \
        cuda-cccl-13-0=${CUDA_CCCL} cuda-nvtx-13-0=${CUDA_NVTX} \
        libnvshmem3-cuda-13=${NVSHMEM} libnvshmem3-dev-cuda-13=${NVSHMEM} \
    && ln -sfn /usr/local/cuda-13.0 /usr/local/cuda \
    && test -f /usr/local/cuda/include/nvtx3/nvToolsExt.h \
    && rm -rf /var/lib/apt/lists/*
# Only if the host driver is older than 580 (cloud-runner.sh decides): CUDA forward compatibility, which NVIDIA
# supports on datacenter GPUs such as the H100 and H200. LD_LIBRARY_PATH is set by the entry point in that case.
RUN if [ -n "${CUDA_COMPAT}" ]; then apt-get update --snapshot "${UBUNTU_SNAPSHOT}" && apt-get install -y --no-install-recommends \
        cuda-compat-13-0=${CUDA_COMPAT} && rm -rf /var/lib/apt/lists/*; fi

# cmake/BraeDependencies.cmake:40-47 looks for NVSHMEM under $NVSHMEM_HOME/{include,lib} or the GB10's
# aarch64 HPC SDK path; the apt packages put it in /usr/include/nvshmem_13 and /usr/lib/<triplet>/nvshmem/13.
# Without this the build silently falls back to the MPI-only transport (a different code path from the GB10's).
RUN mkdir -p /opt/nvshmem \
    && ln -s /usr/include/nvshmem_13 /opt/nvshmem/include \
    && ln -s /usr/lib/x86_64-linux-gnu/nvshmem/13 /opt/nvshmem/lib \
    && test -f /opt/nvshmem/include/nvshmem.h && test -f /opt/nvshmem/lib/libnvshmem_host.so
ENV NVSHMEM_HOME=/opt/nvshmem

# 3. OpenFOAM v2412 (openfoam.com), the GB10's exact patch level. The repository also carries 2412.260127-1; an
#    unpinned install would take it and change every oracle. The key is checked against the GB10's fingerprint.
RUN curl -fsSL https://dl.openfoam.com/pubkey.gpg -o /tmp/openfoam.asc \
    && gpg --show-keys --with-colons /tmp/openfoam.asc | grep -q '^fpr:::::::::DC93C096174122E256DA24063386DD74948D208F:' \
    && gpg --dearmor < /tmp/openfoam.asc > /usr/share/keyrings/openfoam.gpg && rm /tmp/openfoam.asc \
    && echo 'deb [arch=amd64 signed-by=/usr/share/keyrings/openfoam.gpg] https://dl.openfoam.com/repos/deb noble main' \
        > /etc/apt/sources.list.d/openfoam.list \
    && printf 'Package: openfoam2412*\nPin: version %s\nPin-Priority: 1001\n' "${OPENFOAM}" > /etc/apt/preferences.d/openfoam \
    && apt-get update --snapshot "${UBUNTU_SNAPSHOT}" && apt-get install -y --no-install-recommends \
        openfoam2412=${OPENFOAM} openfoam2412-common=${OPENFOAM} openfoam2412-dev=${OPENFOAM} \
        openfoam2412-tools=${OPENFOAM} openfoam2412-tutorials=${OPENFOAM} openfoam2412-source=${OPENFOAM} \
        openfoam2412-default=${OPENFOAM} \
    && test -f /usr/lib/openfoam/openfoam2412/etc/bashrc \
    && grep -qx 'patch=250814' /usr/lib/openfoam/openfoam2412/META-INFO/api-info \
    && rm -rf /var/lib/apt/lists/*

# 4. Python: the tests import numpy and the standard library only. The GB10 runner gets miniconda's 3.13.12 with
#    numpy 2.4.6 (~/actions-runner/.path puts miniconda first); here Ubuntu's 3.12 in a venv with the same numpy.
RUN python3 -m venv /opt/brae-py && /opt/brae-py/bin/pip install --no-cache-dir numpy==${NUMPY}

# 5. A non-root user: Open MPI refuses to run as root, and the stores live in its home.
RUN useradd -m -u 2000 -U -s /bin/bash runner
USER runner
WORKDIR /home/runner
ENV PATH=/opt/brae-py/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    OMPI_MCA_hwloc_base_binding_policy=none \
    BRAE_TEST_CACHE=/home/runner/.cache/brae/test-results \
    BRAE_OF_CACHE=/home/runner/.cache/brae/of-oracle
RUN mkdir -p /home/runner/.cache/brae

# 6. The Actions runner, unregistered. The tarball checksum is required, not optional.
RUN test -n "${RUNNER_SHA256}" \
    && mkdir actions-runner && cd actions-runner \
    && curl -fsSL -o runner.tgz \
        https://github.com/actions/runner/releases/download/v${RUNNER_VERSION}/actions-runner-linux-x64-${RUNNER_VERSION}.tar.gz \
    && echo "${RUNNER_SHA256}  runner.tgz" | sha256sum -c - && tar xzf runner.tgz && rm runner.tgz

# 7. Before each job (ACTIONS_RUNNER_HOOK_JOB_STARTED, no workflow change): build the OpenFOAM instrument utilities
#    in tools/*/Make from the checked-out commit into $FOAM_USER_APPBIN / $FOAM_USER_LIBBIN. Without them ~40 gates
#    exit 77 (e.g. tests/rho_komegasst_vs_openfoam.sh:46-51) and ctest counts a skip as no failure.
COPY --chown=runner:runner brae-prejob.sh /home/runner/brae-prejob.sh
ENV ACTIONS_RUNNER_HOOK_JOB_STARTED=/home/runner/brae-prejob.sh

# The OpenFOAM utilities are built from the job's own commit by the hook above; this marks the image for the record.
LABEL org.opencontainers.image.title="brae-ci-runner" org.opencontainers.image.description="Brae GPU CI runner (x86-64)"

# 8. The record of what this image holds, for comparison with the GB10.
USER root
RUN dpkg-query -W -f '${Package} ${Version}\n' > /etc/brae-ci-packages.txt \
    && /opt/brae-py/bin/python -m pip freeze > /etc/brae-ci-python.txt \
    && chmod 644 /etc/brae-ci-packages.txt /etc/brae-ci-python.txt
USER runner

# 9. The CPU side compiles as GCC does on the GB10's aarch64: brae's host references are held bit for bit to device
#    code written against that arithmetic, and the tests compare with OpenFOAM's own runs. So call arguments are
#    evaluated left to right (GCC 13.3 with i386.h PUSH_ARGS_REVERSED 0, mounted at /opt/brae-gcc by the scaler
#    with the OpenFOAM build it compiled), multiply-add contracts, FMA chains included, and basic blocks stay
#    scalar: x86 packs a*b - c*d into vectors where aarch64 does not, and then fuses the other product.
#    OpenFOAM's bashrc unsets FOAM_EXTRA_CXXFLAGS, so wmake's own rules carry the flags: the instrument
#    utilities and code a case compiles at run time (coded conditions) build as the GB10 builds them.
USER root
RUN sed -i 's|^c++OPT .*|c++OPT      = -O3 -mfma -ffp-contract=fast --param=avoid-fma-max-bits=0 -fno-tree-slp-vectorize|' \
        /usr/lib/openfoam/openfoam2412/wmake/rules/linux64Gcc/c++Opt \
    && grep -q -- '-fno-tree-slp-vectorize' /usr/lib/openfoam/openfoam2412/wmake/rules/linux64Gcc/c++Opt
USER runner
ENV PATH=/opt/brae-gcc/bin:/opt/brae-py/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    CC=/opt/brae-gcc/bin/gcc CXX=/opt/brae-gcc/bin/g++ CUDAHOSTCXX=/opt/brae-gcc/bin/g++ \
    CXXFLAGS="-mfma -ffp-contract=fast --param=avoid-fma-max-bits=0 -fno-tree-slp-vectorize" \
    CUDAFLAGS="-Xcompiler=-mfma,-ffp-contract=fast,--param=avoid-fma-max-bits=0,-fno-tree-slp-vectorize" \
    FOAM_EXTRA_CXXFLAGS="-mfma -ffp-contract=fast --param=avoid-fma-max-bits=0 -fno-tree-slp-vectorize"
