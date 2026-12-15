# syntax=docker/dockerfile:1
#
# A Linux image of Project Maya for AMD cards: the engines compiled for a list of HIP architectures (gfx1100 = RX 7000,
# gfx1201 = RX 9070 / Radeon AI PRO R9700, gfx1151 = Strix Halo, ...), the server and the pack builders, the GPU
# self-test (strata-device --selftest), and the Python packages setup.py installs. docker/Dockerfile is the CUDA
# counterpart; this is the AMD path docs/DOCKER.md documents,
# built the way maya.py's setup compiles its HIP build (--backend hip), with two
# differences:
#   - MAYA_PORTABLE=ON: ggml's CPU code for an AVX2 baseline instead of the build machine's own CPU (as the CUDA image);
#   - CMAKE_HIP_ARCHITECTURES from HIP_ARCHITECTURES (one code object per architecture) instead of the PC's own cards.
# Text only: the vision encoder and the DFlash2 drafter are not built or fetched.
#
# The build stage is AMD's own ROCm container (the one Strata's HIP CI pins: rocm/dev-ubuntu-24.04:7.2.4-complete),
# which carries the hip compiler, hipBLAS and the rocBLAS/Tensile kernel libraries. The runtime stage is a plain
# Ubuntu with the ROCm libraries the engines load bundled in it (the ldd closure of the three engines, plus the
# rocBLAS/hipBLASLt kernel data for the architectures asked for) - Strata's shape: the host brings only its amdgpu
# kernel driver and /dev/kfd, no ROCm installation of its own.
#
# rocWMMA: the WMMA-capable cards (gfx11, gfx12) include <rocwmma/rocwmma.hpp> in their kernels, and ROCm 7 no longer
# ships the headers. If the container lacks them (or ships the incomplete Ubuntu librocwmma-dev tree, no internal/),
# the build takes the header tree from AMD's ROCm/rocWMMA repository at the tag matching the ROCm version, as
# docs/AMD_MAYA.md documents for a PC build.

ARG ROCM_IMAGE=rocm/dev-ubuntu-24.04
ARG ROCM_TAG=7.2.4-complete
ARG ROCWMMA_TAG=rocm-7.2.4

FROM ${ROCM_IMAGE}:${ROCM_TAG} AS build
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates ccache cmake curl g++ git ninja-build python3 unzip \
    && rm -rf /var/lib/apt/lists/*
# ccache in front of the C/C++/HIP compilers, its cache in a BuildKit cache mount that outlives the build (its own id,
# so it never mixes with the CUDA image's): the next release recompiles only the files whose inputs changed.
ENV CCACHE_DIR=/root/.cache/ccache CCACHE_MAXSIZE=30G CCACHE_COMPILERCHECK=content

ARG HIP_ARCHITECTURES="gfx1201"
# llama.cpp's source at the commit setup.py pins (LLAMA_CPP_COMMIT): ggml's CPU backend comes from it
ARG LLAMA_CPP_COMMIT
# empty: half the CPU threads, as maya.py does (the HIP compiler takes GBs per job on the big kernels)
ARG JOBS=""

COPY . /src
RUN test -n "$LLAMA_CPP_COMMIT" \
    && curl -fsSL -o /tmp/llama.zip "https://github.com/ggml-org/llama.cpp/archive/${LLAMA_CPP_COMMIT}.zip" \
    && unzip -q /tmp/llama.zip -d /tmp \
    && mv "/tmp/llama.cpp-${LLAMA_CPP_COMMIT}" /llama.cpp \
    && rm /tmp/llama.zip

# The rocWMMA headers, when the container doesn't carry them whole (rocwmma.hpp alone, without internal/, stops the
# WMMA kernels at internal/accessors.hpp - docs/AMD_MAYA.md). Headers only: nothing links rocWMMA.
RUN if ! { test -f /opt/rocm/include/rocwmma/rocwmma.hpp && test -f /opt/rocm/include/rocwmma/internal/accessors.hpp; }; then \
        echo "the container lacks the rocWMMA headers; taking them from ROCm/rocWMMA ${ROCWMMA_TAG}" && \
        curl -fsSL -o /tmp/rocwmma.tar.gz "https://github.com/ROCm/rocWMMA/archive/refs/tags/${ROCWMMA_TAG}.tar.gz" && \
        mkdir -p /tmp/rocwmma && tar -xzf /tmp/rocwmma.tar.gz -C /tmp/rocwmma --strip-components=1 && \
        mkdir -p /opt/rocwmma && cp -r /tmp/rocwmma/include/rocwmma /opt/rocwmma/ && \
        rm -rf /tmp/rocwmma.tar.gz /tmp/rocwmma; \
    fi
# The engines' .cu files include <rocwmma/rocwmma.hpp>; this is the folder that makes it resolve (CPLUS_INCLUDE_PATH
# is the way docs/AMD_MAYA.md passes it for a PC build).
ENV CPLUS_INCLUDE_PATH=/opt/rocwmma

# The engines the way maya.py's --backend hip configures them: HIP on, CUDA off (the two are separate backends),
# MAYA_PREFILL_MMQ on (a HIP build needs it: the GLM prompt path multiplies its experts with MMQ), portable CPU code.
RUN cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DMAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF "-DCMAKE_HIP_ARCHITECTURES=${HIP_ARCHITECTURES}" \
        -DMAYA_PREFILL_MMQ=ON -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=OFF -DMAYA_PORTABLE=ON \
        -DMAYA_GGML_DIR=/llama.cpp \
        -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
        -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
        -DCMAKE_PREFIX_PATH=/opt/rocm \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache
# The three engines: maya (GLM-5.3-Flash), maya-ds4 (DeepSeek-V4.1-Flash-1017) and maya-mm3 (MiniMax-M3.1-Flash).
RUN --mount=type=cache,id=project-maya-hip-ccache,target=/root/.cache/ccache \
    ccache --zero-stats >/dev/null; \
    jobs="${JOBS:-$(( $(nproc) / 2 ))}"; [ "$jobs" -ge 1 ] || jobs=1; \
    for t in maya maya-ds4 maya-mm3 strata-device; do cmake --build /build --target "$t" -j "$jobs" || exit 1; done; \
    ccache --show-stats
# The libraries the engines load from ROCm, and the kernel data for the architectures asked for: the runtime image is
# a plain Ubuntu with these bundled, not AMD's whole container (Strata's shape - the ldd closure is the contract: what
# the engines load is what ships). The kernel-data files are named per architecture (Kernels.so-NNN-gfxXXXX.hsaco,
# TensileLibrary_*_gfxXXXX.{dat,co}): the architectures asked for, plus the generic fallbacks (where a library ships
# them - rocBLAS does, hipBLASLt need not) a GEMM shape no tuned table covers. /out/rocm-link.txt records the name of
# the versioned directory /opt/rocm resolves to here (the container points it there through /etc/alternatives, so the
# whole chain has to be followed), so the runtime stage can make the versioned path the build tree left in two
# engines' runpath valid again.
RUN mkdir -p /out/rocm/lib/rocblas/library /out/rocm/lib/hipblaslt/library \
    && for e in maya maya-ds4 maya-mm3; do ldd "/build/$e"; done | awk '/=> \//{print $3}' | sort -u \
       | grep '^/opt/rocm' \
       | while read -r lib; do cp -L "$lib" "/out/rocm/lib/$(basename "$lib")" || exit 1; done \
    && for a in $(echo "$HIP_ARCHITECTURES" | tr ';' ' '); do \
         cp -L /opt/rocm/lib/rocblas/library/*"$a"* /out/rocm/lib/rocblas/library/ \
           && cp -L /opt/rocm/lib/hipblaslt/library/*"$a"* /out/rocm/lib/hipblaslt/library/; \
       done \
    && for d in rocblas hipblaslt; do \
         if ls /opt/rocm/lib/$d/library/*fallback* >/dev/null 2>&1; then \
           cp -L /opt/rocm/lib/$d/library/*fallback* "/out/rocm/lib/$d/library/"; \
         fi; \
       done \
    && { readlink -f /opt/rocm 2>/dev/null | xargs -r basename > /out/rocm-link.txt || true; }
# The CPU settings and the HIP architectures the tree was configured with, read from CMakeCache.txt (the counterpart
# of the CUDA image's cuda-architectures.txt, for a build script's checks)
RUN mkdir -p /out/bin && for t in maya maya-ds4 maya-mm3 strata-device; do cp "/build/$t" "/out/bin/$t" || exit 1; done \
    && grep -E '^(MAYA_PORTABLE|GGML_NATIVE|GGML_AVX[A-Z0-9_]*|GGML_FMA|GGML_F16C|GGML_BMI2|GGML_AMX_[A-Z0-9_]*):' \
         /build/CMakeCache.txt > /out/cpu-flags.txt \
    && sed -n 's/^CMAKE_HIP_ARCHITECTURES:[A-Z]*=//p' /build/CMakeCache.txt > /out/hip-architectures.txt

FROM ubuntu:24.04
# MAYA_UPDATE_CHECK=0: the dashboard's self-update is a git fast-forward, which an image can't do
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 LANG=C.UTF-8 \
    MAYA_UPDATE_CHECK=0
# The system libraries the engines' closure needs beyond the base image (the ROCm libraries themselves come bundled
# below): what the closure's non-ROCm entries are - libdrm, libdrm_amdgpu, libelf, libnuma, libz, libzstd, libstdc++ -
# under Ubuntu 24.04's package names. The host brings only its amdgpu kernel driver and /dev/kfd, no ROCm of its own.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates python3 python3-venv \
        libdrm2 libdrm-amdgpu1 libelf1t64 libnuma1 libstdc++6 libzstd1 zlib1g \
    && rm -rf /var/lib/apt/lists/*
# The ROCm libraries the engines load (the build stage's ldd closure of the three engines) and the rocBLAS /
# hipBLASLt kernel data for the architectures built, in the layout a ROCm installation has them in. The ld.so.conf
# entry makes /opt/rocm/lib the search path (the CUDA image needs none: its libraries come from the base image and the
# host driver); the symlink named as the build stage's /opt/rocm links to makes the runpath maya-ds4 and maya-mm3
# carry valid again - the loader skips a runpath entry it can't find, so this is belt and braces, not a requirement.
COPY --from=build /out/rocm/lib/ /opt/rocm/lib/
COPY --from=build /out/rocm-link.txt /tmp/rocm-link.txt
RUN echo "/opt/rocm/lib" > /etc/ld.so.conf.d/rocm.conf \
    && if [ -s /tmp/rocm-link.txt ]; then ln -s /opt/rocm "/opt/$(cat /tmp/rocm-link.txt)"; fi \
    && ldconfig \
    && rm /tmp/rocm-link.txt

# The release's files, less what only the tests, the benches and the builds use. The server (serve/server.py)
# and the pack builders (tools/iq_pack.py, tools/ds4/pack_gguf.py, tools/mm3/pack_gguf.py) run from this tree.
# data/glm5-synth.gguf (12 MB) stays: a build script's check packs it to check the pack builder works.
COPY --from=build /src /opt/maya
RUN rm -rf /opt/maya/.git /opt/maya/tests /opt/maya/bench /opt/maya/ref /opt/maya/third_party/wheels \
           /opt/maya/data/glm5-*-dumps*
# llama.cpp's gguf-py where setup.py puts it (tools/_paths.py looks there): the pack builders read the tokenizer with it
COPY --from=build /llama.cpp/gguf-py /opt/maya/third_party/llama.cpp/gguf-py
# setup.py's PY_PACKAGES, read from the release's own setup.py so a package a release adds reaches the image, less
# cmake and ninja (build tools). The list and the versions pip took are kept in /opt/maya/image/.
RUN mkdir -p /opt/maya/image && python3 - > /opt/maya/image/py-packages.txt <<'PY'
import ast, re
tree = ast.parse(open("/opt/maya/setup.py", encoding="utf-8").read())
found = [node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
         and any(isinstance(t, ast.Name) and t.id == "PY_PACKAGES" for t in node.targets)]
assert len(found) == 1, "setup.py: expected one PY_PACKAGES list"
packages = [p for p in ast.literal_eval(found[0])
            if re.split(r"[<>=!~;\[ ]", p, maxsplit=1)[0].lower() not in ("cmake", "ninja")]
assert "numpy" in packages, packages
print("\n".join(packages))
PY
RUN python3 -m venv /opt/maya/.venv \
    && /opt/maya/.venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/maya/.venv/bin/pip install --no-cache-dir -r /opt/maya/image/py-packages.txt \
    && /opt/maya/.venv/bin/pip freeze > /opt/maya/image/pip-freeze.txt
# the engines where maya.py's setup puts them: build/maya, build/maya-ds4, build/maya-mm3; strata-device next to
# them is the GPU self-test (it reports the card and, with --selftest, exercises a VRAM arena and a kernel)
COPY --from=build /out/bin/ /opt/maya/build/
COPY --from=build /out/cpu-flags.txt /out/hip-architectures.txt /opt/maya/image/

WORKDIR /opt/maya
# No entrypoint: the image serves a pack and a config made for it, on the AMD cards through /dev/kfd and /dev/dri
# (docs/DOCKER.md's CUDA page has the running shape; the AMD run needs --device /dev/kfd --device /dev/dri
# --group-add video and the render group's number instead of --gpus all).
CMD ["/opt/maya/.venv/bin/python", "/opt/maya/serve/server.py", "--help"]