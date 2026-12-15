# syntax=docker/dockerfile:1
#
# A Linux image of Project Maya for AMD cards: the engines compiled for a list of HIP architectures (gfx1100 = RX 7000,
# gfx1201 = RX 9070 / Radeon AI PRO R9700, gfx1151 = Strix Halo, ...), the server and the pack builders, and the Python
# packages setup.py installs. docker/Dockerfile is the CUDA counterpart; docs/DOCKER.md says the HIP build isn't part of
# that recipe, this one is the AMD path, built the way maya.py's setup compiles its HIP build (--backend hip), with two
# differences:
#   - MAYA_PORTABLE=ON: ggml's CPU code for an AVX2 baseline instead of the build machine's own CPU (as the CUDA image);
#   - CMAKE_HIP_ARCHITECTURES from HIP_ARCHITECTURES (one code object per architecture) instead of the PC's own cards.
# Text only: the vision encoder and the DFlash2 drafter are not built or fetched.
#
# The build stage is AMD's own ROCm container (the one Strata's HIP CI pins: rocm/dev-ubuntu-24.04:7.2.4-complete),
# which carries the hip compiler, hipBLAS and the rocBLAS/Tensile kernel libraries. The runtime stage is the same image
# for now: the engines link the ROCm libraries dynamically, and the slimming path (a plain Ubuntu runtime with the ROCm
# libraries bundled next to the engines, or a rocm runtime base) is the next step, not this one's.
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
    for t in maya maya-ds4 maya-mm3; do cmake --build /build --target "$t" -j "$jobs" || exit 1; done; \
    ccache --show-stats
# The CPU settings and the HIP architectures the tree was configured with, read from CMakeCache.txt (the counterpart
# of the CUDA image's cuda-architectures.txt, for a build script's checks)
RUN mkdir -p /out/bin && for t in maya maya-ds4 maya-mm3; do cp "/build/$t" "/out/bin/$t" || exit 1; done \
    && grep -E '^(MAYA_PORTABLE|GGML_NATIVE|GGML_AVX[A-Z0-9_]*|GGML_FMA|GGML_F16C|GGML_BMI2|GGML_AMX_[A-Z0-9_]*):' \
         /build/CMakeCache.txt > /out/cpu-flags.txt \
    && sed -n 's/^CMAKE_HIP_ARCHITECTURES:[A-Z]*=//p' /build/CMakeCache.txt > /out/hip-architectures.txt

FROM ${ROCM_IMAGE}:${ROCM_TAG}
# MAYA_UPDATE_CHECK=0: the dashboard's self-update is a git fast-forward, which an image can't do
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 LANG=C.UTF-8 \
    MAYA_UPDATE_CHECK=0
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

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
# the engines where maya.py's setup puts them: build/maya, build/maya-ds4, build/maya-mm3
COPY --from=build /out/bin/ /opt/maya/build/
COPY --from=build /out/cpu-flags.txt /out/hip-architectures.txt /opt/maya/image/

WORKDIR /opt/maya
# No entrypoint: the image serves a pack and a config made for it, on the AMD cards through /dev/kfd and /dev/dri
# (docs/DOCKER.md's CUDA page has the running shape; the AMD run needs --device /dev/kfd --device /dev/dri
# --group-add video and the render group's number instead of --gpus all).
CMD ["/opt/maya/.venv/bin/python", "/opt/maya/serve/server.py", "--help"]