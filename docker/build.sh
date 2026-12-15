#!/usr/bin/env bash
# Build a Docker image of Project Maya from one release, check it, and optionally push it. docs/DOCKER.md has the
# details. Run it from a checkout of this repository:
#
#   docker/build.sh                              # the release VERSION names (tag vX.Y.Z), CUDA 13
#   docker/build.sh --backend hip                # the AMD image: ROCm 10.2.0, the validated HIP architectures
#   docker/build.sh --backend hip --archs gfx1201  # ... for one card family (RX 9070 / R9700): smaller, faster
#   docker/build.sh --ref v1.1.51                # another release (any tag or commit of this repository)
#   docker/build.sh --cuda 12                    # CUDA 12: adds Volta (sm_70)
#   docker/build.sh --archs "86;89"              # only these CUDA architectures (a smaller, faster build)
#   docker/build.sh --image ghcr.io/<you>/maya --push
#   docker/build.sh --check-only <image>         # run the checks on an image built before
#
# Options:
#   --backend cuda|hip   which image: the CUDA one (docker/Dockerfile, the default) or the AMD HIP one
#                        (docker/Dockerfile.hip, ROCm 10.2.0)
#   --ref REF            what to build (default: tag v<VERSION>, else HEAD); built from `git archive REF`, so local
#                        changes and untracked files never reach the image
#   --cuda 13|12         (cuda) the CUDA base (default 13). 13: CUDA 13.0, archs 75;80;86;89;120, driver 580 or
#                        newer. 12: CUDA 12.9, archs 70;75;80;86;89;120, driver 575 or newer
#   --archs LIST         the architectures to compile for: cuda numbers ("86;89"), hip gfx names ("gfx1100;gfx1201");
#                        default: every architecture the backend is validated for
#   --image NAME         the image name (default project-maya); tagged NAME:<version>-cuda<13|12>, or for hip
#                        NAME:<version>-hip-<the archs, '_' between them>
#   --push               push the tag (NAME must include a registry you can push to)
#   --jobs N             compile jobs (default: half the CPU threads, as maya.py does; the compilers take GBs a job)
#   --check-only IMG     skip the build and check IMG (give --backend / --archs / --ref as it was built)
#
# Environment:
#   CONTAINER_ENGINE     the container CLI to build and check with (default docker; podman works:
#                        CONTAINER_ENGINE=podman docker/build.sh ...)
#
# Every check runs without a GPU, and a failure stops the run before anything is pushed:
#   - setup.py's llama.cpp pin is the one CMakeLists.txt names (when it names one);
#   - VERSION is the release (when REF is a vX.Y.Z tag);
#   - the engines were configured portable: MAYA_PORTABLE on, GGML_NATIVE off, GGML_AVX2 on, nothing above AVX2;
#   - they were configured for the architectures asked for - and, on hip, each engine carries that architecture's code;
#   - every library of maya, maya-ds4 and maya-mm3 resolves: the CUDA image leaves the host driver's (libcuda,
#     libnvidia-*) to the host; the HIP image bundles the engines' ROCm closure, so nothing may be missing;
#   - serve/server.py and the three pack builders start (--help);
#   - the expert profiles and MiniMax's chat template are there;
#   - gguf-py imports the way the tools find it, and tools/iq_pack.py indexes data/glm5-synth.gguf;
#   - every package in setup.py's PY_PACKAGES (less cmake and ninja) is installed at a version it accepts.
set -euo pipefail
export PYTHONUTF8="${PYTHONUTF8:-1}"

REF="" BACKEND=cuda CUDA=13 CUDA_GIVEN=0 ARCHS="" IMAGE="project-maya" PUSH=0 JOBS="" CHECK_ONLY=""
usage() { awk 'NR > 1 && !/^#/ {exit} NR > 1 {sub(/^# ?/, ""); print}' "$0"; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) BACKEND="${2:?--backend needs cuda or hip}"; shift 2 ;;
    --ref) REF="${2:?--ref needs a value}"; shift 2 ;;
    --cuda) CUDA="${2:?--cuda needs 13 or 12}"; CUDA_GIVEN=1; shift 2 ;;
    --archs) ARCHS="${2:?--archs needs a list}"; shift 2 ;;
    --image) IMAGE="${2:?--image needs a name}"; shift 2 ;;
    --push) PUSH=1; shift ;;
    --jobs) JOBS="${2:?--jobs needs a number}"; shift 2 ;;
    --check-only) CHECK_ONLY="${2:?--check-only needs an image}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[maya-docker] unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

say() { echo "[maya-docker] $*"; }
die() { echo "[maya-docker] ERROR: $*" >&2; exit 1; }
# the architectures asked for, normalized: sorted and deduplicated, ';' separated (hip_backend.cmake normalizes the
# list CMake records the same way, so the recorded list compares equal whatever order or duplicates came in)
norm_archs() { tr ';' '\n' <<<"$1" | sort -u | tr '\n' ';' | sed 's/;$//'; }
ENGINE="${CONTAINER_ENGINE:-docker}"
command -v "$ENGINE" >/dev/null || die "$ENGINE is not installed (CONTAINER_ENGINE=podman to build with podman)"

case "$BACKEND" in
  cuda)
    case "$CUDA" in
      13) CUDA_VERSION=13.0.0; default_archs="75;80;86;89;120" ;;
      12) CUDA_VERSION=12.9.1; default_archs="70;75;80;86;89;120" ;;
      *) die "--cuda takes 13 or 12, not '$CUDA'" ;;
    esac
    [[ "$ARCHS" =~ ^[0-9]+(;[0-9]+)*$ ]] || die "--archs takes numbers separated by ';', e.g. \"86;89\", not '$ARCHS'"
    ;;
  hip)
    # docker/Dockerfile.hip pins ROCm 10.2.0; the default architectures are cmake/hip_backend.cmake's validated ones
    [[ "$CUDA_GIVEN" == 0 ]] || die "--cuda is the CUDA backend's; the HIP image builds on ROCm 10.2.0"
    default_archs="gfx1100;gfx1201;gfx1151"
    [[ "$ARCHS" =~ ^gfx[0-9a-z]+(;gfx[0-9a-z]+)*$ ]] || die "--archs takes gfx names separated by ';', e.g. \"gfx1100;gfx1201\", not '$ARCHS'"
    ;;
  *) die "--backend takes cuda or hip, not '$BACKEND'" ;;
esac
ARCHS="${ARCHS:-$default_archs}"
[[ -z "$JOBS" || "$JOBS" =~ ^[1-9][0-9]*$ ]] || die "--jobs takes a positive number, not '$JOBS'"

root="$(git -C "$(dirname -- "${BASH_SOURCE[0]}")" rev-parse --show-toplevel 2>/dev/null)" \
  || die "run this from a git checkout of Project Maya"
if [[ -z "$REF" ]]; then
  v="$(tr -d '[:space:]' < "$root/VERSION")"
  if git -C "$root" rev-parse -q --verify "refs/tags/v$v^{commit}" >/dev/null; then REF="v$v"; else REF=HEAD; fi
fi
commit="$(git -C "$root" rev-parse -q --verify "$REF^{commit}")" || die "'$REF' is not a tag or commit of this repository"
version="$(git -C "$root" show "$commit:VERSION" | tr -d '[:space:]')"
[[ -n "$version" ]] || die "VERSION is empty at $REF"
if [[ "$REF" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  [[ "$version" == "${REF#v}" ]] || die "VERSION at $REF says '$version', not ${REF#v}"
fi
if [[ "$BACKEND" == hip ]]; then tag="$IMAGE:$version-hip-${ARCHS//;/_}"; else tag="$IMAGE:$version-cuda$CUDA"; fi

# ── checks on a built image ─────────────────────────────────────────────────────────────────────────
check_image() {
  local ref="$1" flags archs want got_archs got missing out e a
  local run=("$ENGINE" run --rm --entrypoint)

  flags="$("${run[@]}" cat "$ref" /opt/maya/image/cpu-flags.txt 2>/dev/null)" \
    || die "$ref has no /opt/maya/image/cpu-flags.txt: not built by this recipe"
  python3 - "$flags" <<'PY' || die "the engines are not a portable (AVX2-baseline) build"
import sys
seen = {}
for line in sys.argv[1].splitlines():
    name, _, value = line.partition("=")
    seen[name.split(":")[0]] = value.strip().upper()
bad = [] if seen else ["no CPU settings recorded"]
for name, want in (("MAYA_PORTABLE", "ON"), ("GGML_NATIVE", "OFF"), ("GGML_AVX2", "ON")):
    if seen and seen.get(name) != want:
        bad.append(f"{name}={seen.get(name, '(unset)')}, want {want}")
for name, value in sorted(seen.items()):
    if name.startswith(("GGML_AVX512", "GGML_AVX_VNNI", "GGML_AMX_")) and value != "OFF":
        bad.append(f"{name}={value}, want OFF (above the AVX2 baseline)")
for m in bad:
    print(f"[maya-docker]   {m}", file=sys.stderr)
sys.exit(1 if bad else 0)
PY
  say "check: the engines were configured portable (MAYA_PORTABLE on, GGML_NATIVE off, nothing above AVX2)"

  if [[ "$BACKEND" == hip ]]; then
    archs="$("${run[@]}" cat "$ref" /opt/maya/image/hip-architectures.txt 2>/dev/null | tr -d '[:space:]')" \
      || die "$ref has no /opt/maya/image/hip-architectures.txt"
    want="$(norm_archs "$ARCHS")"
    got_archs="$(norm_archs "$archs")"
    [[ "$got_archs" == "$want" ]] || die "the engines were configured for '$got_archs', not '$want'"
  else
    archs="$("${run[@]}" cat "$ref" /opt/maya/image/cuda-architectures.txt 2>/dev/null | tr -d '[:space:]')" \
      || die "$ref has no /opt/maya/image/cuda-architectures.txt"
    [[ "$archs" == "$ARCHS" ]] || die "the engines were configured for '$archs', not '$ARCHS'"
  fi
  got="$("${run[@]}" cat "$ref" /opt/maya/VERSION 2>/dev/null | tr -d '[:space:]')" || die "$ref has no /opt/maya/VERSION"
  [[ "$got" == "$version" ]] || die "/opt/maya/VERSION says '$got', not $version"
  say "check: $BACKEND architectures $ARCHS, VERSION $version"

  # The CUDA image leaves the host driver's libraries (libcuda, libnvidia-*) to the host; the HIP image bundles the
  # engines' ROCm closure, so on hip nothing may be missing at all - and each engine must carry the archs asked for
  for e in maya maya-ds4 maya-mm3; do
    "${run[@]}" test "$ref" -x "/opt/maya/build/$e" || die "$ref has no /opt/maya/build/$e"
    if [[ "$BACKEND" == hip ]]; then
      missing="$("${run[@]}" ldd "$ref" "/opt/maya/build/$e" | grep 'not found' || true)"
      for a in $(tr ';' ' ' <<<"$ARCHS"); do
        # the flags after sh -c, not before the image: podman parses anything before it as its own
        "${run[@]}" sh "$ref" -c "grep -a -q '$a' '/opt/maya/build/$e'" || die "$e carries no code for $a"
      done
    else
      missing="$("${run[@]}" ldd "$ref" "/opt/maya/build/$e" | grep 'not found' | grep -v -E 'libcuda\.so|libnvidia' || true)"
    fi
    [[ -z "$missing" ]] || die "libraries of build/$e missing from the image:
$missing"
  done
  if [[ "$BACKEND" == hip ]]; then
    say "check: every library of maya, maya-ds4 and maya-mm3 resolves; each engine carries the archs asked for"
  else
    say "check: every library of maya, maya-ds4 and maya-mm3 resolves except the host driver's"
  fi

  for e in serve/server.py tools/iq_pack.py tools/ds4/pack_gguf.py tools/mm3/pack_gguf.py; do
    out="$("${run[@]}" /opt/maya/.venv/bin/python "$ref" "/opt/maya/$e" --help 2>&1)" || die "$e --help failed:
$out"
  done
  for e in data/expert-profile-glm.bin data/expert-profile-qwen.bin data/expert-profile-ds4.bin data/expert-profile-mm3.bin \
           tools/mm3/chat_template.jinja; do
    "${run[@]}" test "$ref" -s "/opt/maya/$e" || die "$e is missing from the image"
  done
  say "check: serve/server.py and the three pack builders start; the expert profiles and MiniMax's chat template are there"

  # The release's 12 MB synthetic GLM-5 model has no tokenizer, so the pack builder's last step (the tokenizer)
  # can't run on it: the check wants the index and the dense weights.
  out="$("${run[@]}" sh "$ref" -c 'cd /opt/maya \
    && .venv/bin/python -c "import sys; sys.path.insert(0, \"tools\"); import _paths; _paths.add_gguf_py(); import gguf" \
    && { .venv/bin/python tools/iq_pack.py --gguf data/glm5-synth.gguf --out /tmp/pack --compat-bf16 >/tmp/pack.log 2>&1
         if test -s /tmp/pack/index.txt && test -s /tmp/pack/dense.bin; then echo ok; else tail -5 /tmp/pack.log; echo failed; fi; }' 2>&1)" || true
  [[ "$(tail -1 <<<"$out")" == ok ]] || die "gguf-py or the pack builder doesn't work in the image:
$out"
  say "check: gguf-py imports and tools/iq_pack.py indexes data/glm5-synth.gguf"

  # read from the image's own setup.py, so a package the release adds and the image lacks fails here
  out="$("$ENGINE" run --rm -i --entrypoint /opt/maya/.venv/bin/python "$ref" - 2>&1 <<'PY'
import ast, sys
from importlib import metadata
from pip._vendor.packaging.requirements import Requirement
tree = ast.parse(open("/opt/maya/setup.py", encoding="utf-8").read())
found = [node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
         and any(isinstance(t, ast.Name) and t.id == "PY_PACKAGES" for t in node.targets)]
if len(found) != 1:
    sys.exit("setup.py has no single PY_PACKAGES list")
bad, n = [], 0
for spec in ast.literal_eval(found[0]):
    req = Requirement(spec)
    if req.name.lower() in ("cmake", "ninja"):
        continue
    n += 1
    try:
        version = metadata.version(req.name)
    except metadata.PackageNotFoundError:
        bad.append(f"{spec}: not installed")
        continue
    if req.specifier and not req.specifier.contains(version, prereleases=True):
        bad.append(f"{spec}: {version} installed")
print("\n".join(bad))
print("ok" if n and not bad else "failed")
PY
)" || true
  [[ "$(tail -1 <<<"$out")" == ok ]] || die "the image's .venv lacks packages setup.py installs:
$out"
  say "check: every package in setup.py's PY_PACKAGES (less cmake and ninja) is installed at a version it accepts"
}

if [[ -n "$CHECK_ONLY" ]]; then
  check_image "$CHECK_ONLY"
  say "$CHECK_ONLY passes every check"
  exit 0
fi

# ── the build ───────────────────────────────────────────────────────────────────────────────────────
llama="$(git -C "$root" show "$commit:setup.py" | grep -m1 -E '^LLAMA_CPP_COMMIT *= *"[0-9a-f]{40}"' | grep -o -E '[0-9a-f]{40}' || true)"
[[ -n "$llama" ]] || die "setup.py at $REF has no LLAMA_CPP_COMMIT"
cmake_pin="$(git -C "$root" show "$commit:CMakeLists.txt" | grep -m1 -E 'GIT_TAG +[0-9a-f]{40}' | grep -o -E '[0-9a-f]{40}' || true)"
[[ -z "$cmake_pin" || "$cmake_pin" == "$llama" ]] \
  || die "setup.py pins llama.cpp $llama but CMakeLists.txt names $cmake_pin"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
git -C "$root" archive "$commit" | tar -x -C "$work"
if [[ "$BACKEND" == hip ]]; then
  dockerfile="$root/docker/Dockerfile.hip"
  build_args=(--build-arg "HIP_ARCHITECTURES=$ARCHS" --build-arg "LLAMA_CPP_COMMIT=$llama")
  backend_desc="HIP ROCm 10.2.0, archs $ARCHS"
else
  dockerfile="$root/docker/Dockerfile"
  build_args=(--build-arg "CUDA_VERSION=$CUDA_VERSION" --build-arg "CUDA_ARCHITECTURES=$ARCHS" --build-arg "LLAMA_CPP_COMMIT=$llama")
  backend_desc="CUDA $CUDA_VERSION, archs $ARCHS"
fi
[[ -z "$JOBS" ]] || build_args+=(--build-arg "JOBS=$JOBS")
say "building $tag from $REF (${commit:0:8}): $backend_desc, AVX2 baseline, llama.cpp ${llama:0:7}${JOBS:+, $JOBS jobs}"
"$ENGINE" build --pull -f "$dockerfile" "${build_args[@]}" \
  --label "org.opencontainers.image.title=project-maya" \
  --label "org.opencontainers.image.description=Project Maya $version (text only), $backend_desc, AVX2 baseline" \
  --label "org.opencontainers.image.source=https://github.com/mw00/project-maya" \
  --label "org.opencontainers.image.revision=$commit" \
  --label "org.opencontainers.image.version=$version" \
  --label "org.opencontainers.image.licenses=MIT" \
  -t "$tag" "$work"

check_image "$tag"

if [[ "$PUSH" != 1 ]]; then
  say "built and checked $tag (not pushed; --push publishes)"
  exit 0
fi
"$ENGINE" push -q "$tag" >/dev/null
digest="$("$ENGINE" image inspect "$tag" --format '{{join .RepoDigests "\n"}}' | grep -m1 "^${IMAGE}@" || true)"
say "pushed $tag${digest:+ = $digest}"
