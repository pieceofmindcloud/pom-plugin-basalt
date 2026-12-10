#!/usr/bin/env bash
# Installs the Basalt runtime into build/runtime from the release engine.lock
# pins: the official archive (size and SHA-256 checked), unpacked as is, plus
# the .venv its bin/basalt serve uses and the CUDA 13 libraries it links.
# Nothing of Basalt is built or patched here, and the runtime is never
# committed nor embedded in the library.
#
#   scripts/build-runtime.sh [--archive <basalt-vX.Y.Z-linux-*.tar.gz>]
#                            [--target-python /usr/bin/python3.12] [--pip "python3 -m pip"]
#
# It runs on the host, not in the node: the node image has Python 3.12 but no
# pip or ensurepip. The host's pip installs only binary wheels for the target
# Python (--python-version, --platform; no package code runs), and the .venv
# is written by hand around the node's interpreter (--target-python, the
# Ubuntu 24.04 node image's by default), so the folder runs inside the node.
#
# Layout the plugin expects (src/launch.rs, is_runtime):
#   build/runtime/bin/basalt          the engine and `serve` launcher
#   build/runtime/serve/ ...          Basalt's Python server, as released
#   build/runtime/.venv/bin/python    -> the node's Python, with requirements.txt
#   build/runtime/lib/                libcudart, libcublas, libcublasLt (CUDA 13)
#   build/runtime/RUNTIME.json        {"version", "engine_commit", "platform"}
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
# shellcheck disable=SC1091
source "$root/engine.lock"
archive="" target_python="/usr/bin/python3.12" pip="${PIP:-python3 -m pip}"
while (($# > 0)); do
  case "$1" in
    --archive) archive="$(cd "$(dirname "$2")" && pwd -P)/$(basename "$2")"; shift 2 ;;
    --target-python) target_python="$2"; shift 2 ;;
    --pip) pip="$2"; shift 2 ;;
    *) printf 'build-runtime: unknown argument %s\n' "$1" >&2; exit 2 ;;
  esac
done
py_version="$(basename "$target_python" | sed -n 's/^python\([0-9]\+\.[0-9]\+\)$/\1/p')"
[[ -n "$py_version" ]] || { printf 'build-runtime: --target-python must end in pythonX.Y\n' >&2; exit 2; }

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) platform=linux-x86_64 wheel_platform=manylinux_2_28_x86_64 asset="$ASSET_LINUX_X86_64" size="$SIZE_LINUX_X86_64" sha="$SHA256_LINUX_X86_64" ;;
  Linux-aarch64) platform=linux-aarch64 wheel_platform=manylinux_2_28_aarch64 asset="$ASSET_LINUX_AARCH64" size="$SIZE_LINUX_AARCH64" sha="$SHA256_LINUX_AARCH64" ;;
  *) printf 'build-runtime: Basalt publishes no Linux archive for %s\n' "$(uname -sm)" >&2; exit 3 ;;
esac

downloads="$root/build/downloads"
mkdir -p "$downloads"
if [[ -z "$archive" ]]; then
  archive="$downloads/$asset"
  if [[ ! -f "$archive" ]] || [[ "$(stat -c %s "$archive")" != "$size" ]]; then
    curl -fL --retry 3 -o "$archive.part" \
      "$ENGINE_REPOSITORY/releases/download/$ENGINE_VERSION/$asset"
    mv "$archive.part" "$archive"
  fi
fi
[[ "$(stat -c %s "$archive")" == "$size" ]] \
  || { printf 'build-runtime: %s is not %s bytes\n' "$archive" "$size" >&2; exit 4; }
printf '%s  %s\n' "$sha" "$archive" | sha256sum -c --quiet - \
  || { printf 'build-runtime: %s does not match engine.lock\n' "$archive" >&2; exit 4; }

out="$root/build/runtime"
staging="$root/build/runtime.new"
rm -rf "$staging"
mkdir -p "$staging"
tar -xzf "$archive" -C "$staging" --strip-components=1
[[ -x "$staging/bin/basalt" ]] || { printf 'build-runtime: no bin/basalt in %s\n' "$asset" >&2; exit 4; }

# Binary wheels only, for the node's Python and platform.
wheels=(--quiet --disable-pip-version-check --only-binary=:all: --implementation cp
  --python-version "$py_version")
arch="${wheel_platform#manylinux_2_28_}"
# pip matches --platform tags exactly: every manylinux tag glibc 2.39 runs.
for tag in manylinux_2_39 manylinux_2_35 manylinux_2_34 manylinux_2_28 manylinux_2_27 manylinux_2_17 manylinux2014; do
  wheels+=(--platform "${tag}_${arch}")
done
venv="$staging/.venv"
site="$venv/lib/python$py_version/site-packages"
mkdir -p "$venv/bin" "$site"
$pip install "${wheels[@]}" --target "$site" -r "$staging/requirements.txt"
cat > "$venv/pyvenv.cfg" <<CFG
home = $(dirname "$target_python")
include-system-site-packages = false
version = $py_version
CFG
ln -s "$target_python" "$venv/bin/python"
ln -s python "$venv/bin/python3"

# The CUDA 13 libraries bin/basalt links, from NVIDIA's wheels (engine.lock).
cuda="$root/build/cuda-wheels"
rm -rf "$cuda"
$pip install "${wheels[@]}" --no-deps --target "$cuda" "$CUDA_RUNTIME_WHEEL" "$CUBLAS_WHEEL"
mkdir -p "$staging/lib"
find "$cuda" \( -name 'libcudart.so.13*' -o -name 'libcublas.so.13*' -o -name 'libcublasLt.so.13*' \) \
  -exec cp -a {} "$staging/lib/" \;
for lib in libcudart.so.13 libcublas.so.13 libcublasLt.so.13; do
  [[ -e "$staging/lib/$lib" ]] || { printf 'build-runtime: %s missing from the CUDA wheels\n' "$lib" >&2; exit 4; }
done
rm -rf "$cuda"

printf '{"version": "%s", "engine_commit": "%s", "platform": "%s"}\n' \
  "${ENGINE_VERSION#v}" "$ENGINE_COMMIT" "$platform" > "$staging/RUNTIME.json"
rm -rf "$out"
mv "$staging" "$out"
printf 'build-runtime: Basalt %s at %s\n' "$ENGINE_VERSION" "$out"
