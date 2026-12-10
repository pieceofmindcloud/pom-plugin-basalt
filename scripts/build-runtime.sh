#!/usr/bin/env bash
# Installs the Basalt runtime into build/runtime from the release engine.lock
# pins: the official archive (size and SHA-256 checked), unpacked as is, plus
# the .venv its bin/basalt serve uses, with the archive's own pinned
# requirements.txt. Nothing of Basalt is built or patched here, and the
# runtime is never committed nor embedded in the library.
#
#   scripts/build-runtime.sh [--archive <basalt-vX.Y.Z-linux-*.tar.gz>] [--python <python3.12+>]
#
# Run it where the runtime will run (the POM node image, Ubuntu 24.04): the
# .venv points at that machine's Python. The archive needs glibc 2.38+ and
# the CUDA 13 runtime libraries (the node's release image has them).
#
# Layout the plugin expects (src/launch.rs, is_runtime):
#   build/runtime/bin/basalt          the engine and `serve` launcher
#   build/runtime/serve/ ...          Basalt's Python server, as released
#   build/runtime/.venv/bin/python    Python with requirements.txt
#   build/runtime/RUNTIME.json        {"version", "engine_commit", "platform"}
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
# shellcheck disable=SC1091
source "$root/engine.lock"
archive="" python="${PYTHON:-python3}"
while (($# > 0)); do
  case "$1" in
    --archive) archive="$(cd "$(dirname "$2")" && pwd -P)/$(basename "$2")"; shift 2 ;;
    --python) python="$2"; shift 2 ;;
    *) printf 'build-runtime: unknown argument %s\n' "$1" >&2; exit 2 ;;
  esac
done

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) platform=linux-x86_64 asset="$ASSET_LINUX_X86_64" size="$SIZE_LINUX_X86_64" sha="$SHA256_LINUX_X86_64" ;;
  Linux-aarch64) platform=linux-aarch64 asset="$ASSET_LINUX_AARCH64" size="$SIZE_LINUX_AARCH64" sha="$SHA256_LINUX_AARCH64" ;;
  *) printf 'build-runtime: Basalt publishes no Linux archive for %s\n' "$(uname -sm)" >&2; exit 3 ;;
esac

"$python" -c 'import sys; sys.exit(sys.version_info < (3, 12))' \
  || { printf 'build-runtime: %s is older than Python 3.12\n' "$python" >&2; exit 3; }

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

"$python" -m venv "$staging/.venv"
"$staging/.venv/bin/python" -m pip install --quiet --disable-pip-version-check \
  -r "$staging/requirements.txt"

printf '{"version": "%s", "engine_commit": "%s", "platform": "%s"}\n' \
  "${ENGINE_VERSION#v}" "$ENGINE_COMMIT" "$platform" > "$staging/RUNTIME.json"
rm -rf "$out"
mv "$staging" "$out"
# A venv records its own path: rebuild it in place after the move.
"$python" -m venv "$out/.venv" >/dev/null
printf 'build-runtime: Basalt %s at %s\n' "$ENGINE_VERSION" "$out"
