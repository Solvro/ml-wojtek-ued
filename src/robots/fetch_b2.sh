#!/usr/bin/env bash
# Fetch only the B2 model, meshes and upstream licence.
set -euo pipefail
pin=1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d
assets="$(dirname "$0")/../../assets"
dest="$assets/unitree_mujoco"
ready() {
  [[ -f "$dest/unitree_robots/b2/b2.xml" && -f "$dest/LICENSE" ]] &&
    [[ "$(git -C "$dest" rev-parse HEAD)" == "$pin" ]]
}
if [[ -e "$dest" ]]; then
  ready || { echo "Expected the pinned B2 model at $dest ($pin)" >&2; exit 1; }
  exit 0
fi
mkdir -p "$assets"
tmp="$(mktemp -d "$assets/.b2.XXXXXXXX")"
trap 'rm -rf "$tmp"' EXIT
git -C "$tmp" init -q
git -C "$tmp" remote add origin https://github.com/unitreerobotics/unitree_mujoco.git
git -C "$tmp" sparse-checkout set unitree_robots/b2
git -C "$tmp" fetch --filter=blob:none --depth=1 origin "$pin"
git -C "$tmp" checkout --detach FETCH_HEAD
# Publish atomically. Accept a concurrent checkout only at the same pin.
python3 - "$tmp" "$dest" <<'PY' || ready
import os
import sys

os.rename(sys.argv[1], sys.argv[2])
PY
