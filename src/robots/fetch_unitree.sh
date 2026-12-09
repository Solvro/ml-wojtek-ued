#!/usr/bin/env bash
# Materialize each requested robot in the shared, pinned vendor checkout.
set -euo pipefail
pin=1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d
robot=${1:?expected a2 or b2}
case "$robot" in a2|b2) ;; *) exit 2 ;; esac
assets="$(dirname "$0")/../../assets"
dest="$assets/unitree_mujoco"

select_robot() {
  local repo="$1"
  local patterns=(/LICENSE)
  if [[ "$robot" == b2 || -f "$repo/unitree_robots/b2/b2.xml" ]]; then
    patterns+=(/unitree_robots/b2/)
  fi
  if [[ "$robot" == a2 || -f "$repo/unitree_robots/a2/a2.xml" ]]; then
    patterns+=(/unitree_robots/a2/a2.xml '/unitree_robots/a2/meshes/*.STL')
  fi
  git -C "$repo" sparse-checkout set --no-cone -- "${patterns[@]}"
}

extend_checkout() {
  [[ "$(git -C "$dest" rev-parse HEAD)" == "$pin" ]] ||
    { echo "Expected Unitree model revision $pin at $dest" >&2; return 1; }
  [[ -s "$dest/unitree_robots/$robot/$robot.xml" && -s "$dest/LICENSE" ]] || select_robot "$dest"
}

if [[ -e "$dest" ]]; then
  extend_checkout
else
  mkdir -p "$assets"
  tmp="$(mktemp -d "$assets/.unitree.XXXXXXXX")"
  trap 'rm -rf "$tmp"' EXIT
  git -C "$tmp" init -q
  git -C "$tmp" remote add origin https://github.com/unitreerobotics/unitree_mujoco.git
  select_robot "$tmp"
  git -C "$tmp" fetch --filter=blob:none --depth=1 origin "$pin"
  git -C "$tmp" checkout --detach FETCH_HEAD
  python3 - "$tmp" "$dest" <<'PY' || extend_checkout
import os
import sys

os.rename(sys.argv[1], sys.argv[2])
PY
fi
