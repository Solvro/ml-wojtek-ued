#!/usr/bin/env bash
# Sparse checkout keeps the other robots and USD assets off the training node.
set -euo pipefail
pin=d87167d022441480821c5b952781b51ff7521b4c
assets="$(dirname "$0")/../../assets"
dest="$assets/deep_robotics_model"
if [[ -d "$dest" ]]; then
  [[ "$(git -C "$dest" rev-parse HEAD)" == "$pin" ]] || {
    echo "$dest is not at the required Lite3 commit $pin" >&2
    exit 1
  }
  exit 0
fi
tmp="$(mktemp -d "$assets/.lite3.XXXXXXXX")"
trap 'rm -rf "$tmp"' EXIT
git -C "$tmp" init -q
git -C "$tmp" remote add origin https://github.com/DeepRoboticsLab/deep_robotics_model.git
git -C "$tmp" sparse-checkout set Lite3/mjcf
git -C "$tmp" fetch --filter=blob:none --depth=1 origin "$pin"
git -C "$tmp" checkout --detach FETCH_HEAD
# Publish only a complete checkout. A concurrent builder may have won the race.
python3 - "$tmp" "$dest" <<'PY'
import os
import sys

try:
    os.rename(sys.argv[1], sys.argv[2])
except OSError:
    if not os.path.isfile(os.path.join(sys.argv[2], "Lite3/mjcf/Lite3.xml")):
        raise
PY
