"""Code, physics backend and software versions that produced a run."""

import re
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Any

import jax

SOURCE_ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ("jax", "mujoco", "mujoco-mjx", "warp-lang", "brax")


def source_revision(root: Path) -> tuple[str | None, bool | None]:
    """Read the archived commit or the working tree containing this src/."""
    stamp = root / "src/training/archive-commit"
    if stamp.is_file():
        commit = stamp.read_text().strip()
        if re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", commit):
            return commit, False
    # In a copy without .git, the cwd or an enclosing clone can be unrelated.
    if not (root / ".git").exists():
        return None, None
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=normal"], cwd=root
    )
    return commit, bool(changes)


def run_provenance(backend: str, policy: Any) -> dict[str, Any]:
    """The env's resolved physics backend and the trained policy's device."""
    commit, dirty = source_revision(SOURCE_ROOT)
    device = jax.tree.leaves(policy)[0].device
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "backend": backend,
        "device": str(device),
        "device_kind": device.device_kind,
        "versions": {package: version(package) for package in PACKAGES},
    }
