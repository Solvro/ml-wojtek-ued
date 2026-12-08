"""Code, physics backend and software versions that produced a run."""

import logging
import re
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import jax

SOURCE_ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ("jax", "mujoco", "mujoco-mjx", "warp-lang", "brax")
logger = logging.getLogger(__name__)


def source_revision(root: Path) -> tuple[str | None, bool | None]:
    """Read the archived commit or the working tree containing this src/."""
    stamp = root / "src/training/archive-commit"
    try:
        commit = stamp.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        commit = ""
    if re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", commit):
        return commit, False
    # In a copy without .git, the cwd or an enclosing clone can be unrelated.
    try:
        if not (root / ".git").exists():
            return None, None
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            encoding="ascii",
        ).strip()
        changes = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=root,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError, UnicodeError):
        return None, None
    return commit, bool(changes)


def installed_version(package: str) -> str | None:
    try:
        return version(package)
    except (OSError, PackageNotFoundError, UnicodeError):
        return None


def run_provenance(backend: str, policy: Any) -> dict[str, Any]:
    """The env's resolved physics backend and the trained policy's device."""
    commit, dirty = source_revision(SOURCE_ROOT)
    if commit is None:
        logger.warning(
            "Training commit is unknown: no readable Git revision or "
            "archived commit stamp in %s",
            SOURCE_ROOT,
        )
    device = jax.tree.leaves(policy)[0].device
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "backend": backend,
        "device": str(device),
        "device_kind": device.device_kind,
        "versions": {pkg: installed_version(pkg) for pkg in PACKAGES},
    }
