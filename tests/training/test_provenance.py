import io
import re
import subprocess
import tarfile
from pathlib import Path

import jax.numpy as jnp
import pytest

from training import provenance
from training.provenance import SOURCE_ROOT, run_provenance, source_revision


def test_provenance_reports_runtime() -> None:
    param = jnp.zeros(1)
    facts = run_provenance("jax", {"params": {"bias": param}})
    assert facts["device"] == str(param.device)
    assert (
        facts["backend"] == "jax" and facts["device"] and facts["device_kind"]
    )
    assert re.fullmatch(r"[a-f0-9]{40,64}", facts["git_commit"])
    assert isinstance(facts["git_dirty"], bool)
    packages = {"jax", "mujoco", "mujoco-mjx", "warp-lang", "brax"}
    assert facts["versions"].keys() == packages and all(
        facts["versions"].values()
    )


def test_live_and_archived_commit(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", *args], cwd=repo)

    git("init", "--quiet")
    stamp = Path("src/training/archive-commit")
    (repo / stamp.parent).mkdir(parents=True)
    for path in (Path(".gitattributes"), stamp):
        (repo / path).write_bytes((SOURCE_ROOT / path).read_bytes())
    git("add", ".")
    git(
        "-c",
        "user.name=T",
        "-c",
        "user.email=t@example.org",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "source",
    )
    commit = git("rev-parse", "HEAD").decode().strip()
    assert source_revision(repo) == (commit, False)

    frozen = repo / "frozen"
    frozen.mkdir()
    with tarfile.open(fileobj=io.BytesIO(git("archive", "HEAD", "src"))) as tar:
        tar.extractall(frozen, filter="data")
    assert source_revision(repo) == (commit, True)
    git("add", "frozen")
    git(
        "-c",
        "user.name=T",
        "-c",
        "user.email=t@example.org",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "new head",
    )
    assert source_revision(repo)[0] != commit
    assert source_revision(frozen) == (commit, False)
    (frozen / stamp).unlink()
    assert source_revision(frozen) == (None, None)


@pytest.mark.parametrize("failure", ["missing_git", "git_refused"])
def test_unknown_commit_warns_once_and_preserves_runtime(
    failure: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # An unreadable checkout, e.g. git's shared-ownership check.
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(provenance, "SOURCE_ROOT", tmp_path)
    if failure == "missing_git":
        monkeypatch.setenv("PATH", str(tmp_path))
    else:
        # A .git directory without a repository makes git exit nonzero.
        monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    param = jnp.zeros(1)
    facts = run_provenance("jax", {"params": param})
    assert (facts["git_commit"], facts["git_dirty"]) == (None, None)
    assert facts["device"] == str(param.device)
    assert facts["versions"]["jax"]
    assert (
        len([r for r in caplog.records if r.name == provenance.__name__]) == 1
    )
    assert "commit is unknown" in caplog.text


def test_missing_package_version_is_unknown() -> None:
    assert provenance.installed_version("absent-quadruped-test-package") is None
