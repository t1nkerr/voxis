"""Which copy of Voxis is running.

A machine can hold several copies: the installed `voxis` command and any source checkout run with `uv run`. They can
be at different commits, and a checkout's environment can carry different helper binaries, so every run says which
copy it is: on stderr when it is a development checkout, in `voxis --version` and `voxis doctor`, and in run.json.
"""

from __future__ import annotations

import functools
import importlib.metadata
import json
import os
import subprocess
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote, urlparse

from voxis import __version__

PINNED = "pinned"
CHECKOUT = "checkout"
INSTALLED = "installed"


@dataclass(frozen=True)
class InstallInfo:
    kind: str
    source: str | None
    commit: str | None
    dirty: bool | None = None

    def describe(self) -> str:
        if self.kind == PINNED:
            return f"installed from commit {_short(self.commit)} of {self.source}"
        if self.kind == CHECKOUT:
            state = ""
            if self.commit is not None:
                state = f" at commit {_short(self.commit)}" + (" with uncommitted changes" if self.dirty else "")
            return f"development checkout {self.source}{state}"
        return f"installed from {self.source}" if self.source else "installed (source unknown)"

    def to_json(self) -> dict[str, Any]:
        return {
            "version": __version__,
            "install": self.kind,
            "source": self.source,
            "commit": self.commit,
            "uncommitted_changes": self.dirty,
        }


def checkout_warning(info: InstallInfo) -> str | None:
    if info.kind != CHECKOUT:
        return None
    return (
        f"voxis: note: running the {info.describe()}, not the installed `voxis` command. "
        "For normal use run `voxis` from PATH (see README: Which voxis to run)."
    )


@functools.cache
def install_info() -> InstallInfo:
    # Provenance is informational: unreadable or malformed metadata must never stop a command.
    unknown = InstallInfo(kind=INSTALLED, source=None, commit=None)
    try:
        raw = importlib.metadata.distribution("voxis").read_text("direct_url.json")
        data = json.loads(raw) if raw else None
    except (importlib.metadata.PackageNotFoundError, OSError, ValueError):
        return unknown
    if not isinstance(data, dict):
        return unknown
    url = str(data.get("url") or "")
    source = unquote(urlparse(url).path) if url.startswith("file://") else (url or None)
    vcs = data.get("vcs_info")
    if isinstance(vcs, dict) and vcs.get("commit_id"):
        return InstallInfo(kind=PINNED, source=source, commit=str(vcs["commit_id"]))
    dir_info = data.get("dir_info")
    if isinstance(dir_info, dict) and dir_info.get("editable"):
        commit, dirty = _git_state(source)
        return InstallInfo(kind=CHECKOUT, source=source, commit=commit, dirty=dirty)
    return InstallInfo(kind=INSTALLED, source=source, commit=None)


def _git_state(path: str | None) -> tuple[str | None, bool | None]:
    if not path:
        return None, None
    # An inherited GIT_DIR/GIT_WORK_TREE (e.g. inside a git hook) would point git at another repo.
    env = {k: v for k, v in os.environ.items() if k not in {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"}}
    try:
        head = subprocess.run(
            ["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, env=env
        )
        # Untracked files count: a new, not-yet-added module changes behaviour too.
        status = subprocess.run(
            ["git", "-C", path, "status", "--porcelain"], capture_output=True, text=True, timeout=5, env=env
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    if head.returncode != 0:
        return None, None
    return head.stdout.strip(), (bool(status.stdout.strip()) if status.returncode == 0 else None)


def _short(commit: str | None) -> str:
    return commit[:7] if commit else "unknown"
