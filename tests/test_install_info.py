from __future__ import annotations

import io
import json
from collections.abc import Iterator
from typing import Any

import pytest
from pytest import MonkeyPatch

from voxis import install_info as info_module
from voxis.cli import main
from voxis.doctor import run_doctor
from voxis.install_info import CHECKOUT, INSTALLED, PINNED, checkout_warning, install_info


class _FakeDistribution:
    def __init__(self, direct_url: dict[str, Any] | None) -> None:
        self._direct_url = direct_url

    def read_text(self, name: str) -> str | None:
        assert name == "direct_url.json"
        return None if self._direct_url is None else json.dumps(self._direct_url)


@pytest.fixture(autouse=True)
def _fresh_cache() -> Iterator[None]:
    install_info.cache_clear()
    yield
    install_info.cache_clear()


def _install(monkeypatch: MonkeyPatch, direct_url: dict[str, Any] | None) -> None:
    monkeypatch.setattr(info_module.importlib.metadata, "distribution", lambda name: _FakeDistribution(direct_url))


def test_release_install_reports_its_pinned_commit_without_a_warning(monkeypatch: MonkeyPatch) -> None:
    sha = "9a9e56593d18d88758a23b08ef4aa21df15f7e20"
    _install(monkeypatch, {"url": "file:///Users/me/voxis", "vcs_info": {"vcs": "git", "commit_id": sha}})

    info = install_info()

    assert (info.kind, info.source, info.commit) == (PINNED, "/Users/me/voxis", sha)
    assert info.describe() == "installed from commit 9a9e565 of /Users/me/voxis"
    assert checkout_warning(info) is None


def test_editable_checkout_reports_path_commit_and_dirty_state(monkeypatch: MonkeyPatch) -> None:
    _install(monkeypatch, {"url": "file:///Users/me/dev%20voxis", "dir_info": {"editable": True}})
    monkeypatch.setattr(info_module, "_git_state", lambda path: ("abcdef1234567", True))

    info = install_info()

    assert (info.kind, info.source) == (CHECKOUT, "/Users/me/dev voxis")
    assert info.describe() == "development checkout /Users/me/dev voxis at commit abcdef1 with uncommitted changes"
    warning = checkout_warning(info)
    assert warning is not None and "not the installed `voxis` command" in warning


def test_plain_directory_install_and_missing_metadata_are_not_checkouts(monkeypatch: MonkeyPatch) -> None:
    _install(monkeypatch, {"url": "file:///Users/me/voxis", "dir_info": {}})
    assert install_info().kind == INSTALLED
    install_info.cache_clear()
    _install(monkeypatch, None)
    assert install_info().describe() == "installed (source unknown)"


def test_cli_warns_on_stderr_only_for_a_checkout(monkeypatch: MonkeyPatch, capfd: pytest.CaptureFixture[str]) -> None:
    _install(monkeypatch, {"url": "file:///Users/me/voxis", "dir_info": {"editable": True}})
    monkeypatch.setattr(info_module, "_git_state", lambda path: ("abcdef1234567", False))
    main(["doctor"])
    captured = capfd.readouterr()
    assert "voxis: note: running the development checkout /Users/me/voxis at commit abcdef1" in captured.err
    report = io.StringIO()
    run_doctor(stream=report)
    assert "[info] voxis: development checkout /Users/me/voxis at commit abcdef1" in report.getvalue()

    install_info.cache_clear()
    _install(monkeypatch, {"url": "file:///Users/me/voxis", "vcs_info": {"vcs": "git", "commit_id": "1" * 40}})
    main(["doctor"])
    captured = capfd.readouterr()
    assert "voxis: note:" not in captured.err
    report = io.StringIO()
    run_doctor(stream=report)
    assert "[info] voxis: installed from commit 1111111 of /Users/me/voxis" in report.getvalue()


class _RawDistribution:
    def __init__(self, raw: str) -> None:
        self._raw = raw

    def read_text(self, name: str) -> str:
        return self._raw


@pytest.mark.parametrize(
    "raw", ["{not json", "[1, 2]", '"text"', '{"url": "file:///x", "vcs_info": "bad", "dir_info": 3}']
)
def test_malformed_direct_url_never_stops_a_command(
    monkeypatch: MonkeyPatch, capsys: pytest.CaptureFixture[str], raw: str
) -> None:
    monkeypatch.setattr(info_module.importlib.metadata, "distribution", lambda name: _RawDistribution(raw))
    assert install_info().kind == INSTALLED
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert "voxis" in capsys.readouterr().out


def test_git_state_outside_a_repo_is_unknown(tmp_path: Any) -> None:
    assert info_module._git_state(str(tmp_path)) == (None, None)
