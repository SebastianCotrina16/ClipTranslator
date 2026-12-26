from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.config.corrections import CorrectionStore
from app.config.session import SessionStore
from app.config.settings import Settings, TranslationSettings
from app.config.store import SettingsStore
from app.infrastructure import ollama_update
from app.infrastructure.ollama_update import (
    WINGET_UPGRADE,
    OllamaUpdateError,
    installed_ollama_version,
    outdated_ollama,
    update_ollama,
)
from app.presentation.gui import job as jobs
from app.presentation.gui.job import UpdateCheckJob
from app.presentation.gui.main_window import MainWindow


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        ("Warning: could not connect\nWarning: client version is 0.40.26\n", "0.40.26"),
        ("ollama version is 0.31.1\n", "0.31.1"),
        ("ollama version is 0.31.1\nWarning: client version is 0.40.7\n", "0.40.7"),
        ("something else", None),
    ],
)
def test_the_installed_version_is_read_from_ollama(
    monkeypatch: pytest.MonkeyPatch, printed: str, expected: str | None
) -> None:
    monkeypatch.setattr(ollama_update, "ollama_executable", lambda: "ollama.exe")
    answer = subprocess.CompletedProcess([], 0, printed, "")
    monkeypatch.setattr(ollama_update, "run_hidden", lambda *args, **options: answer)
    assert installed_ollama_version() == expected


@pytest.mark.parametrize(
    ("installed", "backend", "url", "expected"),
    [
        ("0.31.1", "ollama", "http://127.0.0.1:11434", "0.31.1"),
        ("0.40.26", "ollama", "http://127.0.0.1:11434", None),
        ("0.41.0", "ollama", "http://127.0.0.1:11434", None),
        (None, "ollama", "http://127.0.0.1:11434", None),
        ("0.31.1", "openai", "http://127.0.0.1:11434", None),
        ("0.31.1", "ollama", "http://192.168.1.5:11434", None),
    ],
)
def test_only_an_old_local_ollama_is_offered_an_update(
    monkeypatch: pytest.MonkeyPatch,
    installed: str | None,
    backend: str,
    url: str,
    expected: str | None,
) -> None:
    monkeypatch.setattr(ollama_update, "installed_ollama_version", lambda: installed)
    settings = TranslationSettings(backend=backend, ollama_url=url)
    assert outdated_ollama(settings) == expected


def scripted_update(
    monkeypatch: pytest.MonkeyPatch, versions: list[str | None], code: int
) -> list[list[str]]:
    commands: list[list[str]] = []
    answers = iter(versions)

    def run(command: list[str], **options: object) -> subprocess.CompletedProcess:
        commands.append(command)
        return subprocess.CompletedProcess(command, code, "", "")

    monkeypatch.setattr(ollama_update, "installed_ollama_version", lambda: next(answers))
    monkeypatch.setattr(ollama_update, "stop_launched_servers", lambda: 0)
    monkeypatch.setattr(ollama_update, "run_hidden", run)
    return commands


def test_an_update_is_confirmed_by_the_new_version(monkeypatch: pytest.MonkeyPatch) -> None:
    commands = scripted_update(monkeypatch, ["0.31.1", "0.40.26"], 0)
    assert update_ollama() == "0.40.26"
    assert commands == [WINGET_UPGRADE]


@pytest.mark.parametrize("after", ["0.31.1", None])
def test_an_update_that_changed_nothing_is_a_failure(
    monkeypatch: pytest.MonkeyPatch, after: str | None
) -> None:
    scripted_update(monkeypatch, ["0.31.1", after], 0)
    with pytest.raises(OllamaUpdateError):
        update_ollama()


@pytest.mark.parametrize(("release", "offered"), [(None, ["0.31.1"]), (object(), [])])
def test_an_app_update_goes_before_the_ollama_one(
    monkeypatch: pytest.MonkeyPatch, qt_app: QApplication, release: object, offered: list[str]
) -> None:
    monkeypatch.setattr(jobs, "newer_release", lambda version, source: release)
    monkeypatch.setattr(jobs, "outdated_ollama", lambda settings: "0.31.1")
    job = UpdateCheckJob(Settings())
    seen: list[str] = []
    job.ollama_outdated.connect(seen.append)
    job.run()
    assert seen == offered


def test_the_banner_updates_ollama_and_offers_the_download_if_it_fails(
    monkeypatch: pytest.MonkeyPatch, qt_app: QApplication, tmp_path: Path
) -> None:
    store = SettingsStore(tmp_path / "config.toml")
    settings = Settings()
    settings.check_for_updates = False
    store.save(settings)
    window = MainWindow(
        store,
        session_store=SessionStore(tmp_path / "session.json"),
        corrections=CorrectionStore(tmp_path / "fixes.json"),
    )
    started: list[object] = []
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(window._update_runner, "start", lambda job, done: started.append(job))
    window._banner.show_ollama("0.31.1")
    assert window._banner._action.text() == "Update Ollama"
    window._banner._action.click()
    assert len(started) == 1 and window._updating
    assert not window._banner._action.isEnabled()
    window._on_ollama_update_failed("Windows could not update Ollama on its own.")
    links: list[str] = []
    window._banner.download_requested.disconnect()
    window._banner.download_requested.connect(links.append)
    window._banner._action.click()
    assert links == ["https://ollama.com/download"] and not window._updating
    window._on_ollama_updated("0.40.26")
    assert window._banner.isHidden()
