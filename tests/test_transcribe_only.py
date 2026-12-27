from __future__ import annotations

import os
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from app.application.pipeline import Pipeline, PipelineServices, Stage
from app.config.session import SessionStore
from app.config.settings import Settings
from app.config.store import SettingsStore
from app.infrastructure.subtitle_files import SubtitleFileWriter
from app.presentation.cli import apply_overrides, build_parser
from app.presentation.gui.main_window import MainWindow
from tests.builders import make_segment


class FakeAudio:
    sample_rate = 16000

    def load_mono(self, path: Path) -> None:
        return None


class FakeTranscriber:
    description = "fake"
    cache_identity = {"model": "fake"}

    def __init__(self) -> None:
        self.tasks: list[str] = []
        self.unloaded = False

    def transcribe(self, audio, language, initial_prompt, progress, task):
        self.tasks.append(task)
        return [
            make_segment("привет как дела", 0.0, 0),
            make_segment("это лиса", 5.0, 1),
        ]

    def unload(self) -> None:
        self.unloaded = True


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def no_language_model() -> None:
    raise AssertionError("The language model must not be used")


def transcribed(tmp_path: Path, language: str = "ru") -> tuple[Pipeline, FakeTranscriber]:
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"video")
    settings = Settings()
    settings.translation.target_language = "en"
    settings.translation.transcribe_only = True
    transcriber = FakeTranscriber()
    services = PipelineServices(
        audio=FakeAudio(),
        speech_detector=None,
        subtitle_writer=SubtitleFileWriter(),
        create_transcriber=lambda: transcriber,
        create_language_model=no_language_model,
        create_separator=lambda: None,
    )
    pipeline = Pipeline(media, settings, services, tmp_path / "work")
    pipeline.state.speech_audio = media
    pipeline.state.keys[Stage.SEPARATION] = "audio"
    pipeline.set_language(language)
    pipeline.build_cues()
    return pipeline, transcriber


@pytest.mark.parametrize("language", ["ru", "hi", "en"])
def test_only_the_transcript_is_written(tmp_path: Path, language: str) -> None:
    pipeline, transcriber = transcribed(tmp_path, language)
    cues = pipeline.state.cues
    assert transcriber.tasks == ["transcribe"]
    assert transcriber.unloaded
    assert pipeline.state.language == language
    assert [cue.original for cue in cues] == ["привет как дела", "это лиса"]
    assert [cue.translation for cue in cues] == ["", ""]
    assert not any(cue.flags for cue in cues)
    files = pipeline.export(extras=False)
    assert [path.name for path in files] == [f"clip.{language}.srt"]
    assert "это лиса" in files[0].read_text(encoding="utf-8-sig")


def test_a_translation_typed_by_hand_is_exported_and_restored(tmp_path: Path) -> None:
    pipeline, _ = transcribed(tmp_path)
    pipeline.state.cues[1].translation = "it's a fox"
    pipeline.save_edits()
    again, _ = transcribed(tmp_path)
    assert again.state.restored_edits
    files = again.export(extras=False)
    text = files[0].read_text(encoding="utf-8-sig")
    assert files[0].name == "clip.en.srt"
    assert "it's a fox" in text and "привет как дела" in text
    assert again.state.cues[0].translation == ""


def test_the_option_is_remembered_and_disables_the_target(
    qt_app: QApplication, tmp_path: Path
) -> None:
    store = SettingsStore(tmp_path / "config.toml")
    store.save(store.load())
    window = MainWindow(store, session_store=SessionStore(tmp_path / "session.json"))
    assert not window._transcribe_only.isChecked()
    window._transcribe_only.setChecked(True)
    assert not window._target.isEnabled()
    window._remember_choices()
    window.close()
    assert store.load().translation.transcribe_only
    reopened = MainWindow(store, session_store=SessionStore(tmp_path / "session.json"))
    assert reopened._transcribe_only.isChecked()
    assert reopened._retranslate_button.text() == "Retranslate"
    pipeline, _ = transcribed(tmp_path)
    reopened._on_success(pipeline)
    reopened._on_job_finished()
    assert reopened._retranslate_button.text() == "Translate line"
    assert reopened._preview_cue() is pipeline.state.cues[0]
    reopened.close()


def test_command_line_can_only_transcribe() -> None:
    args = build_parser().parse_args(["clip.mp4", "--transcribe-only"])
    assert apply_overrides(Settings(), args).translation.transcribe_only
