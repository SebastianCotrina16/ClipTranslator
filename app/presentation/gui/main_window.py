from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QModelIndex, QStandardPaths, Qt, QTimer, QUrl
from PySide6.QtGui import QCloseEvent, QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemDelegate,
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from app.application.pipeline import Pipeline
from app.application.updates import Release
from app.application.whats_new import unseen_notes
from app.bootstrap import SharedModels, work_dir_for
from app.config.corrections import CorrectionStore
from app.config.session import SavedClip, Session, SessionStore
from app.config.store import SettingsStore, data_dir
from app.domain.corrections import learn
from app.domain.languages import ENGLISH_NAMES, TARGET_LANGUAGES
from app.domain.models import Cue
from app.domain.subtitles import format_for_screen
from app.infrastructure.diagnostics import create_report, report_name
from app.infrastructure.ffmpeg import has_video
from app.infrastructure.github_releases import installed_version
from app.infrastructure.llm.ollama import OLLAMA_DOWNLOAD_URL, stop_launched_servers
from app.infrastructure.self_update import can_update_itself, launch_installer
from app.presentation.gui.background import BackgroundRunner
from app.presentation.gui.clip_queue import ClipList, ClipStatus
from app.presentation.gui.corrections_dialog import CorrectionsDialog
from app.presentation.gui.cue_table import Column, CueTableModel
from app.presentation.gui.edit_commands import CueState
from app.presentation.gui.icons import app_icon, logo_pixmap
from app.presentation.gui.job import (
    ExportAllVideosJob,
    ExportVideoJob,
    JobRequest,
    OllamaUpdateJob,
    PrepareJob,
    RetranslateJob,
    SubtitleJob,
    UpdateCheckJob,
    UpdateDownloadJob,
    VideoOptions,
)
from app.presentation.gui.notifications import DoneNotifier
from app.presentation.gui.player import SubtitledPlayer
from app.presentation.gui.report_dialog import ReportDialog
from app.presentation.gui.setup_dialog import SetupDialog
from app.presentation.gui.texts import MEDIA_FILTER, language_name, stage_label
from app.presentation.gui.versions_dialog import VersionsDialog
from app.presentation.gui.video_style_dialog import VideoStyleDialog
from app.presentation.gui.whats_new_dialog import WhatsNewDialog, bundled_notes
from app.presentation.gui.widgets import NoticeBox, UpdateBanner, card, icon_button, section_label

WINDOW_SIZE = (1400, 900)
SIDEBAR_WIDTH = 370
PROGRESS_STEPS = 1000
DEFAULT_SHIFT_SECONDS = 0.25
JOB_DONE_SIGNALS = ("succeeded", "failed", "cancelled", "model_unavailable")
INSTALLER_HANDOFF_MS = 800
WHATS_NEW_DELAY_MS = 600


def show_in_folder(path: Path) -> None:
    if sys.platform == "win32":
        subprocess.Popen(f'explorer /select,"{path}"')
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))


def restored_status(value: str) -> ClipStatus:
    try:
        status = ClipStatus(value)
    except ValueError:
        return ClipStatus.PENDING
    return ClipStatus.PENDING if status is ClipStatus.PROCESSING else status


class MainWindow(QMainWindow):
    def __init__(
        self,
        store: SettingsStore | None = None,
        log_file: Path | None = None,
        session_store: SessionStore | None = None,
        corrections: CorrectionStore | None = None,
    ) -> None:
        super().__init__()
        self._store = store or SettingsStore()
        self._session_store = session_store or SessionStore()
        self._corrections = corrections or CorrectionStore()
        self._first_run = not self._store.path.exists()
        self._settings = self._store.load()
        self._log_file = log_file
        self._media: Path | None = None
        self._pipeline: Pipeline | None = None
        self._files: list[Path] = []
        self._queue_active = False
        self._shared: SharedModels | None = None
        self._queue_total = 0
        self._export_total = 0
        self._release: Release | None = None
        self._updating = False
        self._runner = BackgroundRunner(self)
        self._update_runner = BackgroundRunner(self)
        self._notifier = DoneNotifier(self)
        self._model = CueTableModel()
        self._player = SubtitledPlayer()
        self._banner = UpdateBanner()
        self._clips = ClipList()
        self._add_files_button = icon_button("Add files", "plus")
        self._add_folder_button = icon_button("Add folder", "folder")
        self._process_all_button = icon_button("Process all", "queue")
        self._export_all_button = icon_button("Export all videos", "video")
        self._settings_button = icon_button("Settings", "settings", "ghost")
        self._report_button = icon_button("Report a problem", "report", "ghost")
        self._source = QComboBox()
        self._target = QComboBox()
        self._transcribe_only = QCheckBox("Only transcribe, don't translate")
        self._context = QLineEdit()
        self._names = QLineEdit()
        self._fixes_button = icon_button("Remembered fixes", "check", "ghost")
        self._version = QLabel(f"Version {installed_version()}")
        self._whats_new_button = QPushButton("What's new")
        self._start_button = icon_button("Generate subtitles", "sparkles", "primary")
        self._cancel_button = icon_button("Cancel", "stop", "danger")
        self._progress = QProgressBar()
        self._stage = QLabel("Add a video to start.")
        self._percent = QLabel("")
        self._notices = NoticeBox()
        self._table = QTableView()
        self._summary = QLabel("Subtitles will appear here.")
        self._show_original = QCheckBox("Original on video")
        self._undo_button = icon_button("", "undo")
        self._redo_button = icon_button("", "redo")
        self._shift = QDoubleSpinBox()
        self._earlier_button = icon_button("Earlier", "earlier")
        self._later_button = icon_button("Later", "later")
        self._retranslate_button = icon_button("Retranslate", "refresh")
        self._versions_button = icon_button("Versions", "queue")
        self._revert_button = icon_button("Revert", "undo")
        self._folder_button = icon_button("", "folder")
        self._export_video_button = icon_button("Export video", "video")
        self._export_button = icon_button("Export subtitles", "download", "primary")
        self._build()
        self._restore_session()

    def add_media(self, paths: list[Path]) -> None:
        added = self._clips.add(paths)
        if added and not self._runner.busy and not self._queue_active:
            self.open_media(added[0])
        self._update_buttons()

    def open_media(self, media: Path) -> None:
        if not media.is_file() or self._runner.busy:
            return
        self._clips.add([media])
        self._clips.select(media.resolve())
        self._media = media.resolve()
        self._pipeline = None
        self._files = []
        self._model.set_cues([])
        self._player.set_cues([])
        self._player.load(self._media)
        self._notices.clear()
        self._set_progress(0.0, "Ready to generate subtitles.")
        self._summary.setText("Subtitles will appear here.")
        self._update_buttons()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._model.undo_stack.blockSignals(True)
        job = self._runner.job
        if isinstance(job, SubtitleJob):
            job.cancel()
        stop_launched_servers()
        super().closeEvent(event)

    def _build(self) -> None:
        self.setWindowTitle(f"ClipTranslator {installed_version()}")
        self.setWindowIcon(app_icon())
        self.resize(*WINDOW_SIZE)
        self._configure_widgets()
        self._connect_signals()
        root = QWidget()
        root.setObjectName("root")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(24, 20, 24, 10)
        layout.setSpacing(16)
        layout.addLayout(self._header())
        layout.addWidget(self._banner)
        body = QHBoxLayout()
        body.setSpacing(20)
        body.addWidget(self._sidebar())
        body.addWidget(self._workspace(), stretch=1)
        layout.addLayout(body, stretch=1)
        footer = QHBoxLayout()
        footer.addStretch(1)
        footer.addWidget(self._version)
        footer.addWidget(self._whats_new_button)
        layout.addLayout(footer)
        self.setCentralWidget(root)
        self._update_buttons()
        if self._first_run:
            QTimer.singleShot(0, self._open_settings)
            return
        QTimer.singleShot(WHATS_NEW_DELAY_MS, self._show_unseen_notes)
        if self._settings.check_for_updates:
            QTimer.singleShot(1500, self._check_for_updates)

    def _configure_widgets(self) -> None:
        self._fill_languages()
        self._context.setPlaceholderText("Optional: what happens in the clip")
        self._names.setText(self._settings.transcription.names)
        self._names.setPlaceholderText("Kiki, Régis… (Gevo is built in)")
        self._names.setToolTip(
            "Names that are always spelled exactly like this, separated by commas."
        )
        self._progress.setRange(0, PROGRESS_STEPS)
        self._progress.setTextVisible(False)
        self._percent.setObjectName("percent")
        self._stage.setObjectName("muted")
        self._version.setObjectName("muted")
        self._version.setToolTip("The ClipTranslator version installed on this computer.")
        self._whats_new_button.setObjectName("link")
        self._whats_new_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._whats_new_button.setToolTip("See what changed in each version")
        self._stage.setWordWrap(True)
        self._summary.setObjectName("muted")
        self._cancel_button.hide()
        self._shift.setRange(0.01, 30.0)
        self._shift.setSingleStep(0.05)
        self._shift.setDecimals(2)
        self._shift.setSuffix(" s")
        self._shift.setValue(DEFAULT_SHIFT_SECONDS)
        self._shift.setFixedWidth(96)
        tips = {
            self._transcribe_only: (
                "Much faster: writes what is said in the language of the clip and skips the "
                "AI review and the translation. You can type your own translation next to "
                "each line, or select a line and click Translate line."
            ),
            self._undo_button: "Undo (Ctrl+Z)",
            self._redo_button: "Redo (Ctrl+Y)",
            self._shift: "How far to move the subtitles",
            self._earlier_button: "Show the selected lines earlier (Alt+Left)",
            self._later_button: "Show the selected lines later (Alt+Right)",
            self._retranslate_button: "Translate the selected line again",
            self._versions_button: "See what each model heard on this line and pick one",
            self._revert_button: "Go back to the subtitles as they were generated",
            self._folder_button: "Open the output folder",
            self._export_video_button: "Create a copy of the video with the subtitles burned in",
            self._add_files_button: "Add one or more videos",
            self._add_folder_button: "Add every video in a folder",
            self._process_all_button: "Generate and export subtitles for every pending clip",
            self._export_all_button: (
                "Create the videos of every processed clip at once, with the same style"
            ),
            self._fixes_button: (
                "Words and phrases you fixed in your subtitles. They are fixed the same "
                "way in your next clips."
            ),
        }
        for widget, tip in tips.items():
            widget.setToolTip(tip)
        self._table.setModel(self._model)
        self._table.setAlternatingRowColors(True)
        self._table.setShowGrid(False)
        self._table.setWordWrap(True)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._table.verticalHeader().setVisible(False)
        header = self._table.horizontalHeader()
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for column in (Column.NUMBER, Column.START, Column.END, Column.FLAGS):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        for column in (Column.ORIGINAL, Column.TRANSLATION):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)

    def _header(self) -> QHBoxLayout:
        logo = QLabel()
        logo.setPixmap(logo_pixmap(44))
        title = QLabel("ClipTranslator")
        title.setObjectName("title")
        subtitle = QLabel("Detect, transcribe and translate the speech in any clip")
        subtitle.setObjectName("subtitle")
        titles = QVBoxLayout()
        titles.setSpacing(0)
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header = QHBoxLayout()
        header.setSpacing(14)
        header.addWidget(logo)
        header.addLayout(titles)
        header.addStretch(1)
        header.addWidget(self._report_button)
        header.addWidget(self._settings_button)
        return header

    def _sidebar(self) -> QWidget:
        clip_buttons = QHBoxLayout()
        clip_buttons.addWidget(self._add_files_button)
        clip_buttons.addWidget(self._add_folder_button)
        options = QFormLayout()
        options.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        options.setVerticalSpacing(10)
        options.addRow("From", self._source)
        options.addRow("To", self._target)
        options.addRow("", self._transcribe_only)
        options.addRow("Context", self._context)
        options.addRow("Names", self._names)
        options.addRow("", self._fixes_button)
        buttons = QHBoxLayout()
        buttons.addWidget(self._start_button, stretch=1)
        buttons.addWidget(self._cancel_button, stretch=1)
        progress_row = QHBoxLayout()
        progress_row.addWidget(self._progress, stretch=1)
        progress_row.addWidget(self._percent)
        sidebar = QWidget()
        sidebar.setObjectName("transparent")
        sidebar.setFixedWidth(SIDEBAR_WIDTH)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        layout.addWidget(
            card(
                section_label("Clips"),
                clip_buttons,
                self._clips,
                self._process_all_button,
                self._export_all_button,
            ),
            stretch=1,
        )
        layout.addWidget(card(section_label("Languages"), options))
        layout.addWidget(card(buttons, progress_row, self._stage, spacing=10))
        layout.addWidget(self._notices)
        return sidebar

    def _workspace(self) -> QWidget:
        title_row = QHBoxLayout()
        title_row.addWidget(section_label("Subtitles"))
        title_row.addSpacing(8)
        title_row.addWidget(self._summary, stretch=1)
        title_row.addWidget(self._show_original)
        tools = QHBoxLayout()
        tools.setSpacing(8)
        for widget in (
            self._undo_button,
            self._redo_button,
            self._shift,
            self._earlier_button,
            self._later_button,
            self._retranslate_button,
            self._versions_button,
            self._revert_button,
        ):
            tools.addWidget(widget)
        tools.addStretch(1)
        for widget in (self._folder_button, self._export_video_button, self._export_button):
            tools.addWidget(widget)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setHandleWidth(16)
        splitter.addWidget(card(self._player))
        splitter.addWidget(card(title_row, tools, self._table))
        splitter.setSizes([440, 420])
        splitter.setChildrenCollapsible(False)
        return splitter

    def _fill_languages(self) -> None:
        self._source.addItem("Detect automatically", "")
        for code in sorted(ENGLISH_NAMES, key=language_name):
            self._source.addItem(language_name(code), code)
        self._fill_targets()

    def _fill_targets(self) -> None:
        self._target.clear()
        for code in TARGET_LANGUAGES:
            self._target.addItem(language_name(code), code)
        current = self._settings.translation.target_language
        if self._target.findData(current) < 0:
            self._target.addItem(language_name(current), current)
        self._target.setCurrentIndex(self._target.findData(current))
        self._transcribe_only.setChecked(self._settings.translation.transcribe_only)

    def _connect_signals(self) -> None:
        self._clips.paths_dropped.connect(self.add_media)
        self._clips.clip_activated.connect(self._on_clip_activated)
        self._add_files_button.clicked.connect(self._choose_files)
        self._add_folder_button.clicked.connect(self._choose_folder)
        self._process_all_button.clicked.connect(self._process_all)
        self._export_all_button.clicked.connect(self._export_all_videos)
        self._settings_button.clicked.connect(self._open_settings)
        self._report_button.clicked.connect(self._report_problem)
        self._whats_new_button.clicked.connect(self._show_all_notes)
        self._start_button.clicked.connect(self._start)
        self._transcribe_only.toggled.connect(lambda *_: self._update_buttons())
        self._cancel_button.clicked.connect(self._cancel)
        self._export_button.clicked.connect(self._export)
        self._export_video_button.clicked.connect(self._export_video)
        self._folder_button.clicked.connect(self._open_folder)
        self._retranslate_button.clicked.connect(self._retranslate_selected)
        self._versions_button.clicked.connect(self._choose_version)
        self._revert_button.clicked.connect(self._revert_edits)
        self._undo_button.clicked.connect(self._model.undo_stack.undo)
        self._redo_button.clicked.connect(self._model.undo_stack.redo)
        self._earlier_button.clicked.connect(lambda: self._shift_selected(-1))
        self._later_button.clicked.connect(lambda: self._shift_selected(1))
        self._show_original.toggled.connect(self._player.show_original)
        self._table.clicked.connect(self._seek_to_row)
        self._model.edited.connect(self._on_cues_edited)
        self._model.edit_rejected.connect(self._stage.setText)
        self._model.text_corrected.connect(self._remember_fix)
        self._fixes_button.clicked.connect(self._open_fixes)
        self._model.undo_stack.cleanChanged.connect(lambda *_: self._update_buttons())
        self._model.undo_stack.indexChanged.connect(lambda *_: self._update_buttons())
        self._table.selectionModel().selectionChanged.connect(lambda *_: self._update_buttons())
        self._runner.finished.connect(self._on_job_finished)
        self._banner.download_requested.connect(lambda url: QDesktopServices.openUrl(QUrl(url)))
        self._banner.update_requested.connect(self._install_update)
        self._banner.ollama_update_requested.connect(self._update_ollama)
        shortcuts = {
            QKeySequence.StandardKey.Undo: self._model.undo_stack.undo,
            QKeySequence.StandardKey.Redo: self._model.undo_stack.redo,
            QKeySequence("Alt+Left"): lambda: self._shift_selected(-1),
            QKeySequence("Alt+Right"): lambda: self._shift_selected(1),
        }
        for sequence, action in shortcuts.items():
            QShortcut(QKeySequence(sequence), self, activated=action)

    def _choose_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add videos", "", MEDIA_FILTER)
        if paths:
            self.add_media([Path(path) for path in paths])

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Add every video in a folder")
        if folder:
            before = len(self._clips.paths())
            self.add_media([Path(folder)])
            if len(self._clips.paths()) == before:
                self._stage.setText("No new videos were found in that folder.")

    def _on_clip_activated(self, path: Path) -> None:
        if self._runner.busy or path == self._media:
            return
        self.open_media(path)
        if self._clips.status(path) in (ClipStatus.READY, ClipStatus.EXPORTED):
            self._start()

    def _remember_choices(self) -> None:
        self._settings.translation.target_language = self._target.currentData()
        self._settings.translation.transcribe_only = self._transcribe_only.isChecked()
        self._settings.transcription.names = self._names.text().strip()
        self._store.save(self._settings)

    def _request_for(self, media: Path) -> JobRequest:
        return JobRequest(
            media=media,
            source_language=self._source.currentData() or None,
            clip_context=self._context.text().strip(),
        )

    def _start(self) -> None:
        if self._media is None or self._runner.busy or self._updating:
            return
        self._remember_choices()
        request = self._request_for(self._media)
        job = SubtitleJob(request, self._settings, self._shared if self._queue_active else None)
        job.progressed.connect(self._on_progress)
        job.busy_gpu.connect(
            lambda percent: self._notices.add(
                f"The GPU is at {percent}% because of another program (a game?). "
                "Everything will be slower."
            )
        )
        job.language_detected.connect(
            lambda code, probability: self._notices.add(
                f"Detected language: {language_name(code)} ({probability:.0%})"
            )
        )
        job.succeeded.connect(self._on_success)
        job.cancelled.connect(self._on_cancelled)
        job.failed.connect(self._on_failure)
        job.model_unavailable.connect(self._on_model_unavailable)
        self._clips.set_status(self._media, ClipStatus.PROCESSING)
        self._set_progress(0.0, self._with_queue_prefix("Starting…"))
        self._runner.start(job, JOB_DONE_SIGNALS)
        self._update_buttons()

    def _process_all(self) -> None:
        if self._updating:
            return
        if self._runner.busy or not self._clips.with_status(ClipStatus.PENDING):
            self._stage.setText("There are no pending clips.")
            return
        self._queue_active = True
        pending = self._clips.with_status(ClipStatus.PENDING)
        self._queue_total = len(pending)
        self._remember_choices()
        self._shared = SharedModels(self._settings)
        job = PrepareJob(
            [self._request_for(path) for path in pending], self._settings, self._shared
        )
        job.progressed.connect(
            lambda overall, stage: self._set_progress(
                overall, f"Transcribing all clips first · {stage_label(stage)}…"
            )
        )
        job.clip_started.connect(lambda path: self._clips.set_status(path, ClipStatus.PROCESSING))
        job.clip_prepared.connect(lambda path: self._clips.set_status(path, ClipStatus.PENDING))
        job.clip_failed.connect(self._on_prepare_failed)
        job.cancelled.connect(lambda: self._set_progress(0.0, "Cancelled."))
        self._set_progress(0.0, "Transcribing all clips first…")
        self._runner.start(job, ("succeeded", "cancelled"))
        self._update_buttons()

    def _on_prepare_failed(self, path: Path, message: str) -> None:
        self._clips.set_status(path, ClipStatus.FAILED)
        self._notices.add(f"{path.name}: {message}")

    def _start_next_in_queue(self) -> None:
        pending = self._clips.with_status(ClipStatus.PENDING)
        if not self._queue_active or not pending:
            self._finish_queue()
            return
        self.open_media(pending[0])
        self._start()

    def _finish_queue(self) -> None:
        if not self._queue_active:
            return
        self._queue_active = False
        self._release_shared()
        exported = len(self._clips.with_status(ClipStatus.EXPORTED))
        failed = len(self._clips.with_status(ClipStatus.FAILED))
        self._set_progress(1.0, f"Queue finished: {exported} exported, {failed} failed.")
        self._update_buttons()
        self._notifier.notify(
            "All clips are ready", f"{exported} exported, {failed} failed. Check them and export."
        )

    def _with_queue_prefix(self, message: str) -> str:
        if not self._queue_active:
            return message
        done = self._queue_total - len(self._clips.with_status(ClipStatus.PENDING))
        return f"Clip {max(done, 1)} of {self._queue_total} · {message}"

    def _release_shared(self) -> None:
        if self._shared is not None:
            self._shared.release()
            self._shared = None

    def _cancel(self) -> None:
        job = self._runner.job
        if isinstance(job, SubtitleJob | PrepareJob | ExportAllVideosJob):
            job.cancel()
            self._queue_active = False
            self._cancel_button.setEnabled(False)
            self._stage.setText("Cancelling after the current step…")

    def _on_progress(self, overall: float, stage: str, detail: str = "") -> None:
        text = f"{stage_label(stage)}… {detail}" if detail else f"{stage_label(stage)}…"
        self._set_progress(overall, self._with_queue_prefix(text))

    def _on_success(self, pipeline: Pipeline) -> None:
        self._pipeline = pipeline
        cues = pipeline.state.cues
        self._model.set_cues(cues)
        self._player.set_cues(cues)
        flagged = sum(1 for cue in cues if cue.flags)
        self._summary.setText(f"{len(cues)} lines · {flagged} to review")
        for warning in pipeline.state.warnings:
            self._notices.add(warning)
        if pipeline.state.restored_edits:
            self._notices.add("Your previous edits for this clip were restored.")
        self._table.resizeRowsToContents()
        self._clips.set_status(pipeline.state.media, ClipStatus.READY)
        if self._queue_active:
            self._export(quiet=True)
        else:
            self._set_progress(1.0, "Done. Click a line to preview it, edit it, then export.")
            self._notifier.notify("Subtitles ready", pipeline.state.media.name)

    def _on_cancelled(self) -> None:
        if self._media is not None:
            self._clips.set_status(self._media, ClipStatus.PENDING)
        self._set_progress(0.0, "Cancelled.")

    def _on_failure(self, message: str) -> None:
        if self._media is not None:
            self._clips.set_status(self._media, ClipStatus.FAILED)
        if self._queue_active and self._media is not None:
            self._notices.add(f"{self._media.name}: {message}")
            return
        self._show_error(message)

    def _on_model_unavailable(self, message: str) -> None:
        if self._media is not None:
            self._clips.set_status(self._media, ClipStatus.PENDING)
        if self._queue_active:
            self._queue_active = False
            message += (
                "\n\nThe other clips were not translated. What was already transcribed is "
                "saved: click Process all to continue."
            )
        self._show_error(message)

    def _on_job_finished(self) -> None:
        self._update_buttons()
        if self._queue_active:
            QTimer.singleShot(0, self._start_next_in_queue)
        else:
            self._release_shared()

    def _on_cues_edited(self) -> None:
        self._player.refresh_caption()
        if self._pipeline is None:
            return
        try:
            self._pipeline.save_edits()
        except OSError as error:
            self._stage.setText(f"Could not save your edits: {error}")
            return
        self._pipeline.state.restored_edits = True
        if self._clips.status(self._pipeline.state.media) is ClipStatus.EXPORTED:
            self._clips.set_status(self._pipeline.state.media, ClipStatus.READY)
        self._stage.setText("Edits saved automatically.")
        self._update_buttons()

    def _remember_fix(self, column: int, before: str, after: str) -> None:
        if self._pipeline is None:
            return
        state = self._pipeline.state
        target = self._settings.translation.target_language
        language = (state.language or "und") if column == Column.ORIGINAL else target
        correction = learn(before, after, language)
        if correction is None:
            return
        try:
            self._corrections.remember(correction)
        except OSError as error:
            self._stage.setText(f"Could not remember that fix: {error}")
            return
        self._pipeline.corrections = self._corrections.load()
        self._notices.add(
            f"Remembered: “{correction.wrong}” → “{correction.right}”. Your next clips will "
            "use it. Change this in Remembered fixes."
        )

    def _open_fixes(self) -> None:
        CorrectionsDialog(self._corrections, self).exec()
        if self._pipeline is not None:
            self._pipeline.corrections = self._corrections.load()

    def _shift_selected(self, direction: int) -> None:
        if self._pipeline is None or self._runner.busy:
            return
        rows = self._selected_rows() or list(range(self._model.rowCount()))
        self._model.shift_rows(rows, direction * self._shift.value())

    def _retranslate_selected(self) -> None:
        rows = self._selected_rows()
        if self._pipeline is None or len(rows) != 1 or self._runner.busy:
            return
        row = rows[0]
        cue = self._model.cue_at(row)
        if cue is None:
            return
        before = CueState.of(cue)
        job = RetranslateJob(self._pipeline, row, self._context.text().strip())
        job.succeeded.connect(lambda position, _text: self._on_retranslated(position, before))
        job.failed.connect(self._show_error)
        self._stage.setText(f"Retranslating line {row + 1}…")
        self._runner.start(job, ("succeeded", "failed"))
        self._update_buttons()

    def _on_retranslated(self, position: int, before: CueState) -> None:
        self._model.record_external_change(position, before, f"Retranslate line {position + 1}")
        self._model.refresh_row(position)
        self._table.resizeRowToContents(position)
        self._player.refresh_caption()
        self._stage.setText(f"Line {position + 1} retranslated.")

    def _selected_versions(self) -> Cue | None:
        rows = self._selected_rows()
        cue = self._model.cue_at(rows[0]) if len(rows) == 1 else None
        return cue if cue is not None and len(cue.versions) > 1 else None

    def _choose_version(self) -> None:
        cue = self._selected_versions()
        if cue is None or self._runner.busy:
            return
        dialog = VersionsDialog(cue, self)
        if dialog.exec():
            self._model.use_version(self._selected_rows()[0], dialog.chosen())

    def _revert_edits(self) -> None:
        if self._pipeline is None or self._runner.busy:
            return
        answer = QMessageBox.question(
            self,
            "Revert edits",
            "Discard your edits and go back to the subtitles as they were generated?",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        cues = self._pipeline.discard_edits()
        self._model.set_cues(cues)
        self._player.set_cues(cues)
        self._table.resizeRowsToContents()
        self._stage.setText("Edits discarded.")
        self._update_buttons()

    def _export(self, quiet: bool = False) -> None:
        if self._pipeline is None:
            return
        try:
            self._files = self._pipeline.export(extras=False)
        except OSError as error:
            if quiet:
                self._notices.add(f"{self._pipeline.state.media.name}: {error}")
                self._clips.set_status(self._pipeline.state.media, ClipStatus.FAILED)
            else:
                self._show_error(str(error))
            return
        self._clips.set_status(self._pipeline.state.media, ClipStatus.EXPORTED)
        self._set_progress(1.0, f"Saved {len(self._files)} files next to the video.")
        self._update_buttons()
        if not quiet:
            self._show_saved("Subtitles saved", self._files)

    def _ask_video_options(
        self, media: Path, seconds: float, text: str, title: str = ""
    ) -> VideoOptions | None:
        video = self._settings.video
        dialog = VideoStyleDialog(
            media,
            seconds,
            text,
            video.style(),
            self,
            video.burn_subtitles,
            video.remove_music,
            video.level_audio,
            video.leveling(),
            work_dir_for(media, self._settings) / "vocals_44k.wav",
            video.translate_prompts,
            video.prompts(),
        )
        if title:
            dialog.setWindowTitle(title)
        if not dialog.exec():
            return None
        style = dialog.style()
        video.remember(style)
        video.burn_subtitles = dialog.burn_subtitles()
        video.remove_music = dialog.remove_music()
        video.level_audio = dialog.level_audio()
        video.remember_leveling(dialog.leveling())
        video.translate_prompts = dialog.translate_prompts()
        video.prompt_style = dialog.prompt_style().value
        self._store.save(self._settings)
        return VideoOptions(
            style if video.burn_subtitles else None,
            video.remove_music,
            video.leveling() if video.level_audio else None,
            video.prompts() if video.translate_prompts else None,
        )

    def _export_video(self) -> None:
        if self._pipeline is None or self._runner.busy:
            return
        sample = self._preview_cue()
        seconds = (sample.start + sample.end) / 2 if sample else self._player.position()
        text = (
            format_for_screen(self._pipeline.shown_text(sample), self._pipeline.cue_rules)
            if sample
            else ""
        )
        options = self._ask_video_options(self._pipeline.state.media, seconds, text)
        if options is None:
            return
        job = ExportVideoJob(self._pipeline, options)
        job.progressed.connect(
            lambda fraction: self._set_progress(fraction, f"Creating the video… {fraction:.0%}")
        )
        job.succeeded.connect(self._on_video_exported)
        job.failed.connect(self._show_error)
        self._set_progress(0.0, "Creating the video…")
        self._runner.start(job, ("succeeded", "failed"))
        self._update_buttons()

    def _videos_to_export(self) -> list[Path]:
        done = self._clips.with_status(ClipStatus.READY, ClipStatus.EXPORTED)
        return [path for path in done if has_video(path)]

    def _export_all_videos(self) -> None:
        clips = self._videos_to_export()
        if not clips or self._runner.busy or self._updating:
            return
        sample = self._preview_cue() if self._pipeline is not None else None
        first = self._pipeline.state.media if sample is not None else clips[0]
        seconds = (sample.start + sample.end) / 2 if sample else 0.0
        text = (
            format_for_screen(self._pipeline.shown_text(sample), self._pipeline.cue_rules)
            if sample is not None and self._pipeline is not None
            else ""
        )
        options = self._ask_video_options(first, seconds, text, f"Export {len(clips)} videos")
        if options is None:
            return
        self._remember_choices()
        self._shared = SharedModels(self._settings)
        self._export_total = len(clips)
        job = ExportAllVideosJob(
            [self._request_for(path) for path in clips], self._settings, options, self._shared
        )
        job.progressed.connect(lambda overall, message: self._set_progress(overall, f"{message}…"))
        job.clip_exported.connect(
            lambda path, _output: self._clips.set_status(path, ClipStatus.EXPORTED)
        )
        job.clip_failed.connect(self._on_prepare_failed)
        job.succeeded.connect(self._on_all_videos_exported)
        job.cancelled.connect(lambda: self._set_progress(0.0, "Cancelled."))
        self._set_progress(0.0, f"Creating {len(clips)} videos…")
        self._runner.start(job, ("succeeded", "cancelled"))
        self._update_buttons()

    def _on_all_videos_exported(self, outputs: list[Path]) -> None:
        self._shared = None
        failed = self._export_total - len(outputs)
        message = f"{len(outputs)} videos saved."
        if failed > 0:
            message += f" {failed} failed: see the notes on the left."
        self._set_progress(1.0, message)
        self._notifier.notify("Videos saved", message)
        if outputs:
            self._files = outputs
            self._show_saved("Videos saved", outputs)

    def _preview_cue(self) -> Cue | None:
        if self._pipeline is None:
            return None
        shown_text = self._pipeline.shown_text
        rows = self._selected_rows()
        cue = self._model.cue_at(rows[0]) if rows else None
        if cue is not None and shown_text(cue):
            return cue
        return next((cue for cue in self._pipeline.state.cues if shown_text(cue)), None)

    def _on_video_exported(self, output: Path) -> None:
        self._files = [output]
        if self._pipeline is not None:
            self._clips.set_status(self._pipeline.state.media, ClipStatus.EXPORTED)
        self._set_progress(1.0, f"Video saved: {output.name}")
        self._notifier.notify("Video saved", output.name)
        self._show_saved("Video saved", [output])

    def _show_saved(self, title: str, files: list[Path]) -> None:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(title)
        box.setText(f"{title} in:\n{files[0].parent}")
        box.setInformativeText("\n".join(path.name for path in files))
        show = box.addButton("Show in folder", QMessageBox.ButtonRole.ActionRole)
        show.clicked.connect(lambda: show_in_folder(files[0]))
        box.addButton(QMessageBox.StandardButton.Ok)
        box.exec()

    def _show_error(self, message: str) -> None:
        self._set_progress(0.0, "Something went wrong.")
        self._notifier.notify("Something went wrong", message)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle("Something went wrong")
        box.setText(message)
        if self._log_file is not None:
            log_folder = self._log_file.parent
            box.setInformativeText(f"Details were saved to:\n{self._log_file}")
            logs = box.addButton("Open log folder", QMessageBox.ButtonRole.ActionRole)
            logs.clicked.connect(
                lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(log_folder)))
            )
        box.addButton(QMessageBox.StandardButton.Ok)
        box.exec()

    def _check_for_updates(self) -> None:
        if self._update_runner.busy:
            return
        job = UpdateCheckJob(self._settings)
        job.ollama_outdated.connect(self._banner.show_ollama)
        job.found.connect(
            lambda release: self._show_update(release) if isinstance(release, Release) else None
        )
        self._update_runner.start(job, ("finished",))

    def _show_update(self, release: Release) -> None:
        self._release = release
        automatic = release.installer is not None and can_update_itself()
        self._banner.show_release(release.version, release.url, automatic)

    def _install_update(self) -> None:
        release = self._release
        if release is None or release.installer is None or self._update_runner.busy:
            return
        if not self._ready_to_update("Update now"):
            return
        answer = QMessageBox.question(
            self,
            "Update",
            "ClipTranslator will close to install the update and then reopen with your "
            "clips. Your subtitle edits are saved.\n\nUpdate now?",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        job = UpdateDownloadJob(release.installer)
        job.progressed.connect(
            lambda fraction: self._banner.show_progress(f"Downloading the update… {fraction:.0%}")
        )
        job.succeeded.connect(self._run_installer)
        job.failed.connect(self._on_update_failed)
        self._updating = True
        self._banner.show_progress("Downloading the update…")
        self._update_runner.start(job, ("succeeded", "failed"))
        self._update_buttons()

    def _ready_to_update(self, button: str) -> bool:
        if not self._is_working():
            return True
        QMessageBox.information(
            self,
            "Update",
            "ClipTranslator is still working. Wait until it finishes, "
            f"or cancel it, and then click {button}.",
        )
        return False

    def _update_ollama(self) -> None:
        if self._update_runner.busy or not self._ready_to_update("Update Ollama"):
            return
        answer = QMessageBox.question(
            self,
            "Update Ollama",
            "Ollama will close while it updates, so other programs that use it will stop "
            "working for a moment. Your models are kept.\n\nUpdate Ollama now?",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        job = OllamaUpdateJob()
        job.succeeded.connect(self._on_ollama_updated)
        job.failed.connect(self._on_ollama_update_failed)
        self._updating = True
        self._banner.show_progress(
            "Updating Ollama… This can take several minutes. You can keep editing subtitles."
        )
        self._update_runner.start(job, ("succeeded", "failed"))
        self._update_buttons()

    def _on_ollama_updated(self, version: str) -> None:
        self._updating = False
        self._banner.hide()
        self._stage.setText(f"Ollama was updated to {version}.")
        self._notifier.notify("Ollama updated", f"Ollama {version} is ready.")
        self._update_buttons()

    def _on_ollama_update_failed(self, message: str) -> None:
        self._updating = False
        self._banner.show_ollama_failure(message, OLLAMA_DOWNLOAD_URL)
        self._update_buttons()

    def _run_installer(self, installer: Path) -> None:
        if self._is_working():
            self._on_update_failed("ClipTranslator was busy, so nothing was closed.")
            return
        self._finish_editing()
        try:
            self._session_store.save(self._current_session())
            launch_installer(installer)
        except OSError as error:
            self._session_store.path.unlink(missing_ok=True)
            self._on_update_failed(str(error))
            return
        self._banner.show_progress("Installing the update. ClipTranslator will reopen in a moment.")
        QTimer.singleShot(INSTALLER_HANDOFF_MS, self.close)

    def _is_working(self) -> bool:
        return self._runner.busy or self._queue_active

    def _finish_editing(self) -> None:
        editor = QApplication.focusWidget()
        if editor is None or editor is self._table or not self._table.isAncestorOf(editor):
            return
        self._table.commitData(editor)
        self._table.closeEditor(editor, QAbstractItemDelegate.EndEditHint.NoHint)

    def _current_session(self) -> Session:
        return Session(
            clips=[
                SavedClip(str(path), (self._clips.status(path) or ClipStatus.PENDING).value)
                for path in self._clips.paths()
            ],
            current=str(self._media) if self._media else "",
            source_language=self._source.currentData() or "",
            context=self._context.text(),
        )

    def _restore_session(self) -> None:
        session = self._session_store.take()
        if session is None:
            return
        clips = [clip for clip in session.clips if Path(clip.path).is_file()]
        self._clips.add([Path(clip.path) for clip in clips])
        for clip in clips:
            self._clips.set_status(Path(clip.path), restored_status(clip.status))
        source = self._source.findData(session.source_language)
        if source >= 0:
            self._source.setCurrentIndex(source)
        self._context.setText(session.context)
        current = Path(session.current) if session.current else None
        if current is not None and current.is_file():
            self.open_media(current)
            if self._clips.status(current) in (ClipStatus.READY, ClipStatus.EXPORTED):
                QTimer.singleShot(0, self._start)
        self._stage.setText("ClipTranslator was updated. Your clips are back where you left them.")
        self._update_buttons()

    def _on_update_failed(self, message: str) -> None:
        self._updating = False
        self._banner.show_failure(message)
        self._update_buttons()

    def _open_folder(self) -> None:
        folder = self._files[0].parent if self._files else None
        if folder is None and self._media is not None:
            folder = self._media.parent
        if folder is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _report_problem(self) -> None:
        cues = self._pipeline.state.cues if self._pipeline is not None else []
        dialog = ReportDialog(bool(cues), self)
        if not dialog.exec():
            return
        desktop = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DesktopLocation)
        target = Path(desktop or Path.home()) / report_name()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            create_report(
                target,
                self._settings,
                self._log_file.parent if self._log_file is not None else None,
                self._settings.work_root(data_dir() / "work"),
                cues if dialog.include_subtitles() else None,
            )
        except OSError as error:
            self._show_error(f"The report could not be created: {error}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        self._show_saved("Report saved", [target])

    def _show_unseen_notes(self) -> None:
        current = installed_version()
        notes = unseen_notes(bundled_notes(), self._settings.last_seen_version, current)
        self._mark_notes_seen()
        if notes:
            WhatsNewDialog(notes, f"What's new in ClipTranslator {current}", self).exec()

    def _show_all_notes(self) -> None:
        WhatsNewDialog(bundled_notes(), "What's new in ClipTranslator", self).exec()

    def _mark_notes_seen(self) -> None:
        current = installed_version()
        if self._settings.last_seen_version == current or not self._store.path.exists():
            return
        self._settings.last_seen_version = current
        try:
            self._store.save(self._settings)
        except OSError as error:
            self._stage.setText(f"Could not save your settings: {error}")

    def _open_settings(self) -> None:
        if SetupDialog(self._store, self).exec():
            self._settings = self._store.load()
            self._fill_targets()
            self._mark_notes_seen()
        if self._first_run and self._settings.check_for_updates:
            self._first_run = False
            self._check_for_updates()

    def _seek_to_row(self, index: QModelIndex) -> None:
        cue = self._model.cue_at(index.row())
        if cue is not None:
            self._player.seek(cue.start)

    def _selected_rows(self) -> list[int]:
        return sorted({index.row() for index in self._table.selectionModel().selectedRows()})

    def _set_progress(self, fraction: float, message: str) -> None:
        self._progress.setValue(int(fraction * PROGRESS_STEPS))
        self._percent.setText(f"{fraction:.0%}" if fraction > 0 else "")
        self._stage.setText(message)

    def _update_buttons(self) -> None:
        running = self._runner.busy
        processing = running and isinstance(
            self._runner.job, SubtitleJob | PrepareJob | ExportAllVideosJob
        )
        has_result = self._pipeline is not None
        editable = has_result and not running
        stack = self._model.undo_stack
        self._start_button.setVisible(not processing)
        self._cancel_button.setVisible(processing)
        self._cancel_button.setEnabled(processing)
        self._start_button.setEnabled(self._media is not None and not running)
        for widget in (
            self._source,
            self._transcribe_only,
            self._context,
            self._names,
            self._settings_button,
            self._add_files_button,
            self._add_folder_button,
        ):
            widget.setEnabled(not running)
        self._target.setEnabled(not running and not self._transcribe_only.isChecked())
        self._retranslate_button.setText(
            "Translate line"
            if has_result and self._pipeline.state.transcribed_only
            else "Retranslate"
        )
        self._process_all_button.setEnabled(
            not running and bool(self._clips.with_status(ClipStatus.PENDING))
        )
        self._export_all_button.setEnabled(not running and bool(self._videos_to_export()))
        self._clips.setEnabled(not running)
        self._undo_button.setEnabled(editable and stack.canUndo())
        self._redo_button.setEnabled(editable and stack.canRedo())
        self._undo_button.setToolTip(
            f"Undo: {stack.undoText()} (Ctrl+Z)" if stack.canUndo() else "Undo (Ctrl+Z)"
        )
        self._redo_button.setToolTip(
            f"Redo: {stack.redoText()} (Ctrl+Y)" if stack.canRedo() else "Redo (Ctrl+Y)"
        )
        for widget in (self._shift, self._earlier_button, self._later_button):
            widget.setEnabled(editable)
        self._retranslate_button.setEnabled(editable and len(self._selected_rows()) == 1)
        self._versions_button.setEnabled(editable and self._selected_versions() is not None)
        self._revert_button.setEnabled(editable and self._pipeline.state.restored_edits)
        self._export_button.setEnabled(editable)
        media_has_video = self._media is not None and has_video(self._media)
        self._export_video_button.setEnabled(editable and media_has_video)
        if self._updating:
            for widget in (
                self._start_button,
                self._retranslate_button,
                self._process_all_button,
                self._export_all_button,
                self._export_video_button,
                self._settings_button,
            ):
                widget.setEnabled(False)
        self._folder_button.setEnabled(self._media is not None)
