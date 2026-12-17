from __future__ import annotations

import logging
from pathlib import Path
from tkinter import filedialog

import ttkbootstrap as ttk

import gui.events.event_types as events
from gui.events.event_channel import EventChannel
from gui.model.layout import Panel
from gui.model.model import AppModel
from gui.protocols.controller import BaseController
from gui.services.recording.game_sample_recorder import GameSampleRecorder
from gui.view.app_view import AppView


class RecordingController(BaseController):
    """Own recording controls and coordinate immediate game sample persistence."""

    def __init__(self, view: AppView, model: AppModel, event_channel: EventChannel):
        super().__init__(view, model, event_channel)
        self.recorder = GameSampleRecorder()
        self._menu: ttk.Menu | None = None
        self._status_index: int | None = None
        self._start_index: int | None = None
        self._stop_index: int | None = None
        self._status = ""
        self._result_poll_id: str | None = None

    def bind_menu(self, menu: ttk.Menu) -> None:
        self._menu = menu
        menu.add_command(label="Recording: Off")
        self._status_index = menu.index("end")
        menu.add_separator()
        menu.add_command(label="Choose Recording Directory…", command=self._choose_directory)
        menu.add_command(label="Start Recording", command=self.start_recording)
        self._start_index = menu.index("end")
        menu.add_command(label="Stop Recording", command=self.stop_recording)
        self._stop_index = menu.index("end")
        self._update_menu()

    def bind_components(self) -> None:
        self._view.game_view.recording_controls.set_callback(self.toggle_recording)
        self._event_channel.subscribe(events.RecordingStateChanged, self._on_state_changed)
        self.on_panel_rebound(Panel.CONTROL, self._restore_control_panel)

    def start(self) -> None:
        self._event_channel.subscribe(events.FrameCapturedEvent, self._on_frame)
        self._event_channel.subscribe(events.GameStarted, self._on_game_started)
        self._event_channel.subscribe(events.ThrowRecorded, self._on_throw_recorded)
        self._event_channel.subscribe(events.ThrowEdited, self._on_throw_edited)
        self._event_channel.subscribe(events.ThrowRemoved, self._on_throw_removed)
        self._event_channel.subscribe(events.GameEnded, self._on_game_ended)
        self._publish_state()
        self._result_poll_id = self._view.after(100, self._poll_write_results)

    def _restore_control_panel(self) -> None:
        controls = self._view.game_view.recording_controls
        controls.set_callback(self.toggle_recording)
        controls.set_state(
            self._model.recording_session.recording_enabled,
            self._model.recording_session.recording_directory,
            self._status,
        )

    def toggle_recording(self) -> None:
        if self._model.recording_session.recording_enabled:
            self.stop_recording()
        elif self._model.recording_session.recording_directory is None:
            self._choose_directory()
        else:
            self.start_recording()

    def _choose_directory(self) -> None:
        directory = filedialog.askdirectory(title="Select recording directory", parent=self._view)
        if directory:
            self._set_directory(Path(directory))

    def _set_directory(self, directory: Path) -> None:
        session = self._model.recording_session
        session.stop()
        self.recorder.clear_frame()
        session.select_directory(directory)
        self._start_active_recording()
        self._status = "Recording started"
        self._publish_state()

    def start_recording(self) -> None:
        session = self._model.recording_session
        if session.recording_directory is None:
            self._choose_directory()
            return
        if not session.start():
            return
        self._start_active_recording()
        self._status = "Recording started"
        self._publish_state()

    def stop_recording(self) -> None:
        session = self._model.recording_session
        if not session.recording_enabled:
            return
        session.stop()
        self.recorder.clear_frame()
        self._status = "Recording stopped; selected directory retained"
        self._publish_state()

    def _start_active_recording(self) -> None:
        game = self._model.game_session.game
        directory = self._model.recording_session.recording_directory
        if game is not None and directory is not None:
            self.recorder.start_recording(game, self._model.players, directory)

    def _on_frame(self, event: events.FrameCapturedEvent) -> None:
        if self._model.recording_session.recording_enabled:
            self.recorder.cache_frame(event.frame)

    def _on_game_started(self, _: events.GameStarted) -> None:
        self.recorder.clear_frame()
        session = self._model.recording_session
        directory = session.recording_directory if session.recording_enabled else None
        game = self._model.game_session.game
        if game is not None:
            self.recorder.start_game(game, self._model.players, directory)

    def _on_throw_recorded(self, event: events.ThrowRecorded) -> None:
        if not self._model.recording_session.recording_enabled:
            return
        status = self.recorder.record_throw(event)
        if status:
            logging.warning(status)
            self._status = status
        else:
            self._status = f"Saving round {event.result.round}, throw {event.result.throw}"
        self._publish_state()

    def _poll_write_results(self) -> None:
        self._result_poll_id = None
        for round_number, throw_number, error in self.recorder.poll_results():
            if error:
                self._status = error
                logging.error(error)
            else:
                self._status = f"Saved round {round_number}, throw {throw_number}"
            self._publish_state()
        self._result_poll_id = self._view.after(100, self._poll_write_results)

    def close(self) -> None:
        if self._result_poll_id is not None:
            self._view.after_cancel(self._result_poll_id)
            self._result_poll_id = None
        self.recorder.close()

    def _on_throw_edited(self, event: events.ThrowEdited) -> None:
        self.recorder.edit_throw(event)

    def _on_throw_removed(self, event: events.ThrowRemoved) -> None:
        self.recorder.remove_throw(event)

    def _on_game_ended(self, _: events.GameEnded) -> None:
        game = self._model.game_session.game
        if game is not None:
            self.recorder.finish_game(game.winner)

    def _on_state_changed(self, event: events.RecordingStateChanged) -> None:
        self._view.game_view.recording_controls.set_state(
            event.enabled, event.directory, event.status
        )

    def _publish_state(self) -> None:
        session = self._model.recording_session
        self._update_menu()
        self._event_channel.emit(
            events.RecordingStateChanged(
                enabled=session.recording_enabled,
                directory=session.recording_directory,
                status=self._status,
            )
        )

    def _update_menu(self) -> None:
        if self._menu is None or self._status_index is None:
            return
        session = self._model.recording_session
        label = (
            f"Recording: {session.recording_directory}"
            if session.recording_enabled
            else f"Recording off · {session.recording_directory or 'no directory selected'}"
        )
        self._menu.entryconfigure(self._status_index, label=label)
        if self._start_index is not None:
            self._menu.entryconfigure(
                self._start_index,
                state="disabled" if session.recording_enabled else "normal",
            )
        if self._stop_index is not None:
            self._menu.entryconfigure(
                self._stop_index,
                state="normal" if session.recording_enabled else "disabled",
            )
