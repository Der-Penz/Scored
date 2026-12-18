import logging
import threading
import time
from tkinter import filedialog

import ttkbootstrap as ttk

from gui.events.event_channel import EventChannel
from gui.events.event_types import CaptureEnded, FrameCapturedEvent
from gui.model.args import AppMode
from gui.model.model import AppModel
from gui.protocols.controller import BaseController
from gui.services.images.http_source import HTTPCaptureSource
from gui.services.images.source import ImageSource
from gui.services.images.video_source import VideoSource
from gui.services.images.webcam_source import WebCamSource
from gui.view.app_view import AppView

SOURCES = [
    (WebCamSource, "Ctrl+W"),
    (VideoSource, "Ctrl+V"),
    (HTTPCaptureSource, "Ctrl+H"),
]
UPDATE_INTERVAL_MS = int((1 / 30) * 1000)  # Update interval for the UI in milliseconds


class SourceController(BaseController):
    def __init__(self, view: AppView, model: AppModel, event_channel: EventChannel):
        super().__init__(view, model, event_channel)
        self._thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._current_source: ImageSource | None = None
        self._source_start_pending = False
        self._start_after_id: str | None = None

    def bind_menu(self, menu: ttk.Menu) -> None:
        for source, accel in SOURCES:
            menu.add_command(
                label=source.get_name(),
                command=lambda src=source: self.on_select_source(src.get_name()),
                accelerator=accel,
            )

        menu.add_separator()
        menu.add_command(label="Stop Stream", command=self.stop)

    def bind_components(self):
        self._view.master.bind_all(
            "<Control-w>", lambda event: self.on_select_source(WebCamSource.get_name())
        )
        self._view.master.bind_all(
            "<Control-h>",
            lambda event: self.on_select_source(HTTPCaptureSource.get_name()),
        )
        self._view.master.bind_all(
            "<Control-v>", lambda event: self.on_select_source(VideoSource.get_name())
        )

    def start(self):
        pass

    def set_source_by_value(self, value: str):
        # check for int or http or path
        if value.isdigit():
            source = WebCamSource(int(value))
        elif value.startswith("http"):
            source = HTTPCaptureSource(value)
        else:
            source = VideoSource(value)

        self.set_source(source)

    def set_source(self, source: ImageSource | None) -> None:
        """Stop the current stream and start *source* when it has shut down."""
        self.stop()
        self._current_source = source
        if source is None:
            logging.info("No capture source selected")
            return

        logging.info(f"Starting capture source {source.get_name()}")
        self._source_start_pending = True
        self._start_source_when_ready()

    def stop(self) -> None:
        """Request the active source to stop and release its resources."""
        self._source_start_pending = False
        source = self._current_source
        self._current_source = None
        if self._stop_event is not None:
            self._stop_event.set()

        if source is not None:
            logging.info(f"Stopping capture source {source.get_name()}")
            try:
                source.close()
            except Exception:
                logging.exception(f"Could not close capture source {source}")

        if self._thread is None or not self._thread.is_alive():
            self._thread = None
            self._stop_event = None

    def _start_source_when_ready(self) -> None:
        """Start the selected source after any previous capture thread exits."""
        if not self._source_start_pending:
            return
        if self._thread is not None and self._thread.is_alive():
            if self._start_after_id is None:
                self._start_after_id = self._view.after(50, self._poll_source_start)
            return

        self._thread = None
        self._stop_event = None
        source = self._current_source
        if source is None:
            self._source_start_pending = False
            return

        self._source_start_pending = False
        stop_event = threading.Event()
        thread = threading.Thread(
            target=self._update,
            args=(source, stop_event),
            daemon=True,
        )
        self._stop_event = stop_event
        self._thread = thread
        thread.start()

    def _poll_source_start(self) -> None:
        """Retry a pending source start after the previous thread has exited."""
        self._start_after_id = None
        self._start_source_when_ready()

    def _update(self, source: ImageSource, stop_event: threading.Event) -> None:
        """Read frames continuously from one capture source."""
        try:
            source.open()
            while not stop_event.is_set():
                frame = source.read_frame()
                if frame is None or stop_event.is_set():
                    break

                processed_frame = source.process_frame(frame)
                if processed_frame is not None:
                    self._event_channel.emit(FrameCapturedEvent(processed_frame))
                else:
                    time.sleep(0.01)
        except Exception:
            logging.exception(f"Capture loop of {source} stopped unexpectedly")
        finally:
            self._event_channel.emit(CaptureEnded())
            try:
                source.close()
            except Exception:
                logging.exception(f"Could not close capture source {source}")

    def on_select_source(self, source_name: str) -> None:
        """
        Handle source selection from the UI. Prompts the user for any required
        parameters (camera index, file path, URL) and then starts the stream.
        """
        if self._model.mode is not AppMode.GAME:
            logging.info("Sources are only available while playing a game")
            return
        try:
            if source_name == VideoSource.get_name():
                path = filedialog.askopenfilename(title="Open video file")
                if not path:
                    return
                source = VideoSource(path)

            elif source_name == WebCamSource.get_name():
                idx = ttk.Querybox.get_integer(
                    "Enter camera index (0,1,...):",
                    title="Camera index",
                    minvalue=0,
                    parent=self._view,
                )
                if idx is None:
                    return
                source = WebCamSource(idx)

            elif source_name == HTTPCaptureSource.get_name():
                url = ttk.Querybox.get_string(
                    "Enter HTTP stream URL:",
                    title="Stream URL",
                    initialvalue="http://",
                    parent=self._view,
                )
                if not url:
                    return
                source = HTTPCaptureSource(url)

            else:
                for name, cls in self.source_manager.get_sources():
                    if name == source_name:
                        source = cls()
                        break
                else:
                    raise ValueError(f"Unknown source: {source_name}")

            self.set_source(source)

        except Exception:
            logging.exception(f"Could not start source {source_name}")
            self.set_source(None)
