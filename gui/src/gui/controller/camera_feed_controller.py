import contextlib
import logging
import time
import tkinter as tk
from concurrent.futures import Future, ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image
from scored_lib.detection.board.detector import DartboardDetection, detect_dartboard

from gui.events.event_channel import EventChannel
from gui.events.event_types import CaptureEnded, FrameCapturedEvent
from gui.model.layout import Panel
from gui.model.model import AppModel
from gui.protocols.controller import BaseController
from gui.view.app_view import AppView

UPDATE_INTERVAL_MS = int((1 / 30) * 1000)
DETECTION_INTERVAL = 1.0
DETECTION_MAX_SIZE = 1280


def _detect_board(frame: np.ndarray) -> DartboardDetection | None:
    height, width = frame.shape[:2]
    scale = DETECTION_MAX_SIZE / max(width, height)
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    try:
        detection = detect_dartboard(frame)
    except ValueError:
        return None

    # A divider grid is returned only with at least 12 directly supported dividers.
    return detection if detection.wire_angles.size else None


class CameraFeedController(BaseController):
    """
    Renders the captured frames into the camera feed panel.

    The render loop and the frame subscription only run while the panel is
    actually on screen; the layout controller drives that through
    :meth:`set_active`.
    """

    def __init__(self, view: AppView, model: AppModel, event_channel: EventChannel):
        super().__init__(view, model, event_channel)
        # Capture callbacks run on the source thread. Publish the stream generation
        # and latest frame together so the render loop can take a consistent snapshot.
        self._capture: tuple[int, np.ndarray | None] = (0, None)
        self._displayed_capture = self._capture
        self._submitted_capture = self._capture
        self._redraw = True
        self.capture_event_subscription = None
        self._active = False
        self._after_id: str | None = None
        self._debug = tk.BooleanVar(master=view, value=False)
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="board-detection")
        self._job: Future[DartboardDetection | None] | None = None
        self._next_detection = 0.0
        self._detection: DartboardDetection | None = None
        self._checked = False

    def bind_menu(self, menu: tk.Menu) -> None:
        menu.add_separator()
        menu.add_checkbutton(
            label="Dartboard Detection Debug", variable=self._debug, command=self._request_redraw
        )

    def bind_components(self) -> None:
        self.on_panel_rebound(Panel.SOURCE, self._request_redraw)
        self._event_channel.subscribe(CaptureEnded, self._on_capture_ended)

    def _request_redraw(self) -> None:
        self._redraw = True

    def _on_frame_captured(self, event: FrameCapturedEvent) -> None:
        self._capture = (self._capture[0], event.frame)

    def _on_capture_ended(self, _: CaptureEnded) -> None:
        self._capture = (self._capture[0] + 1, None)

    def start(self) -> None:
        if self._active:
            self._start_rendering()

    def close(self) -> None:
        self.set_active(False)
        self._worker.shutdown(wait=False, cancel_futures=True)

    # -- visibility -------------------------------------------------------

    def set_active(self, active: bool) -> None:
        """Start or stop rendering as the camera feed panel is shown or hidden."""
        if active == self._active:
            return

        self._active = active
        if active:
            self._subscribe()
            self._start_rendering()
        else:
            self._stop_rendering()
            self._unsubscribe()

    def _subscribe(self) -> None:
        if self.capture_event_subscription is None:
            self.capture_event_subscription = self._event_channel.subscribe(
                FrameCapturedEvent, self._on_frame_captured
            )

    def _unsubscribe(self) -> None:
        if self.capture_event_subscription is not None:
            self.capture_event_subscription.cancel()
            self.capture_event_subscription = None

    # -- render loop ------------------------------------------------------

    def _start_rendering(self) -> None:
        if self._after_id is None:
            self._after_id = self._view.after(UPDATE_INTERVAL_MS, self._render_image)

    def _stop_rendering(self) -> None:
        if self._after_id is not None:
            with contextlib.suppress(tk.TclError):
                self._view.after_cancel(self._after_id)
            self._after_id = None

    def _render_image(self) -> None:
        self._after_id = None

        capture = self._capture
        generation, frame = capture
        if generation != self._displayed_capture[0]:
            self._detection = None
            self._checked = False
            self._next_detection = 0.0
            self._redraw = True

        self._update_detection(capture)
        if self._redraw or capture is not self._displayed_capture:
            source_view = self._view.source_view
            image = Image.fromarray(frame) if frame is not None else None
            source_view.display_image(image, self._detection if self._debug.get() else None)
            if self._redraw:
                source_view.show_board_missing(self._checked and self._detection is None)
            self._displayed_capture = capture
            self._redraw = False

        if self._active:
            self._after_id = self._view.after(UPDATE_INTERVAL_MS, self._render_image)

    def _update_detection(self, capture: tuple[int, np.ndarray | None]) -> None:
        generation, frame = capture
        if self._job is not None:
            if not self._job.done():
                return

            if generation == self._submitted_capture[0]:
                try:
                    self._detection = self._job.result()
                    self._checked = True
                except Exception:
                    logging.exception("Could not run dartboard detection")
                    self._detection = None
                    self._checked = False
                self._redraw = True
            self._job = None

        now = time.monotonic()
        if (
            frame is not None
            and capture is not self._submitted_capture
            and now >= self._next_detection
        ):
            self._job = self._worker.submit(_detect_board, frame)
            self._submitted_capture = capture
            self._next_detection = now + DETECTION_INTERVAL
