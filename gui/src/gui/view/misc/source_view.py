import tkinter as tk
from collections.abc import Sequence

import numpy as np
import ttkbootstrap as ttk
from gui.protocols.dartboard_protocol import DartboardProtocol
from PIL import Image, ImageTk
from scored_lib.detection.board.detector import DartboardDetection, draw_dartboard_overlay
from scored_lib.game.dart_leg import ThrowResult


class SourceView(ttk.Frame, DartboardProtocol):
    """View for the live camera or source feed."""

    def __init__(self, master: tk.Misc):
        super().__init__(master)
        self.image_label = ttk.Label(self, anchor="center")
        self.image_label.pack(fill="both")
        self._board_status = ttk.Label(self, text="No dartboard found.", padding=6)
        self._photo_image = None

    def draw_darts(self, throws: Sequence[ThrowResult]) -> None:
        pass

    def clear(self) -> None:
        pass

    def show_board_missing(self, missing: bool) -> None:
        if missing:
            self._board_status.place(relx=0.5, rely=1, y=-8, anchor="s")
        else:
            self._board_status.place_forget()

    def display_image(
        self, pil_image: Image.Image | None, detection: DartboardDetection | None = None
    ) -> None:
        """Display a PIL image in the feed view, optionally with detected board lines."""
        if pil_image is None:
            self.image_label.config(image="")
            self._photo_image = None
            return

        # Fit the image to this panel, not to the column it is docked in.
        width = self.winfo_width()
        height = self.winfo_height()
        if width <= 1 or height <= 1:
            return

        image = pil_image.copy()
        image.thumbnail((width, height), Image.Resampling.BILINEAR)
        if detection is not None:
            pixels = np.array(image)
            draw_dartboard_overlay(pixels, detection)
            image = Image.fromarray(pixels)

        self._photo_image = ImageTk.PhotoImage(image)
        self.image_label.config(image=self._photo_image)
