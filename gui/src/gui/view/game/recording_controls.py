import tkinter as tk
from collections.abc import Callable
from pathlib import Path

import ttkbootstrap as ttk


class RecordingControls(ttk.Frame):
    """Game-mode control for starting and stopping sample recording."""

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master, style="Card.TFrame", padding=(6, 4))
        self._on_toggle: Callable[[], None] | None = None
        self.button = ttk.Button(self, text="Record", command=self._toggle)
        self.button.pack(side="left", padx=(0, 8))
        self.status = ttk.Label(self, text="Recording off")
        self.status.pack(side="left", fill="x", expand=True)

    def set_callback(self, callback: Callable[[], None]) -> None:
        self._on_toggle = callback

    def set_state(self, enabled: bool, directory: Path | None, status: str = "") -> None:
        self.button.config(text="Stop Recording" if enabled else "Record")
        state = (
            f"Recording to {directory}"
            if enabled
            else (f"Ready to record in {directory}" if directory else "Recording off")
        )
        self.status.config(text=f"{state} · {status}" if status else state)

    def _toggle(self) -> None:
        if self._on_toggle is not None:
            self._on_toggle()
