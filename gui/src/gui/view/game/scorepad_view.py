import tkinter as tk

import ttkbootstrap as ttk
from gui.view.game.turn_end_overlay import TurnEndOverlay
from scored_lib.dart.multiplier import Multiplier


class ScorepadView(ttk.Frame):
    """Numeric scorepad with multiplier controls and turn confirmation."""

    def __init__(self, master: tk.Misc):
        super().__init__(master, style="Card.TFrame")
        self._highlighted_multiplier: Multiplier | None = None
        self._create_widgets()
        self.turn_overlay = TurnEndOverlay(self)

    def _create_widgets(self) -> None:
        for row in range(5):
            self.rowconfigure(row, weight=1)
        for column in range(5):
            self.columnconfigure(column, weight=1)

        self.number_buttons = {}
        style = {"sticky": "nsew", "padx": 2, "pady": 2}
        for number in range(1, 21):
            button = ttk.Button(self, text=str(number), width=3)
            button.grid(row=(number - 1) // 5, column=(number - 1) % 5, **style)
            self.number_buttons[number] = button

        self.double_btn = ttk.Button(self, text="D", bootstyle="ghost")
        self.triple_btn = ttk.Button(self, text="T", bootstyle="ghost")
        self.bull25 = ttk.Button(self, text="25", bootstyle="success")
        self.bull50 = ttk.Button(self, text="50", bootstyle="success")
        self.miss = ttk.Button(self, text="Miss", bootstyle="danger")

        self.double_btn.grid(row=4, column=0, **style)
        self.triple_btn.grid(row=4, column=1, **style)
        self.bull25.grid(row=4, column=2, **style)
        self.bull50.grid(row=4, column=3, **style)
        self.miss.grid(row=4, column=4, **style)

    def _prefix_number_btns(self, prefix: str) -> None:
        for number, button in self.number_buttons.items():
            text = f"{prefix}{number}"
            if button.cget("text") != text:
                button.config(text=text)

    def highlight_multiplier(self, multiplier: Multiplier) -> None:
        previous = self._highlighted_multiplier
        if previous == multiplier:
            return

        if previous == Multiplier.DOUBLE:
            self.double_btn.config(bootstyle="ghost")
        elif previous == Multiplier.TRIPLE:
            self.triple_btn.config(bootstyle="ghost")

        if multiplier == Multiplier.DOUBLE:
            self.double_btn.config(bootstyle="secondary")
        elif multiplier == Multiplier.TRIPLE:
            self.triple_btn.config(bootstyle="secondary")

        self._highlighted_multiplier = multiplier
        prefix = {
            Multiplier.DOUBLE: "D",
            Multiplier.TRIPLE: "T",
        }.get(multiplier, "")
        self._prefix_number_btns(prefix)
