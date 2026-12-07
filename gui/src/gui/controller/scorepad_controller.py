import tkinter as tk

from scored_lib.dart.dart_throw import DartThrow
from scored_lib.dart.multiplier import Multiplier

from gui.events.event_channel import EventChannel
from gui.events.event_types import DartThrowEvent, UndoRequested
from gui.model.layout import Panel
from gui.model.model import AppModel
from gui.protocols.controller import BaseController
from gui.view.app_view import AppView
from gui.view.game.scorepad_view import ScorepadView


class ScorepadController(BaseController):
    """Bind numeric score-entry buttons and multiplier shortcuts."""

    def __init__(self, view: AppView, model: AppModel, event_channel: EventChannel) -> None:
        super().__init__(view, model, event_channel)
        self.multiplier = Multiplier.SINGLE

    @property
    def scorepad_view(self) -> ScorepadView:
        """The live scorepad, rebuilt when the control panel changes host."""
        return self._view.game_view.scorepad_view

    def bind_menu(self, _: tk.Menu) -> None:
        pass

    def bind_components(self) -> None:
        self._view.master.bind_all("<BackSpace>", lambda _: self._undo_throw())
        self._view.master.bind_all("<Shift_L>", lambda _: self.set_multiplier(Multiplier.DOUBLE))
        self._view.master.bind_all("<Alt_L>", lambda _: self.set_multiplier(Multiplier.TRIPLE))
        self.on_panel_rebound(Panel.CONTROL, self._restore_scorepad)

    def _bind_buttons(self) -> None:
        scorepad = self.scorepad_view
        for number, button in scorepad.number_buttons.items():
            button.config(command=lambda n=number: self.on_number_press(n))
        scorepad.double_btn.config(command=lambda: self.set_multiplier(Multiplier.DOUBLE))
        scorepad.triple_btn.config(command=lambda: self.set_multiplier(Multiplier.TRIPLE))
        scorepad.bull25.config(command=lambda: self.on_special_press(Multiplier.OUTER_BULL))
        scorepad.bull50.config(command=lambda: self.on_special_press(Multiplier.INNER_BULL))
        scorepad.miss.config(command=lambda: self.on_special_press(Multiplier.MISS))

    def _restore_scorepad(self) -> None:
        self._bind_buttons()
        self.scorepad_view.highlight_multiplier(self.multiplier)

    def _undo_throw(self) -> None:
        self._event_channel.emit(UndoRequested())

    def set_multiplier(self, multiplier: Multiplier) -> None:
        if multiplier not in (Multiplier.SINGLE, Multiplier.DOUBLE, Multiplier.TRIPLE):
            multiplier = Multiplier.SINGLE
        self.multiplier = Multiplier.SINGLE if multiplier == self.multiplier else multiplier
        self.scorepad_view.highlight_multiplier(self.multiplier)

    def on_special_press(self, multiplier: Multiplier) -> None:
        if multiplier in (Multiplier.SINGLE, Multiplier.DOUBLE, Multiplier.TRIPLE):
            return
        self._event_channel.emit(DartThrowEvent(throw=DartThrow(number=0, multiplier=multiplier)))
        self.set_multiplier(Multiplier.SINGLE)

    def on_number_press(self, number: int) -> None:
        dart_throw = DartThrow(number=number, multiplier=self.multiplier)
        self._event_channel.emit(DartThrowEvent(throw=dart_throw))
        self.set_multiplier(Multiplier.SINGLE)

    def start(self) -> None:
        self._restore_scorepad()
