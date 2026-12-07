import ttkbootstrap as ttk

from gui.events.event_channel import EventChannel
from gui.events.event_types import (
    GameEnded,
    GameStarted,
    GameStateChanged,
    TurnChanged,
)
from gui.model.args import AppMode
from gui.model.model import AppModel
from gui.protocols.controller import BaseController
from gui.view.app_view import AppView


class MenuController(BaseController):
    def __init__(self, view: AppView, model: AppModel, event_channel: EventChannel):
        super().__init__(view, model, event_channel)

    def bind_menu(self, _: ttk.Menu) -> None:
        self.status_label = ttk.Label(self._view.menu_frame, text="Scored")
        self.status_label.pack(side="right", padx=10, pady=2)

    def bind_components(self) -> None:
        self._event_channel.subscribe(GameStarted, lambda _: self.set_normal_status())
        self._event_channel.subscribe(GameStateChanged, lambda _: self.set_normal_status())
        self._event_channel.subscribe(TurnChanged, lambda _: self.set_normal_status())
        self._event_channel.subscribe(GameEnded, lambda _: self.on_game_ended())

    def on_game_ended(self) -> None:
        game = self._model.game_session.game
        if game is None or game.winner is None:
            self.set_status("Game finished. Waiting for a new game to start...")
            return
        self.set_status(f"{game.winner.name} finished the game! Waiting for new game to start...")

    def start(self) -> None:
        self._refresh_mode_status(self._model.mode)

    def _refresh_mode_status(self, mode: AppMode) -> None:
        """Show what the app is doing in *mode* in the menu bar."""
        if mode is AppMode.LABEL:
            self.set_status("Label mode")
        elif self._model.game_session.game is None:
            self.set_status("Scored")
        else:
            self.set_normal_status()

    def set_status(self, msg: str) -> None:
        self.status_label.config(text=msg)

    def set_normal_status(self) -> None:
        game = self._model.game_session.game
        if game is None:
            self.set_status("Scored")
            return

        round = f"Round: {game.current_leg.round} |Throw: {game.current_leg.throw}"
        rule = (
            f"Opening: {game.start_rule.value} |"
            f"Finish: {game.finish_rule.value} |"
            f"Starting: {game.starting_score}"
        )
        msg = f"{rule} | {round}"
        self.status_label.config(text=msg)
