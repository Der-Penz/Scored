import logging

import ttkbootstrap as ttk
from scored_lib.game.player import Player

from gui.events.event_channel import EventChannel
from gui.events.event_types import (
    DartThrowEvent,
    GameEnded,
    GameStarted,
    GameStateChanged,
    PlayerAdded,
    PlayerRemoved,
    ThrowRecorded,
    ThrowRemoved,
    TurnChanged,
    UndoRequested,
)
from gui.model.args import AppMode
from gui.model.layout import Panel
from gui.model.model import AppModel
from gui.protocols.controller import BaseController
from gui.view.app_view import AppView
from gui.view.game.turn_end_overlay import TurnEndOverlay
from gui.view.game.turn_view import TurnView
from gui.view.widgets.dartgame_dialogs import ask_game_settings, ask_remove_player


class DartGameController(BaseController):
    def __init__(self, view: AppView, model: AppModel, event_channel: EventChannel):
        super().__init__(view, model, event_channel)
        self._turn_pending = False

    @property
    def turn_view(self) -> TurnView:
        """The live turn view; the control panel is rebuilt when it changes host."""
        return self._view.game_view.turn_view

    @property
    def turn_overlay(self) -> TurnEndOverlay:
        """The live turn end overlay; rebuilt with the control panel."""
        return self._view.game_view.scorepad_view.turn_overlay

    def bind_menu(self, menu: ttk.Menu) -> None:
        menu.add_command(label="Add Player", command=self._add_player, accelerator="Ctrl+P")
        menu.add_command(label="Remove Player", command=self._remove_player)
        menu.add_separator()
        menu.add_command(label="Start Game", command=self._start_game, accelerator="Ctrl+G")

    def bind_components(self) -> None:
        self._view.master.bind_all("<Control-p>", lambda _: self._add_player())
        self._view.master.bind_all("<Control-g>", lambda _: self._start_game())
        self._event_channel.subscribe(DartThrowEvent, self._on_dart_throw)
        self._event_channel.subscribe(GameStateChanged, lambda _: self._refresh_current_turn())
        self._event_channel.subscribe(UndoRequested, lambda e: self._undo_throw())
        self.on_panel_rebound(Panel.CONTROL, self._restore_control_panel)

    def _restore_control_panel(self) -> None:
        """Put a rebuilt control panel back into the state the game is in."""
        self.turn_overlay.bind_callbacks(on_next=self._on_turn_next, on_undo=self._on_turn_undo)
        self._refresh_current_turn()
        if self._turn_pending:
            # A layout change can happen while waiting for the turn to be confirmed.
            self.turn_overlay.show()

    def _on_dart_throw(self, event: DartThrowEvent) -> None:
        if self._model.game_session.game is None:
            ttk.Messagebox.show_info(
                message="Start a game before throwing darts.",
                title="No Game Running",
                parent=self._view,
            )
            return
        if self._turn_pending:
            return

        outcome = self._model.game_session.add_throw(event.throw)
        if outcome is None:
            return
        player, result, end_turn = outcome
        game = self._model.game_session.game

        bust_text = " (bust)" if result.bust else ""
        checkout_text = " (checkout)" if result.finished else ""
        logging.info(
            f"{player.name} threw {event.throw.short_label}: "
            f"{result.score_before} -> {result.score_after}{bust_text}{checkout_text}"
        )

        self._event_channel.emit(ThrowRecorded(player=player, result=result))
        self._event_channel.emit(GameStateChanged())

        if game is not None and game.is_finished:
            winner = game.winner
            logging.info(f"{winner.name if winner else 'nobody'} won the game")
            self.turn_view.reset_throws()
            self._event_channel.emit(GameEnded())
            ttk.Messagebox.show_info(
                message=f"{winner.name} wins!" if winner else "Game finished.",
                title="Game Over",
                parent=self._view,
            )
            return

        if end_turn:
            self._turn_pending = True
            self.turn_overlay.show()

    def _on_turn_next(self) -> None:
        """Confirm the finished turn and advance to the next player."""
        if not self._turn_pending:
            return
        next_player = self._model.game_session.next_player()
        if next_player is None:
            return
        self._turn_pending = False

        self.turn_overlay.hide()
        self.turn_view.reset_throws()
        logging.debug(f"Turn confirmed, next player is {next_player.name}")
        self._event_channel.emit(TurnChanged())

    def _on_turn_undo(self) -> None:
        """Undo the last throw and let the same player throw again."""
        if (
            self._turn_pending is False
        ):  # prevent accidental clicks when no turn is pending from focus issues
            return
        self._undo_throw()

    def _undo_throw(self) -> None:
        """Remove the most recent throw and refresh the UI."""
        game = self._model.game_session.game
        if game is None or game.is_finished:
            return

        if self._turn_pending:
            self._turn_pending = False
            self.turn_overlay.hide()

        removed = self._model.game_session.undo_last_throw()

        if removed is not None:
            logging.info(f"Removed last throw {removed.dart_throw.short_label}")
            # undo_last_throw restores the active player to whoever made the
            # removed throw, so this is the leg the sample belongs to.
            self._event_channel.emit(
                ThrowRemoved(
                    player=game.current_player,
                    dart_throw=removed.dart_throw,
                    round=removed.round,
                    throw=removed.throw,
                )
            )
        self._event_channel.emit(GameStateChanged())

    def _refresh_current_turn(self) -> None:
        """Redraw the current player's registered throws into the turn view."""
        game = self._model.game_session.game
        if game is None:
            return

        current_leg = game.current_leg
        self.turn_view.reset_throws()
        for idx, throw_result in enumerate(current_leg.current_turn_throws):
            self.turn_view.set_throw(idx + 1, str(throw_result.dart_throw.short_label))

    def start(self) -> None:
        self._restore_control_panel()

    def _add_player(self) -> None:
        """Prompt for a player name and add them to the player list."""

        if self._model.mode is not AppMode.GAME:
            logging.info("Players can only be added while playing a game")
            return

        if self._model.game_session.game is not None:
            ttk.Messagebox.show_info(
                message="Cannot add players while a game is in progress.",
                title="Add Player",
                parent=self._view,
            )
            return

        name = ttk.Querybox.get_string(
            prompt="Player name:",
            title="Add Player",
            parent=self._view,
        )
        if not name:
            return
        p = Player(name=name)
        self._model.players.append(p)
        logging.info(f"Added player {p.name}")
        self._event_channel.emit(PlayerAdded(player=p))

    def _remove_player(self) -> None:
        """Prompt the user to select a player to remove, then update the view."""

        if self._model.mode is not AppMode.GAME:
            logging.info("Players can only be removed while playing a game")
            return

        if self._model.game_session.game is not None:
            ttk.Messagebox.show_info(
                message="Cannot remove players while a game is in progress.",
                title="Remove Player",
                parent=self._view,
            )
            return

        if not self._model.players:
            ttk.Messagebox.show_info(
                message="No players to remove.",
                title="Remove Player",
                parent=self._view,
            )
            return

        selected = ask_remove_player(self._view, self._model.players)
        if selected is None:
            return

        self._model.players.remove(selected)
        logging.info(f"Removed player {selected.name}")
        self._event_channel.emit(PlayerRemoved(player=selected))

    def _start_game(self) -> None:
        """Start a new game session after validating players and settings."""
        if self._model.mode is not AppMode.GAME:
            logging.info("A game can only be started in game mode")
            return

        if not self._model.players:
            ttk.Messagebox.show_info(
                message="Add at least one player before starting.",
                title="Start Game",
                parent=self._view,
            )
            return

        settings = ask_game_settings(self._view)
        if settings is None:
            return
        starting_score, start_rule, finish_rule = settings

        self._model.game_session.start(
            players=tuple(self._model.players),
            starting_score=starting_score,
            start_rule=start_rule,
            finish_rule=finish_rule,
        )

        self.turn_view.reset_throws()

        names = ", ".join(player.name for player in self._model.players)
        logging.info(
            f"Started game with {names}, starting score {starting_score}, "
            f"start rule {start_rule.value}, finish rule {finish_rule.value}"
        )

        self._event_channel.emit(GameStarted())
