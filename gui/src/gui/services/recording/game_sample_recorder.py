from __future__ import annotations

import logging
import threading
import uuid
from pathlib import Path

import numpy as np
from gui.events.event_types import ThrowEdited, ThrowRecorded, ThrowRemoved
from scored_lib.annotation.image_annotation import ImageAnnotation
from scored_lib.annotation.leg_annotation import LegAnnotation
from scored_lib.annotation.leg_annotation_handler import LegAnnotationHandler
from scored_lib.annotation.sample_store import write_sample
from scored_lib.annotation.throw_annotation import AnnotatedThrow
from scored_lib.game.game_leg import GameLeg
from scored_lib.game.player import Player


class GameSampleRecorder:
    """Persist one frame and score annotation for each recorded game throw."""

    def __init__(self) -> None:
        self._frame: np.ndarray | None = None
        self._frame_lock = threading.Lock()
        self._handlers: dict[str, LegAnnotationHandler] = {}
        self._samples: dict[tuple[str, int, int], LegAnnotationHandler] = {}
        self._game: GameLeg | None = None
        self._players: list[Player] = []
        self._directory: Path | None = None

    def cache_frame(self, frame: np.ndarray | None) -> None:
        """Cache a frame from the capture thread without touching Tk."""
        with self._frame_lock:
            self._frame = frame

    def clear_frame(self) -> None:
        with self._frame_lock:
            self._frame = None

    def start_game(
        self,
        game: GameLeg,
        players: list[Player],
        directory: Path | None,
    ) -> None:
        self._samples.clear()
        self._handlers = {}
        self._game = game if directory is not None else None
        self._players = players
        self._directory = directory

    def start_recording(
        self,
        game: GameLeg | None,
        players: list[Player],
        directory: Path,
    ) -> None:
        self._game = game
        self._players = players
        self._directory = directory
        self._handlers = {}

    def _create_handlers(self, game: GameLeg, players: list[Player], directory: Path) -> None:
        handlers: dict[str, LegAnnotationHandler] = {}
        for player in players:
            leg_id = f"{player.id}_{uuid.uuid4().hex}"
            info = LegAnnotation(
                leg_id=leg_id,
                player_name=player.name,
                starting_score=game.starting_score,
            )
            handlers[player.id] = LegAnnotationHandler(
                directory=directory / player.id / leg_id,
                info=info,
            )
        self._handlers = handlers
        self.clear_frame()

    def record_throw(self, event: ThrowRecorded) -> str | None:
        with self._frame_lock:
            frame = self._frame
            self._frame = None
        if (
            frame is None
            or not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.size == 0
        ):
            return (
                f"No valid camera frame available for round {event.result.round}, "
                f"throw {event.result.throw}; sample skipped."
            )

        handler = self._handlers.get(event.player.id)
        if handler is None and self._game is not None and self._directory is not None:
            try:
                self._create_handlers(self._game, self._players, self._directory)
            except OSError as error:
                logging.exception("Could not prepare recording directories")
                return f"Could not prepare recording directory: {error}"
            handler = self._handlers.get(event.player.id)
        if handler is None:
            logging.warning(f"No recording leg for player {event.player.id}; sample skipped.")
            return "No recording leg is available; sample skipped."

        result = event.result
        annotation = ImageAnnotation(
            round=result.round,
            throw=result.throw,
            is_bust=result.bust,
            throws=[AnnotatedThrow(throw_data=result.dart_throw)],
        )
        try:
            handler.save(annotation, frame)
        except (OSError, ValueError) as error:
            logging.exception("Could not save recorded game sample")
            return f"Could not save sample: {error}"
        self._samples[(event.player.id, result.round, result.throw)] = handler
        return None

    def edit_throw(self, event: ThrowEdited) -> None:
        key = (event.player.id, event.result.round, event.result.throw)
        handler = self._samples.get(key)
        if handler is None or not handler.exists(event.result.round, event.result.throw):
            return
        sample = handler.read(event.result.round, event.result.throw)
        annotation = sample.annotation
        annotation.is_bust = event.result.bust
        annotation.throws = [AnnotatedThrow(throw_data=event.result.dart_throw)]
        write_sample(handler.sample_directory(event.result.round, event.result.throw), annotation)

    def remove_throw(self, event: ThrowRemoved) -> None:
        key = (event.player.id, event.round, event.throw)
        handler = self._samples.pop(key, None)
        if handler is not None:
            handler.mark_removed(event.round, event.throw)

    def finish_game(self, winner: Player | None) -> None:
        for player_id, handler in self._handlers.items():
            handler.end_leg(winner is not None and winner.id == player_id)
