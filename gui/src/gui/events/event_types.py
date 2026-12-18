from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scored_lib.dart.dart_throw import DartThrow
from scored_lib.game.dart_leg import ThrowResult
from scored_lib.game.player import Player

from gui.model.layout import Panel


@dataclass(frozen=True)
class DartThrowEvent:
    """Carries a new dart throw that should be registered."""

    throw: DartThrow


@dataclass(frozen=True)
class PlayerAdded:
    """Carries the player that was added to the player list."""

    player: Player


@dataclass(frozen=True)
class PlayerRemoved:
    """Carries the player that was removed from the player list."""

    player: Player


@dataclass(frozen=True)
class GameStateChanged:
    """Notification that the game state changed and views should redraw."""


@dataclass(frozen=True)
class ThrowRecorded:
    """Notification that a throw was registered for the given player."""

    player: Player
    result: ThrowResult


@dataclass(frozen=True)
class ThrowEdited:
    """Notification that an already registered throw was replaced."""

    player: Player
    result: ThrowResult
    previous: DartThrow


@dataclass(frozen=True)
class ThrowRemoved:
    """Notification that a registered throw was removed again."""

    player: Player
    dart_throw: DartThrow
    round: int
    throw: int


@dataclass(frozen=True)
class TurnChanged:
    """Notification that the current player changed."""


@dataclass(frozen=True)
class UndoRequested:
    """Notification that the user wants to undo the last registered throw."""


@dataclass(frozen=True)
class GameStarted:
    """Notification that a new game was started."""


@dataclass(frozen=True)
class GameEnded:
    """Notification that the current game ended."""


@dataclass(frozen=True)
class FrameCapturedEvent:
    """Carries the captured frame (too transient for model storage)."""

    frame: np.ndarray


@dataclass(frozen=True)
class CaptureEnded:
    """Notification that the capture thread will deliver no more frames for this source."""


@dataclass(frozen=True)
class RecordingStateChanged:
    """Notification that game sample recording state or status changed."""

    enabled: bool
    directory: Path | None
    status: str


@dataclass(frozen=True)
class PanelRebound:
    """Notification that a panel's widgets were rebuilt for a new host."""

    panel: Panel


@dataclass(frozen=True)
class PanelClosed:
    """Notification that the user closed a floating panel window."""

    panel: Panel
