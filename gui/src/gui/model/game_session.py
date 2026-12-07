from scored_lib.dart.dart_throw import DartThrow
from scored_lib.game.dart_leg import ThrowResult
from scored_lib.game.game_leg import GameLeg
from scored_lib.game.player import Player
from scored_lib.game.rule import FinishRule, StartRule


class GameSession:
    """Boundary for the optional active game and its lifecycle operations."""

    def __init__(self) -> None:
        self.game: GameLeg | None = None

    @property
    def active(self) -> bool:
        return self.game is not None and not self.game.is_finished

    def start(
        self,
        players: tuple[Player, ...],
        starting_score: int,
        start_rule: StartRule,
        finish_rule: FinishRule,
    ) -> GameLeg:
        self.game = GameLeg(players, starting_score, start_rule, finish_rule)
        return self.game

    def add_throw(self, dart_throw: DartThrow) -> tuple[Player, ThrowResult, bool] | None:
        if self.game is None or self.game.is_finished:
            return None
        return self.game.add_throw(dart_throw)

    def next_player(self) -> Player | None:
        if self.game is None or self.game.is_finished:
            return None
        return self.game.next_player()

    def undo_last_throw(self):
        if self.game is None or self.game.is_finished:
            return None
        return self.game.undo_last_throw()

    def edit_current_throw(self, dart_throw: DartThrow, throw: int) -> ThrowResult | None:
        if self.game is None or self.game.is_finished:
            return None
        return self.game.current_leg.edit_current_throw(dart_throw, throw=throw)
