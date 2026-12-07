from scored_lib.game.player import Player

from gui.model.args import AppConfig, AppMode
from gui.model.game_session import GameSession
from gui.model.recording_session import RecordingSession


class AppModel:
    """Single source of truth for shared application state"""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.mode: AppMode = config.app_mode
        self.players: list[Player] = []
        self.game_session = GameSession()
        self.recording_session = RecordingSession(
            recording_directory=config.data_dir,
            recording_enabled=config.data_dir is not None,
        )
