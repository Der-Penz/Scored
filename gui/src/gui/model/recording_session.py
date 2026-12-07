from dataclasses import dataclass
from pathlib import Path


@dataclass
class RecordingSession:
    """Selected destination and active state for game sample recording."""

    recording_directory: Path | None = None
    recording_enabled: bool = False

    def __post_init__(self) -> None:
        if self.recording_directory is not None:
            self.recording_directory = Path(self.recording_directory)

    def select_directory(self, directory: Path) -> None:
        self.recording_directory = Path(directory)
        self.recording_enabled = True

    def start(self) -> bool:
        if self.recording_directory is None:
            return False
        self.recording_enabled = True
        return True

    def stop(self) -> None:
        self.recording_enabled = False
