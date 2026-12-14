"""Robot description descriptor; parsing is backend-specific."""
from dataclasses import dataclass
from pathlib import Path
from .pipeline import validate_asset

@dataclass(frozen=True)
class RobotAsset:
    description: Path

    @classmethod
    def from_file(cls, path):
        return cls(validate_asset(path, {'.urdf', '.sdf', '.xml', '.mjcf'}))
