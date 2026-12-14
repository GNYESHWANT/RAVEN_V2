"""Scene asset descriptors; mesh loading is backend-specific."""
from dataclasses import dataclass
from pathlib import Path
from .pipeline import validate_asset

@dataclass(frozen=True)
class SceneAsset:
    mesh: Path

    @classmethod
    def from_file(cls, path):
        return cls(validate_asset(path, {'.obj', '.stl', '.glb'}))
