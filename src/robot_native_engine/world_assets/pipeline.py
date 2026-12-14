"""Basic path validation for future asset loaders."""
from pathlib import Path

def validate_asset(path, suffixes):
    path = Path(path).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in suffixes:
        raise ValueError(f"unsupported asset: {path}")
    return path
