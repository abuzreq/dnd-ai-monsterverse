"""Basic tests ensuring skeleton symbols import cleanly."""

from monsterverse import config


def test_importable() -> None:
    """Ensure the package imports without runtime errors."""
    assert config.PROJECT_ROOT.exists()
