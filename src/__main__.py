"""Entry point for the Monsterverse CLI."""

from __future__ import annotations

from .config import AppConfig


def main() -> None:
    """Simple CLI that outlines available commands."""
    config = AppConfig()
    print(f"{config.project_name} CLI skeleton — functionality coming soon.")
    print("Use the data_intelligence, generation, and interface packages to expand capabilities.")


if __name__ == "__main__":
    main()
