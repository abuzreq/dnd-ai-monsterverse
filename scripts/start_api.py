"""Development server stub for Monsterverse APIs."""

from monsterverse.interface.api import MonsterverseAPI


def main() -> None:
    """Start the API service (placeholder)."""
    api = MonsterverseAPI()
    print("Monsterverse API skeleton ready.")
    print("Mount /query_text, /generate_monster, etc., via FastAPI/Streamlit.")
    # TODO: wire API methods to a web framework and serve the visualization payloads


if __name__ == "__main__":
    main()
