"""The ``semafor`` command: opens the viewer."""


def main() -> None:
    """Starts the window. napari is imported here because it is slow to load."""
    from semafor.demo import run

    run()
