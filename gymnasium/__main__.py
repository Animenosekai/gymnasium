"""CLI entry point for Gymnasium."""

import argparse

from gymnasium.__info__ import __version__


def main() -> None:
    """Run the main logic for the CLI."""


def entry() -> None:
    """Parse arguments and execute the main function."""
    parser = argparse.ArgumentParser(
        description="A simple and straightforward machine learning framework",
    )
    parser.add_argument("--version", "-v", action="version", version=__version__)
    parser.parse_args()
    main()


if __name__ == "__main__":
    entry()
