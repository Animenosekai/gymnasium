import argparse

from etiquette import __version__


def main() -> None:
    """"""
    print("hello world")


def entry() -> None:
    """"""
    parser = argparse.ArgumentParser(
        description="A simple and straightforward machine learning framework",
    )
    parser.add_argument("--version", "-v", action="version", version=__version__)
    args = parser.parse_args()
    main()


if __name__ == "__main__":
    entry()
