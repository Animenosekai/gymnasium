import argparse

from etiquette import __version__


def main():
    """"""
    pass


def entry():
    """"""
    parser = argparse.ArgumentParser(description="Label images with style")
    parser.add_argument("--version", "-v", action="version", version=__version__)
    args = parser.parse_args()
    main()


if __name__ == "__main__":
    entry()

