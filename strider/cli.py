#!/usr/bin/env python3


def get_parser():
    from argparse import ArgumentParser

    from strider import version

    parser = ArgumentParser("strider")

    parser.add_argument("-v", "--version", action="version", version=version)
    parser.add_argument(
        "-l", "--licence", action="store_true", help="Show licence and exit"
    )

    commands_parser = parser.add_subparsers(dest="command")

    return parser


def main():
    parser = get_parser()
    args = parser.parse_args()

    if args.licence:
        import sys

        from strider import licence

        print(licence)
        sys.exit()

    match args.command:
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
