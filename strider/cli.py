#!/usr/bin/env python3

_FS = {
    "flat2shards": "Shard the flat structure for distribution",
    "flat2opengait": "Restructure the flat structure into the OpenGait format",
    "shards2opengait": "Restructure the shards into the OpenGait format",
}


def get_parser():
    from argparse import ArgumentParser
    from pathlib import Path

    from ddpw.argparser import inject_platform_args

    from strider import version

    parser = ArgumentParser("strider")

    parser.add_argument("-v", "--version", action="version", version=version)
    parser.add_argument(
        "-l", "--licence", action="store_true", help="Show licence and exit"
    )

    commands_parser = parser.add_subparsers(dest="command")

    fs_parser = commands_parser.add_parser(
        "fs", description="Convert the dataset from one structure to another"
    )
    fs_commands_parser = fs_parser.add_subparsers(dest="fs_command")

    for name, description in _FS.items():
        fs_command = fs_commands_parser.add_parser(
            name, description=description
        )
        fs_command.add_argument(
            "--src", type=Path, required=True, help="Root to convert from"
        )
        fs_command.add_argument(
            "--dst", type=Path, required=True, help="Root to convert into"
        )

        if name == "flat2shards":
            fs_command.add_argument(
                "--shard-size",
                type=float,
                default=1.0,
                help="Largest size of a shard (GB)",
            )
        else:
            fs_command.add_argument(
                "--annotations",
                required=True,
                help="Version of the annotations (e.g., v0)",
            )

        inject_platform_args(fs_command)
        # none of the conversions needs a GPU
        fs_command.set_defaults(platform_device="cpu")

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
        case "fs":
            if args.fs_command is None:
                parser.parse_args(["fs", "--help"])

            from ddpw import Platform, Wrapper

            from strider import fs

            platform = Platform.from_args(args)
            platform.name = f"strider-{args.fs_command}"
            # the ranks only share the work out; they never communicate
            platform.ipc_groups = None
            # on SLURM, a rank is a task with CPUs and no GPU
            platform.slurm_additional_parameters = {"gpus_per_node": 0}

            wrapper = Wrapper(platform)

            match args.fs_command:
                case "flat2shards":
                    wrapper.start(
                        fs.flat2shards, args.src, args.dst, args.shard_size
                    )
                case "flat2opengait":
                    wrapper.start(
                        fs.flat2opengait, args.src, args.dst, args.annotations
                    )
                case "shards2opengait":
                    wrapper.start(
                        fs.shards2opengait,
                        args.src,
                        args.dst,
                        args.annotations,
                    )
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
