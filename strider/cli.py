#!/usr/bin/env python3

_FS = {
    "flat2shards": "Shard the flat structure for distribution",
    "flat2opengait": "Restructure the flat structure into the OpenGait format",
    "shards2opengait": "Restructure the shards into the OpenGait format",
}


def __cells(text: str) -> tuple[str, tuple[int, int]]:
    r"""Returns the plot and its rows and columns of cells, from
    ``NAME=MxN`` (`e.g.`, ``distance=1x4``).

    :raises ArgumentTypeError: Raises an error if ``text`` is not of that
        form or names no plot.
    """

    from argparse import ArgumentTypeError
    from re import fullmatch

    from strider.stats import PLOTS

    found = fullmatch(r"([a-z0-9-]+)=([1-9][0-9]*)x([1-9][0-9]*)", text)

    if found is None:
        raise ArgumentTypeError(
            f"{text!r} is not NAME=MxN (rows by columns, e.g., distance=1x4)."
        )
    if found[1] not in PLOTS:
        raise ArgumentTypeError(
            f"{found[1]!r} is no plot; the plots are {', '.join(PLOTS)}."
        )

    return found[1], (int(found[2]), int(found[3]))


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

    from strider.stats import PLOTS

    stats_parser = commands_parser.add_parser(
        "stats", description="Plot the statistics of the dataset"
    )
    stats_parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Root of the flat structure or of the shards",
    )
    stats_parser.add_argument(
        "--output",
        type=Path,
        default=Path(".output/graphics/stats"),
        help="Where the plots go (default: .output/graphics/stats)",
    )
    stats_parser.add_argument(
        "--annotations",
        help="Version of the annotations (default: the latest)",
    )
    stats_parser.add_argument(
        "--plots",
        nargs="+",
        choices=list(PLOTS),
        metavar="NAME",
        help=f"Plots to draw (default: all): {', '.join(PLOTS)}",
    )
    stats_parser.add_argument(
        "--cells",
        nargs="+",
        type=__cells,
        default=[],
        metavar="NAME=MxN",
        help="Rows by columns of cells of a plot (e.g., distance=1x4)",
    )
    stats_parser.add_argument(
        "--format",
        choices=["pdf", "png", "jpeg"],
        default="pdf",
        help="Format of the plots (default: pdf)",
    )
    stats_parser.add_argument(
        "--refresh",
        action="store_true",
        help="Read the headers of the videos again rather than reuse "
        "stats.csv",
    )

    train_parser = commands_parser.add_parser(
        "train", description="Train the OpenGait models on the dataset"
    )
    train_parser.add_argument(
        "--list", action="store_true", help="List the models and exit"
    )
    train_parser.add_argument(
        "--model",
        metavar="NAME",
        help="Model to train: a file NAME.yaml of --configs (see --list)",
    )
    train_parser.add_argument(
        "--configs",
        type=Path,
        default=Path("configs"),
        help="Directory of the model configs (default: configs)",
    )
    train_parser.add_argument(
        "--dataset", type=Path, help="Root of the OpenGait format"
    )
    train_parser.add_argument(
        "--source",
        type=Path,
        help="Root of the flat structure (for protocols.yaml and the "
        "silhouettes on the canvas)",
    )
    train_parser.add_argument(
        "--output",
        type=Path,
        default=Path(".output/misc/models"),
        help="Where the models go (default: .output/misc/models)",
    )
    train_parser.add_argument(
        "--derived",
        type=Path,
        default=Path(".output/misc/models/derived"),
        help="Where the derived stores go (default: "
        ".output/misc/models/derived)",
    )
    train_parser.add_argument(
        "--weights",
        type=Path,
        default=Path(".input/weights/strider/gait"),
        help="Directory of the pretrained weights (default: "
        ".input/weights/strider/gait)",
    )
    train_parser.add_argument(
        "--prepare",
        action="store_true",
        help="Write the derived store of the model and exit",
    )
    train_parser.add_argument(
        "--iterations",
        type=int,
        help="Iterations of each stage in place of the model's (for trials)",
    )
    train_parser.add_argument(
        "--save-every",
        type=int,
        help="Iterations between checkpoints (default: about a tenth of the "
        "run)",
    )
    train_parser.add_argument(
        "--min-frames",
        type=int,
        default=15,
        help="Leave out segments shorter than this (default: 15)",
    )
    train_parser.add_argument(
        "--subjects",
        type=int,
        help="Only the first this many training subjects (for trials)",
    )
    train_parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Loader workers per GPU (default: 2)",
    )
    inject_platform_args(train_parser)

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
        case "stats":
            from strider.stats import stats

            stats(
                args.dataset,
                args.output,
                args.annotations,
                args.plots,
                dict(args.cells),
                args.format,
                args.refresh,
            )
        case "train":
            if args.list:
                from strider.train.models import describe

                print(describe(args.configs))
                return

            for flag in ("model", "dataset", "source"):
                if getattr(args, flag) is None:
                    parser.error(f"strider train needs --{flag}.")

            from ddpw import Platform, Wrapper

            from strider import train

            platform = Platform.from_args(args)
            platform.name = f"strider-train-{args.model}"
            try:
                store = train.model(args.model, args.configs).get("store")
            except ValueError as error:
                parser.error(str(error))

            if args.prepare and store is None:
                print(f"{args.model} needs no derived store.")
                return

            if args.prepare:
                platform.name = f"strider-prepare-{store}"
                # the ranks only share the work out; they never communicate
                platform.ipc_groups = None
                if store != "denoise":
                    # on SLURM, a rank is a task with CPUs and no GPU
                    platform.slurm_additional_parameters = {"gpus_per_node": 0}
            else:
                # collectives on GPU tensors, also on one GPU
                platform.backend = "nccl"

            target = train.prepare if args.prepare else train.train
            options = (
                {}
                if args.prepare
                else {
                    "output": args.output,
                    "iterations": args.iterations,
                    "every": args.save_every,
                    "workers": args.workers,
                }
            )

            Wrapper(platform).start(
                target,
                args.model,
                args.dataset,
                args.source,
                derived=args.derived,
                weights=args.weights,
                configs=args.configs,
                min_frames=args.min_frames,
                subjects=args.subjects,
                **options,
            )
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
