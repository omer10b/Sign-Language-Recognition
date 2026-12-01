"""Parse HERMES commands and report errors at the application boundary."""

import argparse
import logging
from pathlib import Path

from .config import DATASET_PATH, OUTPUT_DIRECTORY

logger = logging.getLogger(__name__)


def positive_integer(value):
    """Parse a positive count supplied to a command."""
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return count


def main(argv=None):
    """Run a command and return an exit status for either entry point."""
    parser = argparse.ArgumentParser(prog="hermes", description="HERMES sign-language recognition.")
    parser.add_argument(
        "--data-dir", type=Path, default=DATASET_PATH, help="Directory containing class folders."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIRECTORY,
        help="Directory for artifacts and reports.",
    )
    parser.add_argument("--verbose", action="store_true", help="Show debug logs and error details.")
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("train", help="Train the classifier, fine-tune it, and save the outputs.")
    evaluate = commands.add_parser(
        "evaluate", help="Score a checkpoint against the held-out split."
    )
    commands.add_parser(
        "webcam", help="Recognize signs from the webcam using the saved checkpoint."
    )
    commands.add_parser("graphs", help="Display the training and evaluation plots already on disk.")
    commands.add_parser(
        "baseline", help="Calculate the class-frequency baseline from the manifest."
    )
    benchmark = commands.add_parser(
        "benchmark", help="Measure classifier latency on a fixed input."
    )
    benchmark.add_argument("--runs", type=positive_integer, default=20)
    benchmark.add_argument("--warmup", type=positive_integer, default=5)
    for command in (evaluate, benchmark):
        command.add_argument(
            "--checkpoint", type=Path, help="Override the default head checkpoint."
        )

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if args.verbose:
        logging.getLogger("matplotlib").setLevel(logging.INFO)
        logging.getLogger("h5py").setLevel(logging.INFO)

    try:
        run_command(args)
    except KeyboardInterrupt:
        logger.info("Interrupted by the user.")
        return 130
    except Exception as error:
        logger.error("%s", error, exc_info=args.verbose)
        return 1
    return 0


def run_command(args):
    """Load dependencies only for the selected command."""
    if args.mode == "graphs":
        from .reports import graphs

        graphs(output_dir=args.output_dir)
        return
    if args.mode == "baseline":
        from .evaluation import baseline

        baseline(output_dir=args.output_dir)
        return

    from .runtime import configure_runtime

    configure_runtime()
    if args.mode == "train":
        from .training import train

        train(dataset_path=args.data_dir, output_dir=args.output_dir)
    elif args.mode == "evaluate":
        from .evaluation import evaluate

        evaluate(dataset_path=args.data_dir, output_dir=args.output_dir, checkpoint=args.checkpoint)
    elif args.mode == "benchmark":
        from .benchmark import benchmark

        benchmark(
            output_dir=args.output_dir,
            checkpoint=args.checkpoint,
            runs=args.runs,
            warmup=args.warmup,
        )
    else:
        from .webcam import webcam

        webcam(output_dir=args.output_dir)
