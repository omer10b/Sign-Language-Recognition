"""Command-line entry points for training, evaluation, and the webcam demo."""

import argparse


def main(argv=None):
    parser = argparse.ArgumentParser(prog="hermes", description="HERMES sign-language recognition.")
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("train", help="Train the classifier, fine-tune it, and save the outputs.")
    commands.add_parser("evaluate", help="Score the saved head checkpoint on the test split.")
    commands.add_parser(
        "webcam", help="Recognize signs from the webcam using the saved checkpoint."
    )
    commands.add_parser("graphs", help="Display the training and evaluation plots already on disk.")
    args = parser.parse_args(argv)

    if args.mode == "graphs":
        from .reports import graphs

        graphs()
        return

    if args.mode == "train":
        from .training import train as run
    elif args.mode == "evaluate":
        from .evaluation import evaluate as run
    else:
        from .webcam import webcam as run

    from .runtime import configure_runtime

    try:
        configure_runtime()
        run()
    except FileNotFoundError as error:
        parser.exit(1, f"HERMES: {error}\n")
