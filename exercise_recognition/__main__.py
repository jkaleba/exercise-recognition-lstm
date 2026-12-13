import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Exercise recognition from YOLO pose sequences")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "train", "evaluate", "demo"):
        command = commands.add_parser(name)
        command.add_argument("--data-dir", type=Path, default=Path("outputs/data"))
        if name in ("prepare", "demo"):
            command.add_argument("--archive", type=Path, default=Path("RB_students_CV_2026.zip"))
        if name != "prepare":
            command.add_argument("--run-dir", type=Path, default=Path("outputs/run"))
            command.add_argument("--threads", type=int, default=2)
            command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        if name in ("evaluate", "demo"):
            command.add_argument("--output-dir", type=Path, default=Path("outputs") / name)
        if name == "train":
            command.add_argument("--epochs", type=int, default=50)
            command.add_argument("--patience", type=int, default=8)
        if name == "prepare":
            command.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.command == "prepare":
        from .data import prepare

        if not 0 <= args.seed < 2 ** 32:
            parser.error("--seed must be an unsigned 32-bit integer")
        prepare(args.archive, args.data_dir, args.seed)
        return

    import torch

    if args.threads < 1:
        parser.error("--threads must be at least 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if args.command == "train":
        from .training import train

        if not 1 <= args.epochs <= 50 or args.patience < 1:
            parser.error("--epochs must be in 1–50 and --patience must be positive")
        train(args.data_dir, args.run_dir, args.epochs, args.patience, args.threads, device)
    else:
        from .evaluation import demo, evaluate

        if args.command == "evaluate":
            evaluate(args.data_dir, args.run_dir, args.output_dir, args.threads, device)
        else:
            demo(args.archive, args.data_dir, args.run_dir, args.output_dir, args.threads, device)


if __name__ == "__main__":
    main()
