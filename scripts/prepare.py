"""Check dataset access or verify and prepare the dataset."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import DATASET, prepare_data, snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--snapshot", type=Path, help="Local dataset directory containing the CSV files, SHA256SUMS and clips/")
    group.add_argument("--check-access", action="store_true", help="Check Hub access without downloading clips")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.check_access:
            print(f"Access verified for {DATASET} at {snapshot(check_only=True)}")
            return
        target = args.output or Path(os.environ.get("WORK", "~/private-playable")).expanduser() / "data"
        prepare_data(target.resolve(), args.snapshot)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
