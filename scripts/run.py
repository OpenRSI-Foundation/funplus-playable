"""Run the shared baseline and the requested number of Playbook revisions."""
import argparse
from fcntl import flock, LOCK_EX, LOCK_NB
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import prepare_data
from src.experiment import baseline, run_arm
from src.provider import FUNPLUS_KEY_ENV, FunPlusBackend
from src.budget import Budget
from src.protocol import load_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path(os.getenv("WORK", "~/private-playable")))
    parser.add_argument("--dev-set", choices=("clean", "all", "both"), default="both")
    parser.add_argument("--revisions", type=int, default=10, help="Revisions after v00. Zero runs only v00.")
    parser.add_argument("--snapshot", type=Path, help="Use a local Hub snapshot for first preparation")
    parser.add_argument("--budget-usd", default="600", help="Cumulative workspace admission limit in USD")
    parser.add_argument("--max-requests", type=int, default=15000, help="Cumulative attempts including retries")
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"), default="medium")
    parser.add_argument("--with-test", action="store_true", help="Include private Test on an authorized judge")
    args = parser.parse_args()
    if args.revisions < 0:
        parser.error("--revisions cannot be negative")
    if not os.getenv(FUNPLUS_KEY_ENV):
        parser.error(f"Set {FUNPLUS_KEY_ENV} in the remote job environment")
    os.umask(0o077)
    root = args.work_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    data = root / "data"
    with (root / ".run.lock").open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            parser.error("This workspace already has a running job")
        FunPlusBackend.budget = Budget(root / "api-budget.json", args.budget_usd, args.max_requests)
        if not data.exists():
            try:
                prepare_data(data, args.snapshot, with_test=args.with_test)
            except (RuntimeError, ValueError) as exc:
                parser.error(str(exc))
        elif not (data / "split.json").is_file():
            parser.error("Incomplete preparation. Select a fresh workspace.")
        has_test = "test" in load_json(data / "split.json")["counts"]
        if args.with_test != has_test:
            parser.error("Test mode and workspace differ. Use --with-test for full data or a fresh work directory.")
        shared = baseline(data, root / "baseline", effort=args.effort)
        if not args.revisions:
            return
        splits = ("clean", "all") if args.dev_set == "both" else (args.dev_set,)
        for split in splits:
            run_arm(data, shared, root / split, {"clean": "gap10", "all": "full"}[split],
                    revisions=args.revisions, joint_review=True, sheet_layout="video")


if __name__ == "__main__":
    main()
