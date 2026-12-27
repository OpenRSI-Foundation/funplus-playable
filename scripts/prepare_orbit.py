"""Assemble the Orbit task outside the checkout. Public Dev only by default."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import sys
import tempfile
import tomllib

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import DATASET, DIGESTS, join_snapshots, private_snapshot, verify


def copy(source, target, name):
    dest = target / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / name, dest)
    return dest


def stage_dev(source, target):
    for name, digest in DIGESTS.items():
        verify(copy(source, target, name), digest)
    copy(source, target, "LICENSE")
    for line in (target / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        verify(copy(source, target, name), digest)


def stage_test(dev, package, private):
    # Join and validate the original snapshots with the standalone loader.
    with tempfile.TemporaryDirectory(dir=package.parent) as tmp:
        full = join_snapshots(dev, private, Path(tmp) / "full")
        with (full / "test.csv").open(newline="") as stream:
            clips = {row[key] for row in csv.DictReader(stream) for key in ("C1", "C2")}
        hashes = {name: digest for digest, name in
                  (line.split() for line in (full / "SHA256SUMS").read_text().splitlines())}
        for stage in ("validation", "tests"):
            target = package / stage / "assets/heldout"
            for name in ("test.csv", "SHA256SUMS"):
                copy(full, target, name)
            for name in clips:
                verify(copy(full, target, name), hashes[name])


def assemble(output, snapshot=None, with_test=False):
    output = output.expanduser().resolve()
    if output.is_relative_to(ROOT) or output.exists():
        raise ValueError("Choose a new output directory outside the repository")
    template = ROOT / "orbit"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        package = Path(tmp) / "task"
        # Never copy arbitrary local files, caches or a previously staged asset tree.
        for name in ("task.toml", "instruction.md", "solution/solve.sh",
                     "environment/Dockerfile", "environment/baseline-dev.csv",
                     "environment/common.py", "environment/grade.py", "environment/review.py",
                     "environment/setup/setup.py", "environment/setup/setup.sh",
                     "tests/test.sh", "tests/verify.py", "validation/test.sh", "validation/verify.py",
                     *(f"calibration/{case}/solve.sh" for case in ("missing", "blank", "oversize", "executable"))):
            (package / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(template / name, package / name)

        env = package / "environment"
        for name in ("src/LICENSE.claude-video", "src/upstream/LICENSE",
                     "task/playbook.md", "task/instruction.md", "task/score_spec.json"):
            copy(ROOT, env, name)
        for folder in ("src", "src/upstream"):
            for module in (ROOT / folder).glob("*.py"):
                if module.name != "experiment.py":
                    copy(ROOT, env, module.relative_to(ROOT))
        if snapshot is None:
            meta = tomllib.loads((package / "task.toml").read_text())["metadata"]
            repo, commit = meta["dev_snapshot"].split("@")
            if repo != DATASET:
                raise ValueError("Unexpected Dev repository")
            snapshot = Path(snapshot_download(repo_id=repo, repo_type="dataset", revision=commit,
                                             token=False, allow_patterns=[*DIGESTS, "LICENSE", "clips/*.mp4"]))
        dev = env / "assets/dev"
        stage_dev(snapshot, dev)
        if with_test:
            stage_test(dev, package, private_snapshot(cache_dir=str(Path(tmp) / "judge-cache")))
        package.chmod(0o700)
        package.rename(output)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--snapshot", type=Path, help="Existing raw public Dev snapshot including LICENSE")
    parser.add_argument("--with-test", action="store_true", help="Stage restricted files on an authorized judge")
    args = parser.parse_args()
    assemble(args.output, args.snapshot, args.with_test)
    print("Prepared", args.output, "(restricted)" if args.with_test else "(public calibration only)")
