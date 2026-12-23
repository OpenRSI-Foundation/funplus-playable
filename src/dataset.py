"""Prepare development files from the Hugging Face dataset."""
import csv
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError
from huggingface_hub.utils import get_stored_tokens

from .protocol import SCHEMA_VERSION, atomic_json, load_json, load_manifest, safe_video_path, sha256_json

DATASET = "OpenRSI-Foundation/funplus-playable"
# Verify the split files and video checksums against the published dataset.
DIGESTS = {
    "dev.csv": "dfac3b3ac15ffdd1d0fba667874c6c5a613e9a8e129978a9f30110741a8ff8f5",
    "SHA256SUMS": "81606fd2fccdbf66e9af34c5963fc263c70beaee5ecdad0bb68cb03ce5a470e3",
}
# Previously prepared full snapshots remain usable offline.
FULL_DIGESTS = {
    "dev.csv": DIGESTS["dev.csv"],
    "test.csv": "9b233a425a291ca9396f0e299e7d265b12ed5ae68e8784184ea2522b3eca7bed",
    "SHA256SUMS": "b743786521a122a7fc5d7aed1f7ab83e70e99927344e5a85f20c373d12bf81b5",
}


TEST_DATASET = DATASET + "-test"
TEST_DIGESTS = {
    "test.csv": FULL_DIGESTS["test.csv"],
    "SHA256SUMS": "f0b76fbbca66afb9d8db1659431a90d73aa946b736ee728a10dec7f7cd9239a6",
    "clips.zip": "55816ad290ee2c1dad5522edb46aba6ddf1b212b38324b1111a8f42703e46629",
}


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Dataset checksum mismatch. Download the dataset version that matches this code.")


def describe(path, relative):
    output = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames,duration", "-of", "json", str(path)
    ], timeout=30)
    stream, = json.loads(output)["streams"]
    fps = Fraction(stream["avg_frame_rate"])
    return dict(video=relative, candidate_id=path.stem, width=stream["width"],
                height=stream["height"], frame_count=int(stream["nb_frames"]),
                duration_ms=round(Decimal(stream["duration"]) * 1000),
                fps_num=fps.numerator, fps_den=fps.denominator)


def prepare(source, root):
    full = (source / "test.csv").is_file()
    digests = FULL_DIGESTS if full else DIGESTS
    for name, digest in digests.items():
        verify(source / name, digest)
    hashes = {name: digest for digest, name in
              (line.split() for line in (source / "SHA256SUMS").read_text().splitlines())}
    if len(hashes) != (302 if full else 263):
        raise ValueError("Incomplete clip inventory")
    clips, seen, counts = {}, set(), {}
    splits = {"dev": 374}
    if full:
        splits["test"] = 100
    for scope, count in splits.items():
        target = root / scope
        groups, answers, stats = [], {}, {}
        with (source / f"{scope}.csv").open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                key, winner = row["pair_id"], row["winner"]
                if key in seen or winner not in ("C1", "C2"):
                    raise ValueError("Invalid pair or winner")
                seen.add(key)
                pair = []
                for side in ("C1", "C2"):
                    name = row[side]
                    if name not in hashes:
                        raise ValueError("Unknown clip")
                    dest = safe_video_path(target, name, check_exists=False)
                    if not dest.exists():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        # Hub snapshots may link to a shared cache. Never modify that cache.
                        shutil.copyfile(source / name, dest)
                        verify(dest, hashes[name])
                    if name not in clips:
                        clips[name] = describe(dest, name)
                    pair.append(clips[name])
                groups.append({"group_id": key, "candidates": pair})
                answers[key] = {"winners": [pair[int(winner == "C2")]["candidate_id"]]}
                if scope == "dev":
                    gap = Decimal(row["absolute_gap_pp"])
                    if (gap >= 10) != (row["clean"] == "1"):
                        raise ValueError("Clean membership mismatch")
                    stats[key] = {"absolute_gap_pp": str(gap), "clean": row["clean"] == "1"}
        if len(groups) != count or (scope == "dev" and sum(s["clean"] for s in stats.values()) != 209):
            raise ValueError("Unexpected split size")
        manifest = {"schema_version": SCHEMA_VERSION, "candidate_order": "fixed", "groups": groups}
        atomic_json(target / "manifest.json", manifest)
        load_manifest(target / "manifest.json")
        atomic_json(target / "answers.json", {"schema_version": SCHEMA_VERSION, "groups": answers})
        if scope == "dev":
            atomic_json(target / "pair_statistics.json", {"groups": stats})
        counts[scope] = {"pairs": count, "manifest_sha256": sha256_json(manifest)}
    if clips.keys() != hashes.keys():
        raise ValueError("Clip inventory does not match the pairs")
    atomic_json(root / "split.json", {"counts": counts, "dataset": DATASET, "digests": digests})


def dev_subset(source, target):
    manifest = load_json(source / "manifest.json")
    stats = load_json(source / "pair_statistics.json")
    answers = load_json(source / "answers.json")
    keep = {key for key, row in stats["groups"].items()
            if row["clean"]}
    groups = [group for group in manifest["groups"] if group["group_id"] in keep]
    if len(groups) != 209:
        raise ValueError(f"Expected 209 retained Dev pairs, got {len(groups)}")
    for group in groups:
        for candidate in group["candidates"]:
            video = candidate["video"]
            path = target / video
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                os.link(source / video, path)
    atomic_json(target / "manifest.json", {**manifest, "groups": groups})
    for name, doc in (("answers", answers), ("pair_statistics", stats)):
        atomic_json(target / f"{name}.json", {**doc, "groups": {
            key: doc["groups"][key] for key in keep}})



def hub_token():
    """Honor explicit job credentials, then the project token, then anonymous access."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    return get_stored_tokens().get("funplus-playable") or False


def private_snapshot(*, check_only=False, cache_dir=None):
    token = os.getenv("HF_TEST_TOKEN") or os.getenv("HF_TOKEN") or True
    try:
        info = HfApi(token=token).dataset_info(TEST_DATASET)
        if not info.private:
            raise RuntimeError("The judge dataset must be private")
        if check_only:
            return info.sha
        return Path(snapshot_download(repo_id=TEST_DATASET, repo_type="dataset", token=token,
                                      revision=info.sha, cache_dir=cache_dir, allow_patterns=list(TEST_DIGESTS)))
    except (HfHubHTTPError, LocalTokenNotFoundError):
        raise RuntimeError("Private Test access required. Set HF_TEST_TOKEN on the judge.") from None


def join_snapshots(dev, test, target):
    """Build the original verified layout inside a temporary judge directory."""
    for source, files in ((dev, DIGESTS), (test, TEST_DIGESTS)):
        for name, digest in files.items():
            verify(source / name, digest)
    target.mkdir()
    shutil.copyfile(dev / "dev.csv", target / "dev.csv")
    shutil.copyfile(test / "test.csv", target / "test.csv")
    lines = set((dev / "SHA256SUMS").read_bytes().splitlines(True))
    test_lines = (test / "SHA256SUMS").read_bytes().splitlines(True)
    lines.update(test_lines)
    (target / "SHA256SUMS").write_bytes(b"".join(sorted(lines, key=lambda line: line.split()[1])))
    verify(target / "SHA256SUMS", FULL_DIGESTS["SHA256SUMS"])
    names = {line.split()[1].decode() for line in test_lines}
    with ZipFile(test / "clips.zip") as archive:
        if sorted(archive.namelist()) != sorted(names):
            raise ValueError("Unexpected Test archive inventory")
        for line in lines:
            name = line.split()[1].decode()
            dest = safe_video_path(target, name, check_exists=False)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if name in names:
                with archive.open(name) as src, dest.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            else:
                shutil.copyfile(dev / name, dest)
    return target


def snapshot(*, check_only=False):
    try:
        token = hub_token()
        info = HfApi(token=token).dataset_info(DATASET, files_metadata=True)
        if check_only:
            return info.sha
        return Path(snapshot_download(repo_id=DATASET, repo_type="dataset", token=token,
                                      revision=info.sha, allow_patterns=[*DIGESTS, "clips/*.mp4"]))
    except (HfHubHTTPError, LocalTokenNotFoundError) as exc:
        code = getattr(getattr(exc, "response", None), "status_code", None)
        if code not in (None, 401, 403, 404):
            raise
        raise RuntimeError(
            f"Cannot read dataset {DATASET} ({code or 'Hub error'}). "
            "Check the dataset URL and any configured credentials, or use --snapshot."
        ) from None


def prepare_data(output, source=None, *, with_test=False):
    if output.exists():
        raise ValueError("Choose a new output directory")
    source = source or snapshot()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        root = Path(staging) / "prepared"
        if with_test and not (source / "test.csv").exists():
            test = private_snapshot(cache_dir=str(Path(staging) / "judge-cache"))
            source = join_snapshots(source, test, Path(staging) / "full")
        prepare(source, root)
        root.rename(output)
