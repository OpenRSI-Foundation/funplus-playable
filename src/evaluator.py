"""Evaluate one immutable Playbook on a single split."""
from decimal import Decimal
import time

from PIL import Image, ImageOps
from .video import VideoObserver
from .predictor import run_predictions
from .protocol import (FUNPLUS_OBSERVATION_MODE, FUNPLUS_PROTOCOLS, FUNPLUS_SCENE_MODE,
                       InfrastructureError, atomic_json, load_json, load_manifest,
                       retryable_provider_error, safe_video_path, score_predictions,
                       sha256_json, strict_json)
from .provider import FUNPLUS_MODEL, make_profile, validate_profile
from .upstream.frames import auto_fps, extract_scene_or_uniform

class SceneObserver(VideoObserver):
    """Run /watch's balanced sampler, bounded to the experiment frame budget."""

    def fixed_overview(self, alias, max_frames):
        item = self.aliases[alias]
        duration = item["duration_ms"] / 1000
        rate, count = auto_fps(duration, max_frames)
        source = safe_video_path(self.media_root, item["video"])
        directory = self.scratch_root / alias
        try:
            frames, _ = extract_scene_or_uniform(str(source), directory, rate, count,
                                                 max_frames=max_frames, end_seconds=duration, dedup=True)
        except (SystemExit, OSError):
            raise InfrastructureError("observation_failed", stage="observation", dependency="ffmpeg") from None
        results = []
        for index, frame in enumerate(frames):
            with Image.open(frame["path"]) as image:
                view = ImageOps.pad(image.convert("RGB"), (390, 844), method=Image.Resampling.LANCZOS)
            path = directory / f"overview-{index:04d}.png"
            view.save(path, format="PNG")
            path.chmod(0o600)
            stamp = int(frame["timestamp_seconds"] * 1000)
            if 0 <= stamp < item["duration_ms"]:
                results.append({"path": str(path.resolve()), "time_ms": stamp})
        if not results:
            raise InfrastructureError("observation_result_invalid", stage="observation")
        return results


def evaluate(data, candidate, output, mode, scope):
    output.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(data / "manifest.json")
    profile = make_profile(FUNPLUS_MODEL, {scope: sha256_json(manifest)}, "medium")
    profile["protocol_sha256"] = sha256_json(FUNPLUS_PROTOCOLS[mode])
    profile = validate_profile(profile)
    atomic_json(output / "profile.json", profile)
    kwargs = {"observer_factory": SceneObserver} if mode == FUNPLUS_SCENE_MODE else {}
    predictions = run_predictions(candidate, data / "manifest.json", profile_path=output / "profile.json",
                                  dataset_scope=scope, audit_dir=output, checkpoint_dir=output / "pairs",
                                  parallel_dev=True, **kwargs)
    answers = load_json(data / "answers.json")
    result = score_predictions(manifest, answers, predictions,
                               execution_profile_sha256=sha256_json(profile), fixed_config=FUNPLUS_PROTOCOLS[mode])
    atomic_json(output / "predictions.json", predictions)
    atomic_json(output / "score.json", result)
    print(f"{output.name} {scope}: {result['reward']:.2%} ({result['completed']} pairs)", flush=True)
    return manifest, profile, predictions, result


def usage(run):
    result = {}
    for path in sorted([*run.glob("*/playable-events-*.jsonl"), *run.glob("*/research.jsonl")]):
        stage = path.parent.name if path.name != "research.jsonl" else "research"
        item = result.setdefault(stage, {"input_tokens": 0, "output_tokens": 0, "requests": 0,
                                         "requests_with_reported_cost": 0, "gateway_cost_usd": Decimal(0)})
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = strict_json(line)
                if "event" in row and row["event"] != "response_received":
                    continue
                item["requests"] += 1
                for field in ("input_tokens", "output_tokens"):
                    item[field] += row.get("usage", row).get(field, 0)
                cost = row.get("provider", {}).get("response_cost_usd")
                if cost is not None:
                    item["requests_with_reported_cost"] += 1
                    item["gateway_cost_usd"] += Decimal(str(cost))
    return {stage: {**item, "gateway_cost_usd": float(item["gateway_cost_usd"])}
            for stage, item in result.items()}


def evaluate_with_resume(data, candidate, folder, scope):
    for attempt in range(4):
        try:
            if not (folder / "score.json").exists():
                return evaluate(data, candidate, folder, FUNPLUS_OBSERVATION_MODE, scope)
            return (load_json(data / "manifest.json"), load_json(folder / "profile.json"),
                    load_json(folder / "predictions.json"), load_json(folder / "score.json"))
        except Exception as error:
            if attempt == 3 or not isinstance(error, InfrastructureError) or not retryable_provider_error(error, native_video=True):
                raise
            print(f"Retrying {folder.name} {scope} from checkpoints after {type(error).__name__}", flush=True)
            time.sleep(60 * (attempt + 1))
