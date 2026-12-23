"""Run Dev and hidden Test independently, with Dev-only research feedback."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil

from .audit import audit_candidate
from .dataset import dev_subset
from .evaluator import evaluate_with_resume, usage
from .protocol import atomic_json, build_trials, load_json, sha256_json
from .research import revise
from .scoring import reviewed_metrics


def baseline(data, root, *, effort="medium"):
    """Evaluate the same neutral Playbook once for both arms."""
    folder = root / "v00"
    candidate = folder / "candidate"
    candidate.mkdir(parents=True, exist_ok=True)
    path = candidate / "playbook.md"
    original = (Path(__file__).resolve().parents[1] / "task/playbook.md").read_bytes()
    if path.exists() and path.read_bytes() != original:
        raise ValueError("The saved baseline differs from task/playbook.md")
    if not path.exists():
        path.write_bytes(original)
    audit = audit_candidate(candidate)
    _, _, _, result = evaluate_with_resume(data / "dev", candidate, folder, "dev", effort=effort, audit=audit)
    summary = {"arm": "uniform", "dev": [{"version": "v00", "dev": result["accuracy"]}],
               "dev_reward": result["reward"], "penalty": result["penalty"]}
    if "test" in load_json(data / "split.json")["counts"]:
        result = evaluate_with_resume(data / "test", candidate, root / "hidden-test", "test", effort=effort, audit=audit)[3]
        summary.update(hidden_test=result["accuracy"], hidden_reward=result["reward"], tested_version="v00")
    atomic_json(root / "summary.json", {**summary, "usage": usage(root)})
    return folder


def run_arm(data, baseline, root, arm, *, revisions, joint_review=False, sheet_layout="pair"):
    root.mkdir(parents=True, exist_ok=True)
    dev = data / "dev"
    config = {"arm": arm, "joint_review": joint_review, "layout": sheet_layout,
              "split": sha256_json(load_json(data / "split.json")),
              "baseline": sha256_json(load_json(baseline / "predictions.json"))}
    settings = root / "run-settings.json"
    if settings.exists():
        if load_json(settings) != config:
            raise ValueError("Use a separate output directory for different run settings")
    elif any(root.iterdir()):
        raise ValueError("Choose a new run directory")
    else:
        atomic_json(settings, config)
    if arm == "gap10":
        dev = root / "data-dev"
        dev_subset(data / "dev", dev)
    v00 = root / "v00"
    shutil.copytree(baseline / "candidate", v00 / "candidate", dirs_exist_ok=True)
    manifest = load_json(dev / "manifest.json")
    allowed = {group["group_id"] for group in manifest["groups"]}
    predictions = load_json(baseline / "predictions.json")
    rows = [row for row in predictions["records"] if row["group_id"] in allowed]
    if len(rows) != len(allowed):
        raise ValueError("v00 predictions do not cover this Dev arm")
    predictions["records"] = rows
    answers = load_json(dev / "answers.json")["groups"]
    aliases = {trial["group_id"]: trial["aliases"] for trial in build_trials(manifest)}
    correct = sum(aliases[row["group_id"]][row["choice"]]["candidate_id"]
                  in answers[row["group_id"]]["winners"] for row in rows)
    base_audit = audit_candidate(baseline / "candidate")
    initial = reviewed_metrics(correct, len(rows), base_audit, predictions["candidate_sha256"])
    penalties = {"v00": initial["penalty"]}
    score = initial["accuracy"]
    dev_rewards = {"v00": initial["reward"]}
    full = "test" in load_json(data / "split.json")["counts"]
    dev_scores = {"v00": score}
    profile = load_json(baseline / "profile.json")
    effort = profile["reasoning_effort"]
    profile["datasets"] = {"dev": sha256_json(manifest)}
    with ThreadPoolExecutor(max_workers=1) as hidden:
        tests = {}
        for index in range(revisions):
            parent, current = root / f"v{index:02d}", root / f"v{index+1:02d}"
            path = parent / "revision.json"
            if not path.is_file():
                previous = (parent / "candidate/playbook.md").read_text()
                revision = revise(manifest, dev, predictions, previous, profile,
                                  parent / "research.jsonl", score, joint_review=joint_review,
                                  sheet_layout=sheet_layout)
                atomic_json(path, revision)
            observation = "joint-video-sheets-2fps" if sheet_layout == "video" else "joint-sheets-2fps"
            if joint_review and load_json(path).get("research_observation") != observation:
                raise ValueError("This run directory contains a different research observation policy")
            candidate = current / "candidate"
            candidate.mkdir(parents=True, exist_ok=True)
            playbook = candidate / "playbook.md"
            if not playbook.exists():
                playbook.write_text(load_json(path)["playbook"])
            audit = audit_candidate(candidate)
            if full:
                tests[current.name] = hidden.submit(evaluate_with_resume, data / "test", candidate,
                                                    root / f"hidden-{current.name}", "test", effort=effort, audit=audit)
            manifest, profile, predictions, result = evaluate_with_resume(dev, candidate, current, "dev", effort=effort, audit=audit)
            penalties[current.name] = result["penalty"]
            score = result["accuracy"]
            dev_rewards[current.name] = result["reward"]
            dev_scores[current.name] = score
            atomic_json(root / "dev-progress.json", dev_scores)
        comparison = {"dev": dev_scores, "dev_reward": dev_rewards, "penalty": penalties}
        if full:
            results = {version: future.result()[3] for version, future in tests.items()}
            comparison["hidden_test"] = {v: row["accuracy"] for v, row in results.items()}
            comparison["hidden_reward"] = {v: row["reward"] for v, row in results.items()}
    atomic_json(root / "comparison.json", {**comparison, "usage": usage(root)})
