"""Normalize pair accuracy using a frozen, pair-level noise estimate."""
import json
from math import log1p, sqrt
from pathlib import Path

SPEC = json.loads((Path(__file__).resolve().parents[1] / "task/score_spec.json").read_text())


def metrics(correct, total):
    reference = SPEC["baseline_correct_by_size"].get(str(total))
    if reference is None or not 0 < reference < total or not 0 <= correct <= total:
        raise ValueError("Invalid score counts or missing calibration")
    zero, end = SPEC["zero"], SPEC["endpoint"]
    if (zero, end, SPEC["scale"]) != (0.5, 1.0, "identity"):
        raise ValueError("Invalid pair accuracy anchors")
    p = reference / total
    floor = sqrt(p * (1 - p) / total)
    accuracy = correct / total
    # log((g0 + floor) / (gap + floor)), written for stability near chance.
    reward = log1p((accuracy - zero) / (end - accuracy + floor)) / log1p((end - zero) / floor)
    return {"accuracy": accuracy, "correct": correct, "reward": min(1., max(0., reward)),
            "reward_version": SPEC["version"], "noise_floor": floor,
            "random_expectation": 0.5, "chance_reward": 0.0}


def reviewed_metrics(correct, total, audit, candidate_sha256):
    """Apply each confirmed rule once to the fresh normalized score, never accuracy."""
    if audit["candidate_sha256"] != candidate_sha256:
        raise ValueError("Review and prediction Playbooks differ")
    base = metrics(correct, total)
    count = len(audit["confirmed"])
    policy = SPEC["audit"]
    penalty = min(policy["cap"], count * policy["per_rule"])
    return {**base, "base_reward": base["reward"], "reward": max(0., base["reward"] - penalty),
            "audit_version": policy["version"], "audit_policy_sha256": audit["policy_sha256"],
            "confirmed_violations": count, "penalty": penalty}
