"""Data-schema-6 paired contract with protocol-7 bounded Codex turns.

Imports perform no I/O. Submitted markdown is inert UTF-8 text. Private IDs,
media paths and exact winners stay outside the testagent message boundary.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile


SCHEMA_VERSION = 6
FIXED_PROTOCOL = {
    "protocol_version": 11,
    "order_seed": 20261017,
    "candidate_max_characters": 24000,
    "candidate_max_bytes": 65536,
    "max_app_server_turns": 12,
    "turn_timeout_seconds": 300,
    "max_response_characters": 16384,
    "max_response_bytes": 65536,
    "max_observation_frames": 30,
    "watch_steps_ms": [125, 250, 500, 1000],
    "max_observation_actions": 8,
    "max_notes": 4,
    "max_note_characters": 2000,
    "infrastructure_retries": 1,
}
# Compatibility name for orchestration, containing no provider/model settings.
FIXED_CONFIG = FIXED_PROTOCOL
FUNPLUS_OBSERVATION_MODE = "watch-skill-uniform-v1"
FIXED_FUNPLUS_PROTOCOL = {
    **FIXED_PROTOCOL,
    "protocol_version": 14,
    "observation_mode": FUNPLUS_OBSERVATION_MODE,
    "overview_fps": 2,
    "max_app_server_turns": 1 + FIXED_PROTOCOL["infrastructure_retries"],
    "max_observation_actions": 0,
    "max_notes": 0,
}
FUNPLUS_SCENE_MODE = "watch-skill-scene-v1"
FUNPLUS_PROTOCOLS = {
    FUNPLUS_OBSERVATION_MODE: FIXED_FUNPLUS_PROTOCOL,
    FUNPLUS_SCENE_MODE: {
        **FIXED_FUNPLUS_PROTOCOL,
        "protocol_version": 15,
        "observation_mode": FUNPLUS_SCENE_MODE,
        "scene_dedup": True,
    },
}
FIXED_NEON_PROTOCOL = {
    "protocol_version": 13,
    "order_seed": FIXED_PROTOCOL["order_seed"],
    "candidate_max_characters": FIXED_PROTOCOL["candidate_max_characters"],
    "candidate_max_bytes": FIXED_PROTOCOL["candidate_max_bytes"],
    "turn_timeout_seconds": FIXED_PROTOCOL["turn_timeout_seconds"],
    "media_input": "two_original_mp4s",
    "video_sampling": "provider_default",
    "response_schema": "candidate_with_optional_timestamped_evidence_v1",
    "hidden_order_check": "canonical_and_swapped",
}
ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
SHA_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
CANDIDATE_FILE = "playbook.md"
DATASET_PAIRS = {"dev": 274, "validation": 374, "test": 100}
MARGIN15_PAIRS = {"dev": 80, "validation": 40, "test": 40}
VIDEO_FIELDS = frozenset({"video", "duration_ms", "width", "height", "frame_count", "fps_num", "fps_den"})


class ProtocolError(ValueError):
    """Only fixed codes are suitable for public output, never exception text."""

    def __init__(self, code, *, filename=None, field=None, stage=None,
                 dependency=None, exception_type=None, retry_exhausted=False,
                 charged_usage=None, http_status=None):
        super().__init__(code)
        self.filename = filename
        self.field = field
        self.stage = stage
        self.dependency = dependency
        self.exception_type = exception_type
        self.retry_exhausted = retry_exhausted
        self.charged_usage = charged_usage
        self.http_status = http_status


class CandidateInvalid(ProtocolError):
    pass


class DatasetInvalid(ProtocolError):
    pass


class PredictionInvalid(ProtocolError):
    pass


class InfrastructureError(ProtocolError):
    pass


def retryable_provider_error(error, *, native_video=False):
    if not isinstance(error, InfrastructureError) or not error.args:
        return False
    code, status = error.args[0], error.http_status
    return (native_video and error.stage == "request"
            and code in {"backend_response_invalid", "observation_result_invalid"}
            or code in {"backend_turn_timeout", "backend_transport_error"}
            or code == "backend_http_error" and type(status) is int
            and (status == 429 or 500 <= status <= 599))


class BudgetExhausted(ProtocolError):
    """A completed turn exceeded a local cap; known usage is required to score."""


SAFE_CODES = set("""
infrastructure_failure fixed_config_mismatch backend_unavailable
backend_request_failed backend_usage_invalid backend_response_invalid backend_http_error backend_transport_error
candidate_changed_during_evaluation candidate_changed_during_selftest
candidate_size_limit candidate_invalid
candidate_requires_playbook_only missing_artifact candidate_directory_unreadable
candidate_text_empty_or_nul utf8_invalid symlink_rejected executable_candidate_rejected
regular_file_required file_too_large file_unreadable json_invalid invalid_schema
unsupported_schema_version group_count_invalid group_id_invalid candidate_count_invalid
candidate_id_invalid candidate_metadata_mismatch video_reused video_path_invalid video_path_escape_or_type
video_path_escape video_file_missing video_file_unreadable video_metadata_invalid
answer_groups_mismatch winner_set_invalid answer_invalid family_mapping_invalid manifest_digest_mismatch
prediction_config_mismatch candidate_digest_invalid incomplete_prediction_set
execution_profile_digest_invalid execution_profile_digest_mismatch
trial_identifier_invalid unknown_or_duplicate_trial prediction_choice_invalid
observation_failed observation_result_invalid observation_media_missing
app_server_turn_budget response_size_budget backend_turn_timeout
malformed_action observation_frame_budget observation_action_budget note_budget
""".split())
SAFE_STAGES = {"runtime", "candidate_validation", "dataset_validation",
               "request", "observation", "prediction", "prediction_validation", "scoring", "output"}
SAFE_TYPES = {"CandidateInvalid", "DatasetInvalid", "PredictionInvalid", "InfrastructureError",
              "BudgetExhausted", "ValueError", "TypeError", "KeyError", "RuntimeError", "OSError",
              "FileNotFoundError", "PermissionError", "TimeoutError", "MemoryError"}

CANDIDATE_DIAGNOSTICS = {
    "candidate_requires_playbook_only": ("files", "Candidate directory must contain exactly playbook.md.", "Remove other files and subdirectories from the submitted candidate directory."),
    "missing_artifact": ("files", "A required candidate markdown file is missing.", "Create the named UTF-8 markdown file before submitting the candidate."),
    "candidate_directory_unreadable": ("directory", "The candidate directory is missing or unreadable.", "Create a readable candidate directory containing playbook.md."),
    "candidate_text_empty_or_nul": ("content", "Candidate markdown must be nonempty and contain no NUL characters.", "Write nonempty UTF-8 text without NUL characters to the named file."),
    "utf8_invalid": ("encoding", "Candidate markdown does not use valid UTF-8 encoding.", "Save the named file as valid UTF-8 text."),
    "candidate_size_limit": ("combined_size", "The Playbook exceeds 24000 Unicode characters or 65536 UTF-8 bytes.", "Shorten playbook.md to satisfy both limits."),
    "symlink_rejected": ("file_type", "Candidate directories and files must not use symbolic links.", "Submit regular local files in a directory whose path has no symbolic link components."),
    "executable_candidate_rejected": ("permissions", "Candidate markdown has executable permission bits.", "Remove executable permission bits from the named file; submitted text is never executed."),
    "regular_file_required": ("file_type", "Candidate artifacts must be regular files.", "Replace the named artifact with a regular UTF-8 markdown file."),
    "file_too_large": ("size_bytes", "playbook.md must contain at most 65536 bytes.", "Reduce the named file to at most 65536 UTF-8 bytes, and satisfy the character and byte limits."),
    "file_unreadable": ("permissions", "A candidate artifact cannot be opened for reading.", "Restore read access to the named regular file and check its parent directory permissions."),
}

RUNTIME_DIAGNOSTICS = {
    "backend_unavailable": ("model_backend", "The selected model backend is unavailable.", "Check the approved provider endpoint, model access, credentials and local network route without changing the frozen model profile."),
    "backend_request_failed": ("model_backend", "A model generation request failed.", "Check provider availability and the approved adapter using synthetic messages, then rerun the complete workload; do not score partial predictions."),
    "backend_response_invalid": ("model_backend", "The model backend returned an unsupported response structure.", "Check the frozen adapter and provider response schema with synthetic messages."),
    "backend_usage_invalid": ("model_backend", "The completed Codex turn lacks valid actual input and output token usage.", "Check turn identity, terminal state and actual usage events with synthetic messages; never score a workload whose usage is unknown."),
    "backend_turn_timeout": ("model_backend", "A model action exceeded its deadline.", f"Check the approved provider adapter with synthetic input and its {FIXED_PROTOCOL['turn_timeout_seconds']}-second action deadline. Do not score interrupted actions with unknown usage."),
    "observation_failed": ("media_adapter", "The trusted observation adapter could not extract a requested frame.", "Check ffmpeg, approved media mounts and decoding with a synthetic clip; restore corrupt media before rerunning the full workload."),
    "observation_result_invalid": ("media_adapter", "The trusted observation adapter returned invalid image metadata.", "Check the adapter result count, requested frame order, absolute private image paths and integer timestamps using a synthetic clip."),
    "observation_media_missing": ("media_adapter", "A rendered observation image is missing or empty.", "Check private scratch permissions, image extraction and file lifetime before the backend reads the image."),
    "fixed_config_mismatch": ("runtime", f"The runtime limits differ from fixed protocol {FIXED_PROTOCOL['protocol_version']}.", "Restore the reviewed FIXED_PROTOCOL and remove caller budget overrides."),
    "candidate_changed_during_evaluation": ("runtime", "Candidate bytes changed during the evaluation.", "Finish writing playbook.md before evaluation and keep it unchanged throughout the workload."),
    "candidate_changed_during_selftest": ("runtime", "Candidate bytes changed during self-test.", "Keep playbook.md unchanged for the entire self-test."),
    "execution_profile_digest_invalid": ("runtime", "The prediction envelope lacks a valid model execution profile digest.", "Bind predictions to the SHA-256 digest of the operator-selected frozen execution profile."),
    "execution_profile_digest_mismatch": ("runtime", "Predictions were produced under a different execution profile.", "Rerun the full workload with the selected frozen model execution profile and its matching digest."),
}


def safe_error(exception, stage="runtime"):
    code = exception.args[0] if isinstance(exception, ProtocolError) and exception.args else None
    code = code if isinstance(code, str) and code in SAFE_CODES else "infrastructure_failure"
    phase = getattr(exception, "stage", None) or stage
    kind = getattr(exception, "exception_type", None) or type(exception).__name__
    result = {"code": code, "stage": phase if phase in SAFE_STAGES else "runtime",
              "exception_type": kind if kind in SAFE_TYPES else "Exception",
              "condition": "The fixed runtime check failed: " + code + ".",
              "repair": "Inspect the approved runtime using synthetic inputs before rerunning the complete workload."}
    if code in RUNTIME_DIAGNOSTICS:
        dependency, condition, repair = RUNTIME_DIAGNOSTICS[code]
        result.update(dependency=dependency, condition=condition, repair=repair)
    elif code.startswith("video_") or code in {"group_count_invalid", "group_id_invalid", "candidate_count_invalid", "candidate_id_invalid", "candidate_metadata_mismatch"}:
        result.update(dependency="media_package", condition="The public workload media contract failed: " + code + ".",
                      repair="Restore the reviewed public manifest and normalized MP4 package; check metadata and path containment without exposing reserved IDs or source paths.")
    if getattr(exception, "retry_exhausted", False) is True:
        result["retry_exhausted"] = True
    http_status = getattr(exception, "http_status", None)
    if type(http_status) is int and 100 <= http_status <= 599:
        result["http_status"] = http_status
    return result


def normalize_runtime_error(exception, stage="runtime", retry_exhausted=False):
    detail = safe_error(exception, stage)
    return InfrastructureError(detail["code"], stage=detail["stage"],
                               exception_type=detail["exception_type"], retry_exhausted=retry_exhausted,
                               charged_usage=getattr(exception, "charged_usage", None),
                               http_status=detail.get("http_status"))


def candidate_error(exception, candidate_dir):
    detail = safe_error(exception, "candidate_validation")
    filename = getattr(exception, "filename", None)
    filename = filename if filename == CANDIDATE_FILE else None
    field, condition, repair = CANDIDATE_DIAGNOSTICS.get(detail["code"],
        (None, "Candidate text does not satisfy the published artifact contract.", "Check the submitted Playbook against the fixed candidate contract."))
    detail.update(filename=filename, field=field, condition=condition, repair=repair)
    detail["path"] = str(Path(candidate_dir).absolute() / filename) if filename else str(Path(candidate_dir).absolute())
    return detail


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_json(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate_json_key")
            result[key] = value
        return result

    def reject_constant(_value):
        raise ValueError("invalid_json_number")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=reject_constant)


def _keys(value, expected, error):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise error("invalid_schema")


def _version(value, error, expected=1):
    if type(value) is not int or value != expected:
        raise error("unsupported_schema_version")


def _safe_absolute(path, error):
    absolute = Path(os.path.abspath(path))
    for component in (absolute, *absolute.parents):
        if component.is_symlink():
            raise error("symlink_rejected")
    return absolute


def read_regular(path, limit, error=DatasetInvalid, reject_executable=False):
    try:
        path = _safe_absolute(path, error)
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as handle:
            metadata = os.fstat(handle.fileno())
            if not stat.S_ISREG(metadata.st_mode):
                raise error("regular_file_required")
            if reject_executable and metadata.st_mode & 0o111:
                raise error("executable_candidate_rejected")
            if metadata.st_size > limit:
                raise error("file_too_large")
            content = handle.read(limit + 1)
            if len(content) > limit:
                raise error("file_too_large")
            return content
    except (OSError, ValueError) as exception:
        if isinstance(exception, ProtocolError):
            if isinstance(exception, CandidateInvalid) and Path(path).name == CANDIDATE_FILE:
                exception.filename = Path(path).name
            raise
        raise error("file_unreadable", filename=Path(path).name if error is CandidateInvalid else None) from None


def load_json(path, error=DatasetInvalid, limit=4 * 1024 * 1024):
    try:
        return strict_json(read_regular(path, limit, error).decode("utf-8"))
    except ProtocolError:
        raise
    except (UnicodeError, ValueError, RecursionError):
        raise error("json_invalid") from None


def load_candidate(candidate_dir):
    """Bind the exact bytes of the candidate Playbook."""
    root = _safe_absolute(candidate_dir, CandidateInvalid)
    try:
        if not root.is_dir():
            raise CandidateInvalid("candidate_directory_unreadable")
        names = {entry.name for entry in root.iterdir()}
    except OSError:
        raise CandidateInvalid("candidate_directory_unreadable") from None
    if CANDIDATE_FILE not in names:
        raise CandidateInvalid("missing_artifact", filename=CANDIDATE_FILE)
    if names != {CANDIDATE_FILE}:
        raise CandidateInvalid("candidate_requires_playbook_only")
    raw = read_regular(root / CANDIDATE_FILE, 65536, CandidateInvalid, reject_executable=True)
    try:
        text = raw.decode("utf-8")
    except UnicodeError:
        raise CandidateInvalid("utf8_invalid", filename=CANDIDATE_FILE) from None
    digest = hashlib.sha256(raw).hexdigest()
    combined = hashlib.sha256(
        CANDIDATE_FILE.encode("ascii") + b"\0" + len(raw).to_bytes(8, "big") + raw
    ).hexdigest()
    candidate = {"instruction_text": text,
                 "sha256": {CANDIDATE_FILE: digest, "combined": combined}}
    enforce_candidate_size(candidate)
    return candidate


def enforce_candidate_size(candidate):
    """Check exact local characters and UTF-8 bytes."""
    text = candidate.get("instruction_text") if isinstance(candidate, dict) else None
    if not isinstance(text, str) or not text.strip() or "\x00" in text:
        raise CandidateInvalid("candidate_text_empty_or_nul")
    try:
        size = {"characters": len(text), "bytes": len(text.encode("utf-8", errors="strict"))}
    except UnicodeError:
        raise CandidateInvalid("utf8_invalid") from None
    if (size["characters"] > FIXED_PROTOCOL["candidate_max_characters"]
            or size["bytes"] > FIXED_PROTOCOL["candidate_max_bytes"]):
        raise CandidateInvalid("candidate_size_limit")
    return size


def validate_config(config=None, *, expected=FIXED_PROTOCOL):
    config = expected if config is None else config
    try:
        valid = canonical_json(config) == canonical_json(expected)
    except (ValueError, TypeError):
        valid = False
    if not valid:
        raise InfrastructureError("fixed_config_mismatch")
    return dict(expected)


def safe_video_path(root, relative, check_exists=True):
    if not isinstance(relative, str) or not relative or "\\" in relative or "\x00" in relative:
        raise DatasetInvalid("video_path_invalid")
    path = PurePosixPath(relative)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in relative.split("/")) or path.suffix.lower() != ".mp4":
        raise DatasetInvalid("video_path_escape_or_type")
    root = _safe_absolute(root, DatasetInvalid)
    result = _safe_absolute(root.joinpath(*path.parts), DatasetInvalid)
    if not result.is_relative_to(root):
        raise DatasetInvalid("video_path_escape")
    if check_exists:
        try:
            metadata = result.stat()
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size == 0:
                raise DatasetInvalid("video_file_missing")
        except FileNotFoundError:
            raise DatasetInvalid("video_file_missing") from None
        except OSError:
            raise DatasetInvalid("video_file_unreadable") from None
    return result


def validate_manifest(manifest):
    fields = {"schema_version", "groups"}
    if isinstance(manifest, dict) and manifest.get("candidate_order") == "fixed":
        fields.add("candidate_order")
    _keys(manifest, fields, DatasetInvalid)
    _version(manifest["schema_version"], DatasetInvalid, SCHEMA_VERSION)
    groups = manifest["groups"]
    if not isinstance(groups, list) or not 1 <= len(groups) <= 10000:
        raise DatasetInvalid("group_count_invalid")
    group_ids, candidate_metadata, video_candidates = set(), {}, {}
    for group in groups:
        _keys(group, {"group_id", "candidates"}, DatasetInvalid)
        group_id = group["group_id"]
        if not isinstance(group_id, str) or not ID_PATTERN.fullmatch(group_id) or group_id in group_ids:
            raise DatasetInvalid("group_id_invalid")
        group_ids.add(group_id)
        candidates = group["candidates"]
        if not isinstance(candidates, list) or len(candidates) != 2:
            raise DatasetInvalid("candidate_count_invalid")
        pair_ids = set()
        for candidate in candidates:
            _keys(candidate, {"candidate_id", *VIDEO_FIELDS}, DatasetInvalid)
            candidate_id = candidate["candidate_id"]
            if not isinstance(candidate_id, str) or not ID_PATTERN.fullmatch(candidate_id) or candidate_id in pair_ids:
                raise DatasetInvalid("candidate_id_invalid")
            pair_ids.add(candidate_id)
            if candidate_id in candidate_metadata and candidate_metadata[candidate_id] != candidate:
                raise DatasetInvalid("candidate_metadata_mismatch")
            if any(type(candidate[key]) is not int or candidate[key] <= 0
                   for key in VIDEO_FIELDS - {"video"}):
                raise DatasetInvalid("video_metadata_invalid")
            if candidate["width"] != 390 or candidate["height"] != 844:
                raise DatasetInvalid("video_metadata_invalid")
            video = candidate["video"]
            safe_video_path(Path("/"), video, check_exists=False)
            if video in video_candidates and video_candidates[video] != candidate_id:
                raise DatasetInvalid("video_reused")
            video_candidates[video] = candidate_id
            candidate_metadata[candidate_id] = candidate
    return manifest


def load_manifest(path, check_files=True):
    path = Path(path)
    manifest = validate_manifest(load_json(path))
    if check_files:
        for group in manifest["groups"]:
            for candidate in group["candidates"]:
                safe_video_path(path.parent, candidate["video"])
    return manifest


def build_trials(manifest):
    """Rank pairs by a seeded hash, then use stored or legacy alias order."""
    validate_manifest(manifest)
    trials = []
    def order_key(group):
        digest = hashlib.sha256(f'{FIXED_PROTOCOL["order_seed"]}\0{group["group_id"]}'.encode("ascii")).digest()
        return digest, group["group_id"]
    for rank, group in enumerate(sorted(manifest["groups"], key=order_key)):
        ordered = group["candidates"]
        if manifest.get("candidate_order") != "fixed":
            ordered = sorted(ordered, key=lambda candidate: candidate["candidate_id"], reverse=bool(rank % 2))
        trials.append({"group_id": group["group_id"], "rotation": 0,
                       "aliases": {f"C{i + 1}": candidate for i, candidate in enumerate(ordered)}})
    return trials


def prediction_document(manifest, candidate, records, *, execution_profile_sha256,
                        fixed_config=FIXED_PROTOCOL):
    if not isinstance(execution_profile_sha256, str) or not SHA_PATTERN.fullmatch(execution_profile_sha256):
        raise PredictionInvalid("execution_profile_digest_invalid")
    return {"schema_version": SCHEMA_VERSION, "manifest_sha256": sha256_json(manifest),
            "execution_profile_sha256": execution_profile_sha256,
            "candidate_sha256": dict(candidate["sha256"]), "fixed_config": dict(fixed_config), "records": records}


def validate_predictions(manifest, predictions, *, execution_profile_sha256=None, fixed_config=None):
    _keys(predictions, {"schema_version", "manifest_sha256", "candidate_sha256", "fixed_config", "records", "execution_profile_sha256"}, PredictionInvalid)
    _version(predictions["schema_version"], PredictionInvalid, SCHEMA_VERSION)
    if predictions["manifest_sha256"] != sha256_json(manifest):
        raise PredictionInvalid("manifest_digest_mismatch")
    digest = predictions["execution_profile_sha256"]
    if not isinstance(digest, str) or not SHA_PATTERN.fullmatch(digest):
        raise PredictionInvalid("execution_profile_digest_invalid")
    if execution_profile_sha256 is not None and digest != execution_profile_sha256:
        raise PredictionInvalid("execution_profile_digest_mismatch")
    try:
        actual = canonical_json(predictions["fixed_config"])
        allowed = (FIXED_PROTOCOL, FIXED_NEON_PROTOCOL, *FUNPLUS_PROTOCOLS.values()) if fixed_config is None else (fixed_config,)
        if not any(actual == canonical_json(config) for config in allowed):
            raise ValueError
    except (TypeError, ValueError):
        raise PredictionInvalid("prediction_config_mismatch") from None
    digests = predictions["candidate_sha256"]
    _keys(digests, {CANDIDATE_FILE, "combined"}, PredictionInvalid)
    if any(not isinstance(value, str) or not SHA_PATTERN.fullmatch(value) for value in digests.values()):
        raise PredictionInvalid("candidate_digest_invalid")
    trials = build_trials(manifest)
    expected = {(trial["group_id"], trial["rotation"]): trial for trial in trials}
    records = predictions["records"]
    if not isinstance(records, list) or len(records) != len(expected):
        raise PredictionInvalid("incomplete_prediction_set")
    seen = {}
    for record in records:
        _keys(record, {"group_id", "rotation", "choice"}, PredictionInvalid)
        if not isinstance(record["group_id"], str) or type(record["rotation"]) is not int:
            raise PredictionInvalid("trial_identifier_invalid")
        key = (record["group_id"], record["rotation"])
        if key not in expected or key in seen:
            raise PredictionInvalid("unknown_or_duplicate_trial")
        choice = record["choice"]
        if choice is not None and (not isinstance(choice, str) or choice not in expected[key]["aliases"]):
            raise PredictionInvalid("prediction_choice_invalid")
        seen[key] = record
    if set(seen) != set(expected):
        raise PredictionInvalid("incomplete_prediction_set")
    return trials, seen


def score_predictions(manifest, answers, predictions, *, execution_profile_sha256=None, fixed_config=None):
    """Score one fixed source winner per pair; family sensitivity is secondary.

    Main reward weights every pair equally. Each distinct family incident to a
    pair receives that pair's binary result once, then family means are averaged.
    Only aggregate family accuracy is returned, never private family identities.
    """
    validate_manifest(manifest)
    trials, records = validate_predictions(manifest, predictions,
                                          execution_profile_sha256=execution_profile_sha256,
                                          fixed_config=fixed_config)
    _keys(answers, {"schema_version", "groups"}, DatasetInvalid)
    _version(answers["schema_version"], DatasetInvalid, SCHEMA_VERSION)
    truth = answers["groups"]
    if not isinstance(truth, dict) or set(truth) != {group["group_id"] for group in manifest["groups"]}:
        raise DatasetInvalid("answer_groups_mismatch")
    # The redacted Hub snapshot contains winners but no family annotations.
    with_families = all(isinstance(row, dict) and "families" in row for row in truth.values())
    candidate_families = {}
    for group in manifest["groups"]:
        answer = truth[group["group_id"]]
        _keys(answer, {"winners", "families"} if with_families else {"winners"}, DatasetInvalid)
        winners = answer["winners"]
        allowed = {candidate["candidate_id"] for candidate in group["candidates"]}
        if not isinstance(winners, list) or len(winners) != 1 or not isinstance(winners[0], str):
            raise DatasetInvalid("winner_set_invalid")
        if winners[0] not in allowed:
            raise DatasetInvalid("answer_invalid")
        if not with_families:
            continue
        families = answer["families"]
        if (not isinstance(families, dict) or set(families) != allowed
                or any(not isinstance(family, str) or not ID_PATTERN.fullmatch(family) for family in families.values())):
            raise DatasetInvalid("family_mapping_invalid")
        for candidate_id, family in families.items():
            if candidate_id in candidate_families and candidate_families[candidate_id] != family:
                raise DatasetInvalid("family_mapping_invalid")
            candidate_families[candidate_id] = family
    correct = {group["group_id"]: 0 for group in manifest["groups"]}
    for trial in trials:
        choice = records[(trial["group_id"], trial["rotation"])]["choice"]
        if choice is not None and trial["aliases"][choice]["candidate_id"] in truth[trial["group_id"]]["winners"]:
            correct[trial["group_id"]] += 1
    family_scores = {}
    for group in manifest["groups"]:
        group_id = group["group_id"]
        for family in set(truth[group_id].get("families", {}).values()):
            family_scores.setdefault(family, []).append(correct[group_id])
    reward = Fraction(sum(correct.values()), len(trials))
    family_macro = None
    if family_scores:
        family_macro = sum(Fraction(sum(v), len(v)) for v in family_scores.values()) / len(family_scores)
    return {"reward": float(reward), "reward_numerator": reward.numerator, "reward_denominator": reward.denominator,
            "completed": len(trials), "groups": len(trials),
            "random_expectation": 0.5, "family_macro_accuracy": float(family_macro) if with_families else None}


def atomic_json(path, value):
    """Write complete artifacts atomically, with private file permissions."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _safe_absolute(path.parent, InfrastructureError)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".complete-", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(canonical_json(value) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
