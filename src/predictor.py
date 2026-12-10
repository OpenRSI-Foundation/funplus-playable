"""Run an answer-free multistep workload and optionally retain private events."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
from itertools import islice
import json
from pathlib import Path
import tempfile
from threading import Lock
import time

from .protocol import (FIXED_PROTOCOL, FUNPLUS_PROTOCOLS, FUNPLUS_SCENE_MODE,
                      InfrastructureError, atomic_json, build_trials, load_candidate,
                      load_json, load_manifest, prediction_document, retryable_provider_error, safe_error, sha256_json,
                      validate_predictions)
from .workflow import run_episode
from .video import VideoObserver
from .checkpoints import PairCheckpoints
FUNPLUS_EVALUATION_WORKERS = 4
PAIR_ATTEMPTS = 3
PAIR_RETRY_DELAY_SECONDS = 20


class IncompleteEvaluation(InfrastructureError):
    """A workload ran its retry passes but still has unevaluated pairs."""

    def __init__(self, error, pending_pairs):
        super().__init__(error.args[0], stage=error.stage, http_status=error.http_status,
                         exception_type=error.exception_type, retry_exhausted=True)
        self.pending_pairs = pending_pairs


def run_predictions(candidate_dir, manifest_path, output_path=None, profile_path=None,
                    *, dataset_scope="validation", backend_factory=None,
                    observer_factory=VideoObserver, traces_path=None, mode=None,
                    audit_dir=None, checkpoint_dir=None, prior_audit=None, serial=False,
                    parallel_dev=False, orientation="canonical"):
    from .provider import FUNPLUS_TRANSPORT, profile_digest, select_backend, validate_profile
    if dataset_scope not in {"dev", "validation", "test"}:
        raise InfrastructureError("fixed_config_mismatch")
    if (dataset_scope != "dev" and (output_path is not None or mode is not None)
            or dataset_scope != "dev" and traces_path is not None
            and (dataset_scope != "validation" or audit_dir is None
                 or Path(traces_path).parent != Path(audit_dir))):
        raise InfrastructureError("fixed_config_mismatch")
    candidate = load_candidate(candidate_dir)
    manifest = load_manifest(manifest_path)
    profile = validate_profile(load_json(profile_path))
    manifest_digest = sha256_json(manifest)
    if profile["datasets"].get(dataset_scope) != manifest_digest:
        raise InfrastructureError("fixed_config_mismatch")
    identity = profile_digest(profile)
    factory = backend_factory or select_backend(profile)
    trials = build_trials(manifest)
    funplus = profile["transport"] == FUNPLUS_TRANSPORT
    if orientation != "canonical":
        raise InfrastructureError("fixed_config_mismatch")
    config = FIXED_PROTOCOL
    if mode is None:
        mode = "adaptive"
        if funplus:
            mode = next((name for name, rules in FUNPLUS_PROTOCOLS.items()
                         if sha256_json(rules) == profile["protocol_sha256"]), "adaptive")
    if mode in FUNPLUS_PROTOCOLS:
        if not funplus or (mode == FUNPLUS_SCENE_MODE and observer_factory is VideoObserver):
            raise InfrastructureError("fixed_config_mismatch", stage="request")
        config = FUNPLUS_PROTOCOLS[mode]
    if funplus and profile["protocol_sha256"] != sha256_json(config):
        raise InfrastructureError("fixed_config_mismatch", stage="request")
    workers = 1
    if funplus and not serial and (dataset_scope in {"validation", "test"} or parallel_dev):
        workers = FUNPLUS_EVALUATION_WORKERS
    checkpoints = None
    if checkpoint_dir is not None:
        checkpoint_identity = {
            "dataset": dataset_scope, "manifest_sha256": manifest_digest,
            "candidate_sha256": candidate["sha256"], "execution_profile_sha256": identity,
            "mode": mode,
        }
        checkpoints = PairCheckpoints(checkpoint_dir, checkpoint_identity, trials)
        if prior_audit is not None:
            checkpoints.import_audit(prior_audit)
    elif prior_audit is not None:
        raise InfrastructureError("fixed_config_mismatch")
    audit_lock = Lock()
    audit_file = (nullcontext() if audit_dir is None else tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", buffering=1, dir=Path(audit_dir),
        prefix=f"playable-events-{dataset_scope}-", suffix=".jsonl", delete=False))
    with audit_file as stream:
        def audit(event):
            if stream is not None:
                with audit_lock:
                    stream.write(json.dumps({"dataset": dataset_scope, "timestamp_unix": time.time(), **event},
                                            allow_nan=False) + "\n")

        audit({"event": "evaluation_started", "pair_total": len(trials), "workers": workers, "mode": mode,
               "candidate_sha256": candidate["sha256"], "execution_profile_sha256": identity})

        def predict(index, trial, pair_attempt):
            def record(event):
                if checkpoints is not None and event["event"] == "pair_finished":
                    return
                audit({"pair": index, "pair_total": len(trials), "pair_attempt": pair_attempt, **event})

            record({"event": "pair_started"})
            started = time.monotonic()
            try:
                with tempfile.TemporaryDirectory(prefix="playable-observations-") as scratch:
                    scratch = Path(scratch).resolve()
                    backend = factory(profile, profile_sha256=identity, allowed_scratch_root=scratch,
                                      dataset_scope=dataset_scope, manifest_sha256=manifest_digest)
                    if funplus and pair_attempt > 1 and hasattr(backend, "max_output_tokens"):
                        backend.max_output_tokens = max(backend.max_output_tokens, 8192)
                    try:
                        observe = observer_factory(trial, Path(manifest_path).parent, scratch)
                        result = run_episode(candidate, trial, backend, observe, mode=mode,
                                             audit=record if stream is not None else None,
                                             defer_provider_failures=funplus)
                    finally:
                        close = getattr(backend, "close", None)
                        if callable(close):
                            close()
            except Exception as error:
                failure = {"event": "pair_failed", "error": safe_error(error)["code"],
                           "elapsed_seconds": time.monotonic() - started}
                record(failure)
                if funplus and retryable_provider_error(error, native_video=True):
                    return error
                raise
            prediction = {"group_id": trial["group_id"], "rotation": trial["rotation"], "choice": result["choice"]}
            trace = {**prediction, **result} if traces_path is not None else None
            if checkpoints is not None:
                checkpoints.write(index, prediction, result)
                audit({"pair": index, "pair_total": len(trials), "event": "pair_finished",
                       "pair_attempt": pair_attempt,
                       "choice": result["choice"], "reason": result["reason"],
                       "elapsed_seconds": result["elapsed_seconds"], "usage": result["usage"]})
            return prediction, trace

        def run_pass(items, pair_attempt):
            if workers == 1:
                for index, trial in items:
                    yield index, predict(index, trial, pair_attempt)
                return
            items = iter(items)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                pending = {pool.submit(predict, index, trial, pair_attempt): index
                           for index, trial in islice(items, workers)}
                while pending:
                    completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in completed:
                        yield pending.pop(future), future.result()
                    for index, trial in islice(items, len(completed)):
                        pending[pool.submit(predict, index, trial, pair_attempt)] = index

        results = [None] * len(trials)
        if checkpoints is not None:
            for index in range(1, len(trials) + 1):
                cached = checkpoints.read(index)
                if cached is not None:
                    results[index - 1] = cached
        items = [(index, trial) for index, trial in enumerate(trials, 1)
                 if results[index - 1] is None]
        max_attempts = PAIR_ATTEMPTS if funplus else 1
        for pair_attempt in range(1, max_attempts + 1):
            deferred = {}
            for index, result in run_pass(items, pair_attempt):
                if isinstance(result, InfrastructureError):
                    deferred[index] = result
                else:
                    results[index - 1] = result
            if not deferred:
                break
            if pair_attempt == max_attempts:
                raise IncompleteEvaluation(deferred[min(deferred)], len(deferred))
            # Drain the current pass before retrying, so a stalled pair never
            # takes a slot away from an unattempted pair.
            items = [(index, trials[index - 1]) for index in sorted(deferred)]
            time.sleep(PAIR_RETRY_DELAY_SECONDS * pair_attempt)
    records = [prediction for prediction, _ in results]
    if load_candidate(candidate_dir)["sha256"] != candidate["sha256"]:
        raise InfrastructureError("candidate_changed_during_evaluation")
    predictions = prediction_document(manifest, candidate, records, execution_profile_sha256=identity,
                                      fixed_config=config)
    validate_predictions(manifest, predictions)
    if output_path is not None:
        atomic_json(output_path, predictions)
    if traces_path is not None:
        traces = [trace for _, trace in results]
        atomic_json(traces_path, {"execution_profile_sha256": identity, "mode": mode, "episodes": traces})
    return predictions
