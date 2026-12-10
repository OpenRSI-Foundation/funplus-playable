"""Durable, identity-bound results for individual evaluation pairs."""

from collections import defaultdict
from pathlib import Path

from .protocol import FUNPLUS_PROTOCOLS, InfrastructureError, atomic_json, load_json, strict_json


TRACE_EVENTS = {"initial_observations", "observations", "action"}


class PairCheckpoints:
    def __init__(self, directory, identity, trials):
        self.directory = Path(directory)
        self.identity = identity
        self.trials = trials
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / "identity.json"
        if not path.exists():
            atomic_json(path, identity)
        if load_json(path) != identity:
            raise InfrastructureError("fixed_config_mismatch", stage="checkpoint")

    def _path(self, index):
        return self.directory / f"pair-{index:05d}.json"

    def read(self, index):
        path = self._path(index)
        if not path.exists():
            return None
        row = load_json(path)
        trial = self.trials[index - 1]
        if (row["identity"] != self.identity or row["prediction"]["group_id"] != trial["group_id"]
                or row["prediction"]["rotation"] != trial["rotation"]
                or row["prediction"]["choice"] not in (None, *trial["aliases"])
                or row["trace"]["choice"] != row["prediction"]["choice"]):
            raise InfrastructureError("fixed_config_mismatch", stage="checkpoint")
        return row["prediction"], row["trace"]

    def write(self, index, prediction, trace):
        # Only events used by Validation feedback need to survive a restart.
        persisted_trace = {**prediction, "reason": trace["reason"],
                           "trace": [{key: value for key, value in event.items()
                                      if key not in {"dataset", "timestamp_unix", "pair", "pair_total", "pair_attempt"}}
                                     for event in trace["trace"] if event["event"] in TRACE_EVENTS]}
        previous = self.read(index)
        if previous is not None:
            if previous != (prediction, persisted_trace):
                raise InfrastructureError("fixed_config_mismatch", stage="checkpoint")
            return
        atomic_json(self._path(index), {"identity": self.identity,
                                       "prediction": prediction, "trace": persisted_trace})

    def import_audit(self, path):
        """Recover choices from the previous run's append-only audit log."""
        traces = defaultdict(list)
        completed = {}
        with Path(path).open(encoding="utf-8") as source:
            header = strict_json(next(source))
            expected = {"event": "evaluation_started", "dataset": self.identity["dataset"],
                        "pair_total": len(self.trials),
                        "candidate_sha256": self.identity["candidate_sha256"],
                        "execution_profile_sha256": self.identity["execution_profile_sha256"]}
            mode = self.identity.get("mode")
            if "mode" in header or mode in FUNPLUS_PROTOCOLS:
                expected["mode"] = mode
            if any(header.get(key) != value for key, value in expected.items()):
                raise InfrastructureError("fixed_config_mismatch", stage="checkpoint")
            for line in source:
                event = strict_json(line)
                index = event.get("pair")
                if type(index) is not int or not 1 <= index <= len(self.trials):
                    raise InfrastructureError("fixed_config_mismatch", stage="checkpoint")
                if (event.get("dataset") != expected["dataset"]
                        or event.get("pair_total") != len(self.trials)):
                    raise InfrastructureError("fixed_config_mismatch", stage="checkpoint")
                attempt = event.get("pair_attempt", 1)
                if type(attempt) is not int or attempt < 1:
                    raise InfrastructureError("fixed_config_mismatch", stage="checkpoint")
                if event["event"] in TRACE_EVENTS:
                    traces[index, attempt].append(event)
                elif event["event"] == "pair_finished":
                    if index in completed or event.get("choice") not in (None, *self.trials[index - 1]["aliases"]):
                        raise InfrastructureError("fixed_config_mismatch", stage="checkpoint")
                    completed[index] = event
        for index, event in completed.items():
            trial = self.trials[index - 1]
            prediction = {"group_id": trial["group_id"], "rotation": trial["rotation"],
                          "choice": event["choice"]}
            self.write(index, prediction, {"reason": event["reason"],
                                          "trace": traces[index, event.get("pair_attempt", 1)]})
        return len(completed)
