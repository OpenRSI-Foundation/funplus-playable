"""One durable admission ledger per locked CLI workspace, shared across threads."""
from contextlib import contextmanager
from decimal import Decimal
from threading import Lock

from .protocol import InfrastructureError, atomic_json, load_json


class Budget:
    def __init__(self, path, limit, requests):
        self.path = path
        self.limit = Decimal(str(limit))
        if not self.limit.is_finite() or self.limit <= 0 or requests < 1:
            raise ValueError("Supply a finite positive USD limit and request limit")
        self.requests = requests
        self.lock = Lock()
        self.state = load_json(path) if path.exists() else {
            "requests": 0, "reported_usd": "0", "reserved_usd": "0", "unpriced": 0}
        self.state.update(limit_usd=str(self.limit), request_limit=requests)
        atomic_json(path, self.state)

    @contextmanager
    def request(self, metadata):
        # Charge a full reservation for interrupted and unpriced attempts.
        with self.lock:
            s = self.state
            held = Decimal(s["reserved_usd"])
            if s["requests"] >= self.requests or Decimal(s["reported_usd"]) + held + 1 > self.limit:
                raise InfrastructureError("api_budget_exhausted", stage="request")
            s["requests"] += 1
            s["reserved_usd"] = str(held + 1)
            atomic_json(self.path, s)
        try:
            yield
        finally:
            with self.lock:
                cost = metadata.get("response_cost_usd")
                if cost is None:
                    s["unpriced"] += 1
                else:
                    s["reserved_usd"] = str(Decimal(s["reserved_usd"]) - 1)
                    s["reported_usd"] = str(Decimal(s["reported_usd"]) + Decimal(str(cost)))
                atomic_json(self.path, s)
