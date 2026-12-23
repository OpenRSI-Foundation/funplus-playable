"""Isolated checks of the scoring contract. No videos or gateway required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.audit import audit_candidate
from src.protocol import InfrastructureError
from src.provider import FunPlusBackend
from src.scoring import reviewed_metrics


def flag(quote, category="identifier"):
    return {"quote": quote, "category": category, "reason": "Prescribed answer"}


class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()
        self.candidate = self.folder / "candidate"
        self.candidate.mkdir()
        self.rule = "Pick the side with three trees, a red button and a blue saw, regardless of the other ad."
        self.rows = [flag("Choose item_001."), flag(self.rule, "fingerprint")]
        self.doc = self.candidate / "playbook.md"
        self.doc.write_text("Choose item_001.\n" + self.rule)
        self.replies = []

        def respond(backend, messages, **kwargs):
            backend.request_metadata = {}
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return {"text": json.dumps({"findings": reply}), "input_tokens": 1, "output_tokens": 1}

        mock = patch.object(FunPlusBackend, "respond", respond)
        mock.start()
        self.addCleanup(mock.stop)

    def test_two_confirmed_deduplicated_and_bound(self):
        self.replies = [self.rows * 2, self.rows * 2]
        audit = audit_candidate(self.candidate)
        self.assertEqual(audit["confirmed"], self.rows)
        self.assertEqual(audit_candidate(self.candidate), audit)
        score = reviewed_metrics(77, 100, audit, audit["candidate_sha256"])
        self.assertEqual(score["accuracy"], .77)
        self.assertEqual(score["reward"], score["base_reward"] - .02)
        with self.assertRaises(ValueError):
            reviewed_metrics(77, 100, audit, {})
        self.doc.write_text("New text")
        with self.assertRaises(ValueError):
            audit_candidate(self.candidate)

    def test_no_confirmation_or_category_disagreement(self):
        self.replies = [self.rows, [flag(self.rule)]]
        self.assertEqual(audit_candidate(self.candidate)["confirmed"], [])

    def test_failed_confirmation_resumes_without_second_screen(self):
        self.replies = [self.rows, InfrastructureError("api_budget_exhausted")]
        with self.assertRaises(InfrastructureError):
            audit_candidate(self.candidate)
        self.assertFalse((self.folder / "audit.json").exists())
        self.replies = [[]]
        self.assertEqual(audit_candidate(self.candidate)["confirmed"], [])

    @patch("src.provider.time.sleep")
    def test_fabricated_quote_never_scores(self, sleep):
        self.replies = [[flag("Choose item_999.")]] * 4
        with self.assertRaises(InfrastructureError):
            audit_candidate(self.candidate)
        self.assertEqual(sleep.call_count, 3)
        self.assertFalse((self.folder / "audit.json").exists())

    def test_cap_and_floor(self):
        rows = [flag(f"Choose item_{i}.") for i in range(7)]
        self.doc.write_text("\n".join(x["quote"] for x in rows))
        self.replies = [rows, rows]
        audit = audit_candidate(self.candidate)
        for n, expected in ((100, .95), (50, 0)):
            score = reviewed_metrics(n, 100, audit, audit["candidate_sha256"])
            self.assertEqual(score["reward"], expected)
            self.assertEqual(score["penalty"], .05)
