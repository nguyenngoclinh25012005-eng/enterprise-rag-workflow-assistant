"""Unit tests for RAG retrieval and automated SQLite business workflows."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.assistant import EnterpriseAIAssistant

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KB_DIR = PROJECT_ROOT / "knowledge_base"


class EnterpriseAssistantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_workflows.db"
        self.assistant = EnterpriseAIAssistant(kb_dir=KB_DIR, db_path=self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_rag_retrieves_intern_schedule_policy(self) -> None:
        res = self.assistant.handle_message("What is the minimum part-time schedule for interns?")
        self.assertEqual(res["intent"], "KNOWLEDGE_QA")
        self.assertTrue(len(res["citations"]) >= 1)
        self.assertEqual(res["citations"][0]["doc_name"], "hr_leave_policy.md")
        self.assertIn("20 hours", res["answer"])

    def test_automated_leave_workflow_checks_3_day_sop_and_persists(self) -> None:
        res = self.assistant.handle_message(
            "Create leave request for 3 days starting 2027-01-15 due to medical checkup",
            user_name="Nguyen Ngoc Linh",
        )
        self.assertEqual(res["intent"], "CREATE_LEAVE_REQUEST")
        action = res["workflow_action"]
        self.assertIsNotNone(action)
        self.assertEqual(action["leave_type"], "Sick Leave")
        self.assertEqual(action["days"], 3)
        self.assertIn("medical certificate", action["policy_check"].lower())

        stored = self.assistant.db.list_recent_workflows()["leave_requests"]
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0]["start_date"], "2027-01-15")

    def test_automated_it_ticket_assigns_vpn_medium_sla(self) -> None:
        res = self.assistant.handle_message(
            "Open IT ticket: VPN cannot connect to staging database"
        )
        self.assertEqual(res["intent"], "CREATE_SUPPORT_TICKET")
        action = res["workflow_action"]
        self.assertEqual(action["priority"], "Medium")
        self.assertIn("4 working hours", action["sla_target"])

        tickets = self.assistant.db.list_recent_workflows()["support_tickets"]
        self.assertEqual(len(tickets), 1)


if __name__ == "__main__":
    unittest.main()
