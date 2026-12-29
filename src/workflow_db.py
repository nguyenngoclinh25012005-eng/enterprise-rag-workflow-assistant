"""
SQLite Persistence Layer for AI Process Automation.

Stores automated business workflow records triggered through the chatbot:
1. Employee/Intern Leave Requests (`leave_requests`)
2. IT & Engineering Support Tickets (`support_tickets`)
"""

from __future__ import annotations

from contextlib import closing
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


class WorkflowDatabase:
    """Manages SQLite tables for automated HR and IT business workflows."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS leave_requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    requester_name TEXT NOT NULL,
                    leave_type TEXT NOT NULL,
                    start_date TEXT NOT NULL,
                    days INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    policy_check TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING_APPROVAL',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS support_tickets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    requester_name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    issue_summary TEXT NOT NULL,
                    sla_target TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def create_leave_request(
        self,
        requester_name: str,
        leave_type: str,
        start_date: str,
        days: int,
        reason: str,
        policy_check: str,
    ) -> Dict[str, Any]:
        """Insert a validated leave request and return the created record."""
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with closing(self._connect()) as conn:
            cursor = conn.execute(
                """
                INSERT INTO leave_requests
                    (requester_name, leave_type, start_date, days, reason, policy_check, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'PENDING_APPROVAL', ?)
                """,
                (requester_name, leave_type, start_date, days, reason, policy_check, created_at),
            )
            conn.commit()
            record_id = cursor.lastrowid

        return {
            "workflow_type": "LEAVE_REQUEST",
            "id": record_id,
            "requester_name": requester_name,
            "leave_type": leave_type,
            "start_date": start_date,
            "days": days,
            "reason": reason,
            "policy_check": policy_check,
            "status": "PENDING_APPROVAL",
            "created_at": created_at,
        }

    def create_support_ticket(
        self,
        requester_name: str,
        category: str,
        priority: str,
        issue_summary: str,
        sla_target: str,
    ) -> Dict[str, Any]:
        """Insert an automated IT/Operations support ticket with SLA."""
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with closing(self._connect()) as conn:
            cursor = conn.execute(
                """
                INSERT INTO support_tickets
                    (requester_name, category, priority, issue_summary, sla_target, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'OPEN', ?)
                """,
                (requester_name, category, priority, issue_summary, sla_target, created_at),
            )
            conn.commit()
            ticket_id = cursor.lastrowid

        return {
            "workflow_type": "SUPPORT_TICKET",
            "id": ticket_id,
            "requester_name": requester_name,
            "category": category,
            "priority": priority,
            "issue_summary": issue_summary,
            "sla_target": sla_target,
            "status": "OPEN",
            "created_at": created_at,
        }

    def list_recent_workflows(self, limit: int = 10) -> Dict[str, List[Dict[str, Any]]]:
        """Return recent leave requests and support tickets for dashboard display."""
        with closing(self._connect()) as conn:
            leaves = [
                dict(row)
                for row in conn.execute(
                    "SELECT * FROM leave_requests ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            ]
            tickets = [
                dict(row)
                for row in conn.execute(
                    "SELECT * FROM support_tickets ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            ]
        return {"leave_requests": leaves, "support_tickets": tickets}
