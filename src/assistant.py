"""
Enterprise AI Chatbot & Workflow Orchestrator.

Combines:
1. Workflow Intent Detection & Automated Execution (Leave Requests & IT Tickets)
2. RAG Knowledge Retrieval over internal Markdown SOPs
3. Dual-mode Answer Generation:
   - Cloud LLM mode (Google Gemini REST API if `GEMINI_API_KEY` is configured)
   - Offline Grounded Extractive mode (works out-of-the-box without any API key)
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.rag_engine import RetrievalResult, TfidfVectorRetriever, tokenize
from src.workflow_db import WorkflowDatabase


def load_dotenv_file(dotenv_path: Path) -> None:
    """Minimal `.env` loader using standard library only."""
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


class EnterpriseAIAssistant:
    """Main orchestrator connecting RAG retrieval, LLM generation, and SQLite workflows."""

    def __init__(self, kb_dir: Path, db_path: Path) -> None:
        self.retriever = TfidfVectorRetriever()
        self.indexed_chunks = self.retriever.load_directory(kb_dir)
        self.db = WorkflowDatabase(db_path)

    @property
    def llm_mode(self) -> str:
        return "Gemini LLM + RAG" if os.environ.get("GEMINI_API_KEY") else "Local Grounded RAG (Offline)"

    def handle_message(self, message: str, user_name: str = "Nguyen Ngoc Linh") -> Dict[str, Any]:
        """Process a user chat message: detect workflow action or answer via RAG."""
        cleaned = message.strip()
        if not cleaned:
            return {
                "intent": "EMPTY",
                "answer": "Please enter a question or workflow command.",
                "citations": [],
                "workflow_action": None,
                "mode": self.llm_mode,
            }

        intent = self._detect_intent(cleaned)

        if intent == "CREATE_LEAVE_REQUEST":
            return self._execute_leave_workflow(cleaned, user_name)

        if intent == "CREATE_SUPPORT_TICKET":
            return self._execute_ticket_workflow(cleaned, user_name)

        return self._answer_with_rag(cleaned)

    def _detect_intent(self, text: str) -> str:
        """Detect whether the user wants to trigger an automated workflow or ask a question."""
        lower = text.lower()

        # Question cues usually indicate policy lookup rather than creating a record
        is_pure_question = bool(
            re.match(r"^(what|how|when|who|why|can you explain|quy định|cho hỏi|bao nhiêu)\b", lower)
        )
        if is_pure_question:
            return "KNOWLEDGE_QA"

        leave_triggers = [
            "create leave", "submit leave", "request leave", "book leave",
            "apply for leave", "take leave", "xin nghỉ phép", "tạo đơn nghỉ", "đăng ký nghỉ",
        ]
        if any(trigger in lower for trigger in leave_triggers):
            return "CREATE_LEAVE_REQUEST"

        ticket_triggers = [
            "open ticket", "create ticket", "submit ticket", "support ticket",
            "it ticket", "report issue", "report bug", "tạo ticket", "báo lỗi", "yêu cầu hỗ trợ",
        ]
        if any(trigger in lower for trigger in ticket_triggers):
            return "CREATE_SUPPORT_TICKET"

        return "KNOWLEDGE_QA"

    def _execute_leave_workflow(self, text: str, user_name: str) -> Dict[str, Any]:
        """Extract leave parameters, validate against HR SOP via RAG, and save to SQLite."""
        lower = text.lower()

        # Extract number of days (default: 1 day)
        days_match = re.search(r"(\d+)\s*(?:day|days|ngày)", lower)
        days = int(days_match.group(1)) if days_match else 1
        days = max(1, min(days, 30))

        # Extract ISO date YYYY-MM-DD (default: tomorrow)
        date_match = re.search(r"(\d{4}-\d{2}-\d{2})", text)
        default_date = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
        start_date = date_match.group(1) if date_match else default_date

        # Classify leave type
        is_sick = any(k in lower for k in ["sick", "fever", "medical", "doctor", "hospital", "ốm", "khám bệnh"])
        leave_type = "Sick Leave" if is_sick else "Annual Leave"

        # Extract reason after common connectors
        reason_match = re.search(r"(?:for|due to|because|reason:?|lý do:?)\s+(.+)$", text, flags=re.IGNORECASE)
        reason = reason_match.group(1).strip().rstrip(".") if reason_match else text

        # Policy validation grounded in SOP-HR-01
        policy_notes: List[str] = []
        if days >= 3:
            policy_notes.append("Requires >= 3 working days advance notice & direct manager approval (SOP-HR-01).")
        else:
            policy_notes.append("Standard 1-2 day leave requires >= 24h advance notice (SOP-HR-01).")

        if is_sick and days > 2:
            policy_notes.append("Medical certificate required for sick leave exceeding 2 days (SOP-HR-01).")

        policy_summary = " ".join(policy_notes)
        citations = self.retriever.retrieve("leave request policy days advance medical certificate", top_k=2)

        record = self.db.create_leave_request(
            requester_name=user_name,
            leave_type=leave_type,
            start_date=start_date,
            days=days,
            reason=reason,
            policy_check=policy_summary,
        )

        answer = (
            f"Automated Workflow Executed: Created **{leave_type}** request **#LR-{record['id']}** "
            f"for **{user_name}** ({days} day(s) starting `{start_date}`).\n"
            f"- **Reason:** {reason}\n"
            f"- **SOP Compliance Check:** {policy_summary}\n"
            f"- **Status:** `{record['status']}`"
        )

        return {
            "intent": "CREATE_LEAVE_REQUEST",
            "answer": answer,
            "citations": [c.to_dict() for c in citations],
            "workflow_action": record,
            "mode": self.llm_mode,
        }

    def _execute_ticket_workflow(self, text: str, user_name: str) -> Dict[str, Any]:
        """Classify IT/Operations ticket priority & SLA via SOP-IT-02 and save to SQLite."""
        lower = text.lower()

        if any(k in lower for k in ["outage", "down", "security", "breach", "unreachable", "sập"]):
            priority = "High"
            sla_target = "30 minutes (SOP-IT-02)"
        elif any(k in lower for k in ["vpn", "database", "permission", "license", "access", "2fa"]):
            priority = "Medium"
            sla_target = "4 working hours (SOP-IT-02)"
        else:
            priority = "Low"
            sla_target = "1-2 business days (SOP-IT-02)"

        category = "Security & Access" if "vpn" in lower or "2fa" in lower or "access" in lower else "IT Support"

        summary_match = re.search(r"(?:ticket:?|issue:?|bug:?|lỗi:?|hỗ trợ:?)\s+(.+)$", text, flags=re.IGNORECASE)
        issue_summary = summary_match.group(1).strip() if summary_match else text

        citations = self.retriever.retrieve(f"IT incident support SLA {issue_summary}", top_k=2)

        record = self.db.create_support_ticket(
            requester_name=user_name,
            category=category,
            priority=priority,
            issue_summary=issue_summary,
            sla_target=sla_target,
        )

        answer = (
            f"Automated Workflow Executed: Opened **{category}** ticket **#IT-{record['id']}**.\n"
            f"- **Summary:** {issue_summary}\n"
            f"- **Assigned Priority:** `{priority}` | **Target SLA:** {sla_target}\n"
            f"- **Status:** `{record['status']}`"
        )

        return {
            "intent": "CREATE_SUPPORT_TICKET",
            "answer": answer,
            "citations": [c.to_dict() for c in citations],
            "workflow_action": record,
            "mode": self.llm_mode,
        }

    def _answer_with_rag(self, query: str) -> Dict[str, Any]:
        """Retrieve relevant SOP chunks and synthesize a grounded response."""
        results = self.retriever.retrieve(query, top_k=3)

        if not results:
            return {
                "intent": "KNOWLEDGE_QA",
                "answer": (
                    "I could not find relevant information in the internal knowledge base for that query. "
                    "Try asking about **working hours, part-time intern schedules, leave policy, VPN/IT SLAs, "
                    "or Git/PR standards**, or trigger an action like `Create leave request for 2 days`."
                ),
                "citations": [],
                "workflow_action": None,
                "mode": self.llm_mode,
            }

        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        llm_answer: Optional[str] = None
        if api_key:
            llm_answer = self._call_gemini_api(query, results, api_key)

        answer = llm_answer if llm_answer else self._synthesize_extractive_answer(query, results)

        return {
            "intent": "KNOWLEDGE_QA",
            "answer": answer,
            "citations": [r.to_dict() for r in results],
            "workflow_action": None,
            "mode": "Gemini LLM + RAG" if llm_answer else "Local Grounded RAG (Offline)",
        }

    def _synthesize_extractive_answer(self, query: str, results: List[RetrievalResult]) -> str:
        """
        Deterministic, zero-API-key answer synthesizer: ranks individual bullet rules
        inside the top retrieved chunks by query token overlap and cites sources.
        """
        query_tokens = set(tokenize(query))
        scored_lines: List[tuple[float, str, str]] = []

        for rank_idx, res in enumerate(results):
            lines = res.chunk.content.splitlines()[1:]  # skip synthetic header line
            for line in lines:
                clean_line = line.lstrip("-* ").strip()
                if not clean_line:
                    continue
                line_tokens = set(tokenize(clean_line))
                overlap = len(query_tokens & line_tokens)
                # Combine chunk similarity score with sentence-level keyword overlap
                line_score = res.score * 2.0 + overlap * 0.35 - (rank_idx * 0.05)
                scored_lines.append((line_score, clean_line, res.chunk.doc_name))

        scored_lines.sort(key=lambda item: item[0], reverse=True)
        selected = scored_lines[:3]

        top_chunk = results[0].chunk
        bullets = "\n".join(f"- {line} *(`{doc}`)*" for _, line, doc in selected)
        return (
            f"Based on **{top_chunk.section_title}** (`{top_chunk.doc_name}`):\n"
            f"{bullets}"
        )

    def _call_gemini_api(
        self, query: str, results: List[RetrievalResult], api_key: str
    ) -> Optional[str]:
        """Call Google Gemini REST API using standard `urllib.request` (zero SDK needed)."""
        context_blocks = "\n\n".join(
            f"[Source: {r.chunk.doc_name} | Section: {r.chunk.section_title} | Score: {r.score:.3f}]\n{r.chunk.content}"
            for r in results
        )
        prompt = (
            "You are an internal Enterprise AI Assistant. Answer the user's question concisely "
            "using ONLY the retrieved SOP context below. Cite the document filename (e.g., `hr_leave_policy.md`) "
            "for every factual claim. If the context does not contain the answer, state that clearly.\n\n"
            f"=== RETRIEVED SOP CONTEXT ===\n{context_blocks}\n\n"
            f"=== USER QUESTION ===\n{query}"
        )

        model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload = json.dumps(
            {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.1, "maxOutputTokens": 400},
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                candidates = body.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts and "text" in parts[0]:
                        return parts[0]["text"].strip()
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError):
            # Gracefully fall back to local extractive RAG if offline or quota exceeded
            return None
        return None
