"""
Entry point for Enterprise RAG Chatbot & Workflow Automation Assistant.

Usage:
  Web Server & REST API : py app.py
  Interactive CLI Mode  : py app.py --cli
"""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.assistant import EnterpriseAIAssistant, load_dotenv_file

BASE_DIR = Path(__file__).resolve().parent
KB_DIR = BASE_DIR / "knowledge_base"
DB_PATH = BASE_DIR / "data" / "workflows.db"
INDEX_HTML_PATH = BASE_DIR / "static" / "index.html"


def build_assistant() -> EnterpriseAIAssistant:
    load_dotenv_file(BASE_DIR / ".env")
    return EnterpriseAIAssistant(kb_dir=KB_DIR, db_path=DB_PATH)


def run_cli(assistant: EnterpriseAIAssistant) -> None:
    print("=" * 64)
    print(" Enterprise RAG Chatbot & Workflow Assistant (CLI Mode)")
    print(f" Engine: {assistant.llm_mode} | Indexed Chunks: {assistant.indexed_chunks}")
    print(" Type 'exit' to quit.")
    print("=" * 64)

    while True:
        try:
            user_input = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        response = assistant.handle_message(user_input)
        print(f"\n[{response['intent']}] Assistant >\n{response['answer']}")
        if response["citations"]:
            sources = ", ".join(
                f"{c['doc_name']} (score={c['score']})" for c in response["citations"]
            )
            print(f"Sources: {sources}")


def run_server(assistant: EnterpriseAIAssistant, host: str, port: int) -> None:
    class RequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in {"/", "/index.html"}:
                html_bytes = INDEX_HTML_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if self.path == "/api/status":
                self._send_json(
                    {
                        "status": "ok",
                        "mode": assistant.llm_mode,
                        "indexed_chunks": assistant.indexed_chunks,
                    }
                )
                return

            if self.path == "/api/workflows":
                self._send_json(assistant.db.list_recent_workflows())
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/chat":
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return

            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length).decode("utf-8")
            try:
                data = json.loads(raw_body) if raw_body else {}
            except json.JSONDecodeError:
                self._send_json({"error": "Invalid JSON body"}, status=HTTPStatus.BAD_REQUEST)
                return

            message = str(data.get("message", ""))
            user_name = str(data.get("user_name", "Nguyen Ngoc Linh"))
            result = assistant.handle_message(message=message, user_name=user_name)
            self._send_json(result)

        def log_message(self, fmt: str, *args: object) -> None:
            # Keep console logs concise
            print(f"[HTTP] {self.address_string()} - {fmt % args}")

    server = ThreadingHTTPServer((host, port), RequestHandler)
    print(f"Server running at http://{host}:{port}")
    print(f"Mode: {assistant.llm_mode} | Indexed SOP Chunks: {assistant.indexed_chunks}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Enterprise RAG & Workflow Assistant")
    parser.add_argument("--cli", action="store_true", help="Run interactive terminal chat")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000)")
    args = parser.parse_args()

    assistant = build_assistant()
    if args.cli:
        run_cli(assistant)
    else:
        run_server(assistant, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
