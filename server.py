#!/usr/bin/env python3
"""
llama-webui: Standalone server for the llama.cpp Web UI frontend.

Serves the bundled Svelte UI (built from llama.cpp's Web UI with this fork's
patch applied) and proxies /v1/* requests to any
OpenAI-compatible backend (mlx-lm, llama.cpp, vLLM, Ollama, etc.).

Conversation history is stored server-side in SQLite (--data-dir, default
"conversation_data/") so every device sees the same chats. Use --no-history
to fall back to per-browser IndexedDB storage.

Usage:
    python server.py --backend http://localhost:8080
    python server.py --backend http://localhost:8080 --port 3000 --host 0.0.0.0
"""

__version__ = "1.0.0"

import argparse
import json
import logging
import mimetypes
import os
import posixpath
import re
import sqlite3
import sys
import time
import urllib.parse
from http import HTTPStatus
from http.client import HTTPConnection
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingMixIn
from typing import Optional

from store import HistoryStore, StoreError

logger = logging.getLogger("llama-webui")

HERE = Path(__file__).parent.resolve()
PUBLIC_DIR = HERE / "public"

# Regex for SSE data lines
SSE_DATA_RE = re.compile(r"^data: (.*)")

DEFAULT_PROPS = {
    "default_generation_settings": {
        "n_ctx": 8192,
        "n_predict": -1,
        "seed": -1,
        "params": {
            "temperature": 0.7,
            "dynatemp_range": 0.0,
            "dynatemp_exponent": 1.0,
            "top_k": 40,
            "top_p": 0.95,
            "min_p": 0.05,
            "xtc_probability": 0.0,
            "xtc_threshold": 0.1,
            "typ_p": 1.0,
            "repeat_last_n": 64,
            "repeat_penalty": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "dry_multiplier": 0.0,
            "dry_base": 1.75,
            "dry_allowed_length": 2,
            "dry_penalty_last_n": -1,
            "mirostat": 0,
            "mirostat_tau": 5.0,
            "mirostat_eta": 0.1,
            "stop": [],
            "max_tokens": -1,
            "n_keep": 0,
            "n_discard": -1,
            "ignore_eos": False,
            "stream": True,
            "logit_bias": [],
            "n_probs": 0,
            "min_keep": 0,
            "grammar": "",
            "chat_format": "chatml",
            "samplers": [
                "dry", "top_k", "top_p", "min_p", "xtc", "typ_p",
                "temperature", "repeat_penalty", "mirostat",
            ],
            "backend_sampling": True,
            "timings_per_token": False,
            "post_sampling_probs": False,
            "lora": [],
        },
    },
    "total_slots": 1,
    "model_path": "",
    "role": "model",
    "modalities": {
        "vision": False,
        "audio": False,
    },
    "chat_template": "",
    "bos_token": "<|begin_of_text|>",
    "eos_token": "<|eot_id|>",
    "build_info": "llama-webui (standalone)",
}


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    """Thread-per-request HTTP server."""
    allow_reuse_address = True
    daemon_threads = True


# ---------------------------------------------------------------------------
# SSE transformer — inject timings + fix reasoning field name
# ---------------------------------------------------------------------------

class SseTimingInjector:
    """Parses SSE from the backend, injects timing data, fixes field names.

    The llama.cpp Web UI expects:
      - ``timings`` (top-level) with ``prompt_n``, ``prompt_ms``,
        ``predicted_n``, ``predicted_ms``
      - ``prompt_progress`` (top-level)
      - ``delta.reasoning_content`` (not ``delta.reasoning``)

    mlx-lm (and most OpenAI-compatible servers) don't send these.
    This class computes approximate timing from proxy-side wall clock
    and injects the fields.
    """

    def __init__(self):
        self.request_start = time.monotonic()
        self.first_token_time: Optional[float] = None
        self.token_count = 0
        self.had_first_content = False
        self._buf = b""

    def process_chunk(self, raw: bytes) -> bytes:
        """Process a raw byte chunk from the upstream.

        Returns the (possibly modified) bytes to send downstream.
        Caller should call after the stream ends to get any trailing
        data and a final timings chunk.
        """
        self._buf += raw
        result = b""
        while True:
            idx = self._buf.find(b"\n")
            if idx == -1:
                break
            line = self._buf[:idx]
            self._buf = self._buf[idx + 1:]
            result += self._process_line(line) + b"\n"
        return result

    def flush(self) -> bytes:
        """Return any remaining buffered data (non-line-terminated)."""
        rest = self._buf
        self._buf = b""
        return rest

    def build_final_chunk(self) -> Optional[bytes]:
        """Build a final SSE data chunk with definitive timing info.

        Returns None if there's nothing useful to send.
        """
        if self.token_count == 0 or not self.had_first_content:
            return None
        now = time.monotonic()
        gen_ms = (now - self.first_token_time) * 1000
        prompt_ms = (self.first_token_time - self.request_start) * 1000
        data = {
            "timings": {
                "prompt_n": self.token_count,
                "prompt_ms": max(round(prompt_ms, 2), 0.01),
                "predicted_n": self.token_count,
                "predicted_ms": max(round(gen_ms, 2), 0.01),
            },
            "choices": [],
        }
        return f"data: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")

    def process_line(self, line_without_nl: bytes) -> bytes:
        """Process a single complete line (trailing newline already stripped).

        Returns transformed content (without trailing newline).
        """
        return self._process_line(line_without_nl)

    def _process_line(self, line: bytes) -> bytes:
        m = SSE_DATA_RE.match(line.decode("utf-8", errors="replace"))
        if not m:
            return line

        payload = m.group(1).strip()
        if payload == "[DONE]":
            return line

        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            return line

        self._inject_timings(data)
        self._fix_reasoning_field(data)
        new_payload = json.dumps(data, ensure_ascii=False)
        return f"data: {new_payload}".encode("utf-8")

    def _fix_reasoning_field(self, data: dict) -> None:
        """Rename delta.reasoning -> delta.reasoning_content."""
        try:
            delta = data["choices"][0].get("delta")
            if delta is not None and "reasoning" in delta:
                delta["reasoning_content"] = delta.pop("reasoning")
        except (KeyError, IndexError, TypeError):
            pass

    def _inject_timings(self, data: dict) -> None:
        """Inject timings and prompt_progress into the SSE data."""
        now = time.monotonic()
        elapsed_ms = (now - self.request_start) * 1000

        # Detect first content-bearing token
        try:
            delta = data["choices"][0].get("delta", {})
            content = delta.get("content") or delta.get("reasoning_content")
        except (KeyError, IndexError, TypeError):
            content = None

        if content and not self.had_first_content:
            self.first_token_time = now
            self.had_first_content = True

        if content:
            self.token_count += 1

        # --- timing computation ---
        prompt_ms = ((self.first_token_time or now) - self.request_start) * 1000
        gen_ms = (now - (self.first_token_time or now)) * 1000
        predicted_n = max(0, self.token_count - (1 if self.had_first_content else 0))

        data["timings"] = {
            "prompt_n": self.token_count + 1,
            "prompt_ms": max(round(prompt_ms, 2), 0.01),
            "predicted_n": max(predicted_n, 0),
            "predicted_ms": max(round(gen_ms, 2), 0.01),
        }

        # --- prompt_progress (during prompt eval, not generation) ---
        if not self.had_first_content:
            data["prompt_progress"] = {
                "percent": min(99, int(elapsed_ms / 200)),
            }


# ---------------------------------------------------------------------------
# Proxy helpers
# ---------------------------------------------------------------------------

def _auth_header_name(api_key_header: str) -> str:
    """Header name used to send the backend API key."""
    return api_key_header or "Authorization"


def _auth_header_value(api_key: str, header_name: str) -> str:
    """Value for the backend API key header.

    ``Authorization`` gets the ``Bearer `` scheme every OpenAI-compatible
    provider expects; any other header (``x-api-key``, ``api-key``, ...)
    receives the key verbatim.
    """
    if header_name.lower() == "authorization":
        return f"Bearer {api_key}"
    return api_key


def _build_upstream_request(handler: BaseHTTPRequestHandler, backend_url: str,
                            backend_api_key: str = "",
                            backend_api_key_header: str = "Authorization") -> tuple:
    """Build an upstream request from the incoming handler's request.

    Returns (method, path, headers, body).
    """
    parsed = urllib.parse.urlparse(backend_url)
    path = handler.path

    body = None
    content_length = handler.headers.get("Content-Length")
    if content_length:
        try:
            body = handler.rfile.read(int(content_length))
        except Exception:
            body = None

    skip_headers = {
        "Host", "Connection", "Keep-Alive", "Proxy-Authenticate",
        "Proxy-Authorization", "TE", "Trailer", "Transfer-Encoding",
        "Upgrade", "Content-Length",
    }
    auth_header = _auth_header_name(backend_api_key_header)
    auth_header_lower = auth_header.lower()

    headers = {}
    for key, value in handler.headers.items():
        if key in skip_headers:
            continue
        # A server-side key replaces whatever the browser sent, so a user's
        # own Authorization header never leaks to the provider.
        if backend_api_key and key.lower() == auth_header_lower:
            continue
        headers[key] = value

    if backend_api_key:
        headers[auth_header] = _auth_header_value(backend_api_key, auth_header)

    return handler.command, path, headers, body


def _send_upstream_request(conn: HTTPConnection, method: str, path: str,
                            headers: dict, body: Optional[bytes], backend_url: str) -> None:
    """Send the HTTP request to the upstream."""
    parsed = urllib.parse.urlparse(backend_url)
    is_secure = parsed.scheme == "https"
    default_port = 443 if is_secure else 80
    port = parsed.port or default_port
    host = parsed.hostname or "localhost"

    conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    conn.putheader("Host", f"{host}:{port}" if port != default_port else host)
    for key, value in headers.items():
        conn.putheader(key, value)
    if body is not None:
        conn.putheader("Content-Length", str(len(body)))
    conn.endheaders(body)


def proxy_stream(handler: BaseHTTPRequestHandler, backend_url: str,
                 backend_api_key: str = "",
                 backend_api_key_header: str = "Authorization") -> None:
    """Proxy a request to the backend, optionally transforming SSE streaming."""
    backend_parsed = urllib.parse.urlparse(backend_url)
    is_secure = backend_parsed.scheme == "https"
    port = backend_parsed.port or (443 if is_secure else 80)
    host = backend_parsed.hostname or "localhost"

    method, path, headers, body = _build_upstream_request(
        handler, backend_url, backend_api_key, backend_api_key_header
    )

    try:
        conn = HTTPConnection(host, port, timeout=60)
        conn.connect()
        _send_upstream_request(conn, method, path, headers, body, backend_url)
        response = conn.getresponse()

        content_type = response.getheader("Content-Type", "")
        is_sse = "text/event-stream" in content_type

        # Forward response headers
        handler.send_response(response.status)
        skip_response_headers = {"Transfer-Encoding", "Connection", "Keep-Alive"}
        for key, value in response.getheaders():
            if key not in skip_response_headers:
                handler.send_header(key, value)
        handler.end_headers()

        if is_sse:
            injector = SseTimingInjector()
            _proxy_sse(response, handler, injector)
        else:
            _proxy_raw_bytes(response, handler)

        response.close()
        conn.close()

    except ConnectionRefusedError:
        logger.error("Connection refused: %s", backend_url)
        try:
            handler.send_error(502, "Connection refused — backend may be offline")
        except Exception:
            pass
    except Exception as e:
        logger.error("Proxy error for %s %s: %s", method, path, e)
        try:
            handler.send_error(502, f"Bad Gateway: {e}")
        except Exception:
            pass


def _proxy_raw_bytes(response, handler) -> None:
    """Blindly forward raw bytes (non-streaming responses)."""
    while True:
        chunk = response.read(65536)
        if not chunk:
            break
        try:
            handler.wfile.write(chunk)
            handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            break


def _proxy_sse(response, handler, injector: SseTimingInjector) -> None:
    """Forward SSE line-by-line so each token event reaches the browser
    the instant the backend sends it (no batching)."""
    try:
        while True:
            line = response.readline()
            if not line:
                break
            # Strip trailing newline(s) for processing
            content = line.rstrip(b"\n\r")
            if content:
                transformed = injector.process_line(content)
                handler.wfile.write(transformed + b"\n")
            else:
                # Blank line — important SSE event separator
                handler.wfile.write(b"\n")
            handler.wfile.flush()
    except (BrokenPipeError, ConnectionResetError):
        pass

    # Final definitive timings chunk
    final = injector.build_final_chunk()
    if final:
        try:
            handler.wfile.write(final)
            handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass


# ---------------------------------------------------------------------------
# Static file helpers
# ---------------------------------------------------------------------------

def read_static_file(path: str) -> tuple[Optional[bytes], Optional[str]]:
    """Read a static file from the public directory.

    Returns (content, mime_type) or (None, None) if not found.
    """
    rel_path = posixpath.normpath(path.lstrip("/"))
    abs_path = (PUBLIC_DIR / rel_path).resolve()
    if not str(abs_path).startswith(str(PUBLIC_DIR.resolve())):
        return None, None
    if not abs_path.is_file():
        return None, None
    mime_type, _ = mimetypes.guess_type(str(abs_path))
    if mime_type is None:
        mime_type = "application/octet-stream"
    return abs_path.read_bytes(), mime_type


def handle_static_or_404(handler: BaseHTTPRequestHandler, path: str) -> bool:
    """Try to serve a static file. Returns True if handled."""
    content, mime_type = read_static_file(path)
    if content is None:
        return False
    handler.send_response(HTTPStatus.OK)
    handler.send_header("Content-Type", mime_type)
    handler.send_header("Content-Length", str(len(content)))
    handler.send_header("Cache-Control", "public, max-age=3600")
    handler.end_headers()
    handler.wfile.write(content)
    return True


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

class LlamaWebUIHandler(BaseHTTPRequestHandler):
    """HTTP request handler for llama-webui."""

    backend_url = "http://localhost:8080"
    backend_api_key = ""
    backend_api_key_header = "Authorization"
    props_overrides = {}
    history_store: Optional[HistoryStore] = None
    start_time = time.time()

    def log_message(self, format, *args):
        logger.info("%s - %s", self.client_address[0], format % args)

    # -- CORS --

    def _cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods",
                         "GET, POST, PUT, PATCH, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Max-Age", "86400")

    # -- Routes --

    def do_OPTIONS(self):
        self.send_response(HTTPStatus.NO_CONTENT)
        self._cors_headers()
        self.end_headers()

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/health":
            self._json_response({"status": "ok", "uptime": time.time() - self.start_time})
        elif path == "/props":
            self._handle_props()
        elif path == "/slots":
            self._handle_slots()
        elif path == "/history" or path.startswith("/history/"):
            self._handle_history("GET")
        elif path in ("/favicon.ico", "/cors-proxy"):
            # Quiet stubs. /cors-proxy is llama.cpp's remote-fetch helper (the UI
            # uses it for provider favicons); answering it keeps the browser
            # console clean without proxying arbitrary URLs (SSRF surface).
            # /favicon.ico is only ever probed as a fallback - index.html embeds
            # its own icon as a data: URI.
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
        elif path.startswith("/v1/"):
            proxy_stream(self, self.backend_url,
                         self.backend_api_key, self.backend_api_key_header)
        elif path in ("/", ""):
            if not handle_static_or_404(self, "/index.html"):
                self.send_error(404, "Not Found")
        else:
            if not handle_static_or_404(self, path):
                self.send_error(404, "Not Found")

    def do_HEAD(self):
        """HEAD: run the GET routing but discard everything written after the
        headers (handlers emit bodies only after end_headers)."""
        original_end_headers = self.end_headers
        original_wfile = self.wfile

        class _NullWriter:
            def write(self, data):
                return len(data)

            def writelines(self, datas):
                return sum(len(chunk) for chunk in datas)

            def flush(self):
                pass

            closed = False

        def end_headers_then_suppress():
            original_end_headers()
            self.wfile = _NullWriter()

        self.end_headers = end_headers_then_suppress
        try:
            self.do_GET()
        finally:
            # Restore before connection teardown: socketserver.finish() pokes
            # self.wfile (flush/close), and with keep-alive the next request
            # would otherwise inherit the null writer.
            self.wfile = original_wfile
            self.end_headers = original_end_headers

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/history" or path.startswith("/history/"):
            self._handle_history("POST")
        elif path.startswith("/v1/"):
            proxy_stream(self, self.backend_url,
                         self.backend_api_key, self.backend_api_key_header)
        else:
            self.send_error(404, "Not Found")

    def do_PUT(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/history" or path.startswith("/history/"):
            self._handle_history("PUT")
        elif path.startswith("/v1/"):
            proxy_stream(self, self.backend_url,
                         self.backend_api_key, self.backend_api_key_header)
        else:
            self.send_error(404, "Not Found")

    def do_PATCH(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/history" or path.startswith("/history/"):
            self._handle_history("PATCH")
        elif path.startswith("/v1/"):
            proxy_stream(self, self.backend_url,
                         self.backend_api_key, self.backend_api_key_header)
        else:
            self.send_error(404, "Not Found")

    def do_DELETE(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/history" or path.startswith("/history/"):
            self._handle_history("DELETE")
        elif path.startswith("/v1/"):
            proxy_stream(self, self.backend_url,
                         self.backend_api_key, self.backend_api_key_header)
        else:
            self.send_error(404, "Not Found")

    # -- Endpoint handlers --

    def _handle_props(self):
        props = dict(DEFAULT_PROPS)
        props.update(self.props_overrides)
        if self.history_store is not None:
            # Frontend DatabaseService facade: HTTP-backed storage instead of
            # browser IndexedDB (see server-side.md).
            props["serverPersistence"] = True
        # Try to discover the active model path from backend
        try:
            model_path = self._discover_model_path()
            if model_path:
                props["model_path"] = model_path
        except Exception:
            pass
        # Check query params (for autoload=false usage)
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        if "autoload" in query and query["autoload"][0].lower() == "false":
            pass
        self._json_response(props)

    def _discover_model_path(self) -> Optional[str]:
        """Fetch /v1/models from backend and return the first
        local-path model (or any available model ID)."""
        import urllib.request
        req = urllib.request.Request(self.backend_url + "/v1/models")
        if self.backend_api_key:
            name = _auth_header_name(self.backend_api_key_header)
            req.add_header(name, _auth_header_value(self.backend_api_key, name))
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
        for entry in data.get("data", []):
            mid = entry.get("id", "")
            if mid.startswith("/") or "\\" in mid:
                return mid  # local path
        # fallback: first available model
        for entry in data.get("data", []):
            mid = entry.get("id", "")
            if mid:
                return mid
        return None

    def _handle_slots(self):
        self._json_response([{"id": 0, "is_processing": False}])

    # -- History API (/history/*) --
    #
    # One route per DatabaseService method (see server-side.md). A 200 body is
    # always the method's return value (null for "undefined", {} for void);
    # failures use 4xx/5xx with {"error": msg}, so the frontend adapter stays thin.

    def _handle_history(self, method: str) -> None:
        path = urllib.parse.urlparse(self.path).path
        store = self.history_store
        if store is None:
            self._json_response({"error": "history is disabled"},
                                HTTPStatus.NOT_FOUND)
            return
        try:
            body = self._read_json_body() \
                if method in ("POST", "PUT", "PATCH", "DELETE") else None
            self._route_history(store, method, path, body if body is not None else {})
        except StoreError as e:
            self._json_response({"error": str(e)}, HTTPStatus.BAD_REQUEST)
        except Exception as e:  # noqa: BLE001 — one request must not kill a worker thread
            logger.exception("history error for %s %s", method, path)
            self._json_response({"error": f"internal error: {e}"},
                                HTTPStatus.INTERNAL_SERVER_ERROR)

    def _route_history(self, store: HistoryStore, method: str, path: str,
                       body: dict) -> None:
        parts = [p for p in path[len("/history"):].split("/") if p]
        if not parts:
            self._json_response({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        coll, rest = parts[0], parts[1:]

        if coll == "conversations":
            self._route_conversations(store, method, rest, body)
        elif coll == "messages":
            self._route_messages(store, method, rest, body)
        elif coll == "folders":
            self._route_folders(store, method, rest, body)
        elif coll == "saved-prompts":
            self._route_saved_prompts(store, method, rest, body)
        else:
            self._json_response({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def _route_conversations(self, store, method, parts, body):
        if not parts:
            if method == "GET":
                self._json_response(store.getAllConversations())
            elif method == "POST":
                self._json_response(store.createConversation(
                    body.get("name", ""), body.get("folderId") or None))
            elif method == "DELETE":
                store.deleteAllConversations()
                self._json_response({})
            else:
                self._history_not_found()
            return

        if parts == ["import"]:
            if method == "POST":
                data = body if isinstance(body, list) else body.get("data", [])
                self._json_response(store.importConversations(data))
            else:
                self._history_not_found()
            return

        conv_id = urllib.parse.unquote(parts[0])
        if len(parts) == 1:
            if method == "GET":
                # null == undefined: getConversation may legitimately miss
                self._json_response(store.getConversation(conv_id))
            elif method == "PATCH":
                store.updateConversation(conv_id, body)
                self._json_response({})
            elif method == "DELETE":
                store.deleteConversation(conv_id,
                                         bool(body.get("deleteWithForks")))
                self._json_response({})
            else:
                self._history_not_found()
            return

        if len(parts) == 2:
            sub = parts[1]
            if sub == "messages" and method == "GET":
                self._json_response(store.getConversationMessages(conv_id))
            elif sub == "fork" and method == "POST":
                self._json_response(store.forkConversation(conv_id, body.get("atMessageId"), {
                    "name": body.get("name", ""),
                    "includeAttachments": bool(body.get("includeAttachments")),
                }))
            elif sub == "move" and method == "POST":
                self._json_response({"moved": store.moveConversationToFolder(
                    conv_id, body.get("folderId") or None)})
            elif sub == "current-node" and method == "PUT":
                store.updateCurrentNode(conv_id, body.get("nodeId", ""))
                self._json_response({})
            else:
                self._history_not_found()
            return

        self._history_not_found()

    def _route_messages(self, store, method, parts, body):
        if len(parts) == 1:
            seg = parts[0]
            if method == "POST" and seg == "branch":
                self._json_response(store.createMessageBranch(
                    body.get("message") or {}, body.get("parentId")))
            elif method == "POST" and seg == "root":
                self._json_response({"id": store.createRootMessage(body.get("convId", ""))})
            elif method == "POST" and seg == "system":
                self._json_response(store.createSystemMessage(
                    body.get("convId", ""), body.get("systemPrompt", ""),
                    body.get("parentId")))
            elif method == "PATCH":
                store.updateMessage(seg, body)
                self._json_response({})
            elif method == "DELETE":
                store.deleteMessage(seg)
                self._json_response({})
            else:
                self._history_not_found()
            return

        if len(parts) == 2 and parts[1] == "cascade" and method == "POST":
            self._json_response({"deleted": store.deleteMessageCascading(
                body.get("conversationId", ""), parts[0])})
            return

        self._history_not_found()

    def _route_folders(self, store, method, parts, body):
        if not parts:
            if method == "GET":
                self._json_response(store.getAllFolders())
            elif method == "POST":
                self._json_response(store.createFolder(body.get("name", "")))
            elif method == "DELETE":
                store.deleteAllFolders()
                self._json_response({})
            else:
                self._history_not_found()
            return

        if len(parts) == 1:
            folder_id = urllib.parse.unquote(parts[0])
            if method == "PATCH":
                store.renameFolder(folder_id, body.get("name", ""))
                self._json_response({})
            elif method == "DELETE":
                store.deleteFolder(folder_id)
                self._json_response({})
            else:
                self._history_not_found()
            return

        self._history_not_found()

    def _route_saved_prompts(self, store, method, parts, body):
        if not parts:
            if method == "GET":
                self._json_response(store.getAllSavedPrompts())
            elif method == "POST":
                self._json_response(store.createSavedPrompt(
                    body.get("name", ""), body.get("content", "")))
            else:
                self._history_not_found()
            return

        if len(parts) == 1:
            prompt_id = urllib.parse.unquote(parts[0])
            if method == "PATCH":
                if "name" in body:
                    store.renameSavedPrompt(prompt_id, body.get("name") or "")
                if "content" in body:
                    store.setSavedPromptContent(prompt_id, body.get("content") or "")
                self._json_response({})
            elif method == "DELETE":
                store.deleteSavedPrompt(prompt_id)
                self._json_response({})
            else:
                self._history_not_found()
            return

        self._history_not_found()

    def _history_not_found(self):
        self._json_response({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def _read_json_body(self):
        """Read and parse the request body as JSON; None when absent/invalid."""
        content_length = self.headers.get("Content-Length")
        if not content_length:
            return None
        try:
            raw = self.rfile.read(int(content_length))
            return json.loads(raw.decode("utf-8")) if raw else None
        except (ValueError, UnicodeDecodeError):
            return None

    # -- Helpers --

    def _json_response(self, data, status=HTTPStatus.OK):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self._cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def create_handler(backend_url: str, backend_api_key: str = "",
                   backend_api_key_header: str = "Authorization",
                   history_store: Optional[HistoryStore] = None,
                   **props_overrides):
    """Factory to create a handler class with configured backend_url."""
    return type(
        "ConfiguredHandler",
        (LlamaWebUIHandler,),
        {
            "backend_url": backend_url,
            "backend_api_key": backend_api_key,
            "backend_api_key_header": backend_api_key_header,
            "history_store": history_store,
            "props_overrides": props_overrides,
        },
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="llama-webui: Standalone frontend for any OpenAI-compatible LLM backend"
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("LLAMA_WEBUI_HOST", "127.0.0.1"),
        help="Host to bind to (default: 127.0.0.1, env: LLAMA_WEBUI_HOST)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("LLAMA_WEBUI_PORT", "3000")),
        help="Listen port (default: 3000, env: LLAMA_WEBUI_PORT)",
    )
    parser.add_argument(
        "--backend",
        default=os.environ.get("LLAMA_WEBUI_BACKEND", "http://localhost:8080"),
        help="Backend API URL (default: http://localhost:8080, env: LLAMA_WEBUI_BACKEND)",
    )
    parser.add_argument(
        "--vision",
        action="store_true",
        default=os.environ.get("LLAMA_WEBUI_VISION", "").lower() in ("1", "true", "yes"),
        help="Enable vision modality support",
    )
    parser.add_argument(
        "--audio",
        action="store_true",
        default=os.environ.get("LLAMA_WEBUI_AUDIO", "").lower() in ("1", "true", "yes"),
        help="Enable audio modality support",
    )
    parser.add_argument(
        "--backend-api-key",
        default=os.environ.get("LLAMA_WEBUI_BACKEND_API_KEY", ""),
        help="API key for the backend, kept server-side "
             "(env: LLAMA_WEBUI_BACKEND_API_KEY)",
    )
    parser.add_argument(
        "--backend-api-key-header",
        default=os.environ.get("LLAMA_WEBUI_BACKEND_API_KEY_HEADER", "Authorization"),
        help="Header used to send --backend-api-key. Authorization gets "
             "'Bearer <key>'; any other header gets the key verbatim "
             "(default: Authorization, env: LLAMA_WEBUI_BACKEND_API_KEY_HEADER)",
    )
    parser.add_argument(
        "--ctx-size",
        type=int,
        default=int(os.environ.get("LLAMA_WEBUI_CTX_SIZE", "8192")),
        help="Default context size (default: 8192, env: LLAMA_WEBUI_CTX_SIZE)",
    )
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("LLAMA_WEBUI_DATA_DIR", "conversation_data"),
        help="Directory for server-side conversation history (SQLite). "
             "Enabled by default; in Docker, bind-mount this path. "
             "(default: conversation_data, env: LLAMA_WEBUI_DATA_DIR)",
    )
    parser.add_argument(
        "--no-history",
        action="store_true",
        default=os.environ.get("LLAMA_WEBUI_NO_HISTORY", "").lower() in ("1", "true", "yes"),
        help="Disable server-side history: chats stay in each browser's "
             "IndexedDB (env: LLAMA_WEBUI_NO_HISTORY)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        default=os.environ.get("LLAMA_WEBUI_VERBOSE", "").lower() in ("1", "true", "yes"),
        help="Verbose logging",
    )

    args = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Server-side history (SQLite). Enabled by default; on failure we exit
    # loudly — silently running without the DB would look like empty history.
    history_store = None
    if args.no_history or not args.data_dir.strip():
        logger.info("History: disabled — chats stay in each browser's IndexedDB")
    else:
        try:
            history_store = HistoryStore(args.data_dir)
        except (OSError, sqlite3.Error) as e:
            logger.error("Cannot use history directory %r: %s", args.data_dir, e)
            logger.error("Choose a writable --data-dir, or pass --no-history.")
            sys.exit(1)

    props_overrides = {
        "modalities": {"vision": args.vision, "audio": args.audio},
        "default_generation_settings": {
            **DEFAULT_PROPS["default_generation_settings"],
            "n_ctx": args.ctx_size,
        },
    }

    handler_class = create_handler(
        backend_url=args.backend.rstrip("/"),
        backend_api_key=args.backend_api_key.strip(),
        backend_api_key_header=args.backend_api_key_header.strip(),
        history_store=history_store,
        **props_overrides,
    )

    try:
        server = ThreadingHTTPServer((args.host, args.port), handler_class)
    except OSError as e:
        logger.critical("Cannot listen on http://%s:%d — %s. Pick another --port, or free the port.",
                        args.host, args.port, e.strerror or e)
        sys.exit(1)

    logger.info("llama-webui %s starting on http://%s:%d", __version__, args.host, args.port)
    logger.info("Proxying /v1/* to backend: %s", args.backend)
    logger.info("Modalities: vision=%s, audio=%s", args.vision, args.audio)
    if history_store is not None:
        logger.info("History: server-side SQLite in %s (any device shares it)",
                    history_store.path.parent)
    else:
        logger.info("History: disabled (/history not served, browser IndexedDB only)")
    if args.backend_api_key.strip():
        logger.info("Backend API key: configured (sent as %s)",
                    _auth_header_name(args.backend_api_key_header.strip()))
    else:
        logger.info("Backend API key: none (forwarding client credentials)")
    logger.info("Context size: %d", args.ctx_size)
    logger.info("SSE timing injection: enabled")
    logger.info("Open http://%s:%d in your browser", args.host, args.port)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()
