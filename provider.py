"""OpenAI-, Anthropic- and Gemini-compatible gateway for Kaggle AI Studio.

The gateway exposes one model catalog through three wire protocols:

* ``/v1/chat/completions``  (OpenAI Chat Completions)
* ``/v1/messages``          (Anthropic Messages / Claude)
* ``/v1beta/models/...``    (Google Gemini generateContent / streamGenerateContent)

Every request is authenticated with an API key generated from the dashboard or
with ``python3 manage.py create-key``.  Only a hash of each key is stored.

The actual model execution is delegated to a backend object supplied by
``app.py`` (see :func:`register`).  The backend yields a small unified event
stream, which the protocol adapters in this module translate back into the
format expected by each SDK.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import os
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

DEFAULT_BASE_URL = "https://llm.riau.ai"
KEY_PREFIX = "sk-rio-"
DEFAULT_MAX_TOKENS = int(os.getenv("PROVIDER_MAX_TOKENS", "16384"))

CAPABILITY_LABELS = {
    "tools": "Tools",
    "thinking": "Thinking",
    "vision": "Vision",
    "embedding": "Embedding",
    "decision": "Decision",
}
CAPABILITY_DESCRIPTIONS = {
    "tools": "Function/tool calling — native atau fallback instruksi JSON.",
    "thinking": "Reasoning effort (low/medium/high) dan reasoning_content.",
    "vision": "Input gambar/video dari katalog (inputModalities Kaggle).",
    "embedding": "Belum diekspos sebagai endpoint oleh gateway ini.",
    "decision": "Label kapabilitas; belum ada endpoint khusus.",
}


def capability_map(entry: dict[str, Any]) -> dict[str, bool | None]:
    raw = entry.get("capabilities")
    return {
        key: (bool(raw.get(key)) if isinstance(raw, dict) and raw.get(key) is not None else None)
        for key in CAPABILITY_LABELS
    }

STREAM_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}

logger = logging.getLogger("kaggle-ai-studio.provider")


def admin_configured() -> bool:
    return bool(os.getenv("ADMIN_TOKEN", "").strip())


def admin_allowed(request: Request) -> bool:
    """Return True when the request may use admin/privileged endpoints.

    With ``ADMIN_TOKEN`` set, the token must be sent as ``X-Admin-Token`` (or
    as a bearer token).  Without it, only direct loopback/private-network
    requests are accepted, never requests that arrived through a reverse
    proxy.  Browser requests additionally have to be same-origin, which stops
    a malicious website from creating API keys on a locally running app.
    """
    expected = os.getenv("ADMIN_TOKEN", "").strip()
    provided = request.headers.get("x-admin-token", "").strip()
    if not provided:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            provided = auth[7:].strip()
    if expected:
        return secrets.compare_digest(provided, expected)

    # Behind a reverse proxy the client address is the proxy; require a token.
    if request.headers.get("x-forwarded-for"):
        return False

    origin = request.headers.get("origin")
    if origin:
        host = (request.headers.get("host") or "").lower()
        if not host or origin.rstrip("/").lower() not in (
            f"http://{host}",
            f"https://{host}",
        ):
            return False

    client = request.client.host if request.client else ""
    try:
        address = ipaddress.ip_address(client)
    except ValueError:
        return False
    return address.is_loopback or address.is_private


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def new_secret() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(36)


def estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    # Cheap approximation used only for /countTokens and message_start.
    return max(1, (len(text) + 3) // 4)


def content_text(content: Any) -> str:
    """Flatten an OpenAI-style content value (string or block list) to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(part for part in parts if part)
    return ""


def estimate_content_tokens(content: Any) -> int:
    if isinstance(content, list):
        total = 0
        for block in content:
            if isinstance(block, dict) and block.get("type") in (
                "image",
                "image_url",
                "input_image",
            ):
                total += 258
            else:
                total += estimate_text_tokens(content_text([block]))
        return total
    return estimate_text_tokens(content_text(content))


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 2
    for message in messages:
        total += 4
        total += estimate_text_tokens(str(message.get("role") or ""))
        total += estimate_content_tokens(message.get("content"))
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            total += estimate_text_tokens(json.dumps(tool_calls, ensure_ascii=False))
    return total


def clamp_tokens(value: Any) -> int:
    try:
        amount = int(value)
    except (TypeError, ValueError):
        amount = 2048
    return max(16, min(amount, DEFAULT_MAX_TOKENS))


def normalize_stop(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return [value] if value else None
    if isinstance(value, (list, tuple)):
        stops = [str(item) for item in value if str(item)]
        return stops or None
    return None


def _safe_json_object(value: str) -> dict[str, Any]:
    try:
        parsed = json.loads(value or "{}")
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {"value": parsed}


# ---------------------------------------------------------------------------
# API key storage
# ---------------------------------------------------------------------------


class KeyStore:
    def __init__(self, db_path: str | os.PathLike[str]) -> None:
        self.db_path = str(db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def ensure_schema(self) -> None:
        with self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS api_keys (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    prefix TEXT NOT NULL,
                    key_hash TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    last_used_at TEXT,
                    expires_at TEXT,
                    revoked_at TEXT,
                    request_count INTEGER NOT NULL DEFAULT 0,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_api_keys_hash ON api_keys(key_hash);
                """
            )

    def create(self, name: str, expires_in_days: int | None = None) -> tuple[str, dict[str, Any]]:
        secret = new_secret()
        created = utcnow()
        expires = (
            iso(created + timedelta(days=int(expires_in_days)))
            if expires_in_days
            else None
        )
        display = secret[: len(KEY_PREFIX) + 6] + "…"
        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO api_keys
                    (name, prefix, key_hash, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (name, display, token_hash(secret), iso(created), expires),
            )
            row = conn.execute(
                "SELECT * FROM api_keys WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
        return secret, self.public_row(row)

    def find(self, token: str) -> sqlite3.Row | None:
        with self._connection() as conn:
            return conn.execute(
                "SELECT * FROM api_keys WHERE key_hash = ?", (token_hash(token),)
            ).fetchone()

    def get(self, key_id: int) -> sqlite3.Row | None:
        with self._connection() as conn:
            return conn.execute(
                "SELECT * FROM api_keys WHERE id = ?", (key_id,)
            ).fetchone()

    def revoke(self, key_id: int) -> bool:
        with self._connection() as conn:
            cursor = conn.execute(
                "UPDATE api_keys SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
                (iso(utcnow()), key_id),
            )
            return cursor.rowcount > 0

    def mark_used(self, key_id: int) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                UPDATE api_keys
                   SET last_used_at = ?, request_count = request_count + 1
                 WHERE id = ?
                """,
                (iso(utcnow()), key_id),
            )

    def add_usage(
        self,
        key_id: int,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> None:
        if not key_id:
            return
        with self._connection() as conn:
            conn.execute(
                """
                UPDATE api_keys
                   SET prompt_tokens = prompt_tokens + ?,
                       completion_tokens = completion_tokens + ?,
                       cost_usd = cost_usd + ?
                 WHERE id = ?
                """,
                (
                    int(prompt_tokens or 0),
                    int(completion_tokens or 0),
                    float(cost_usd or 0),
                    key_id,
                ),
            )

    def list(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM api_keys ORDER BY id DESC"
            ).fetchall()
        return [self.public_row(row) for row in rows]

    def counts(self) -> tuple[int, int]:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS total,
                       SUM(CASE WHEN revoked_at IS NULL
                                 AND (expires_at IS NULL OR expires_at > ?)
                                THEN 1 ELSE 0 END) AS active
                  FROM api_keys
                """,
                (iso(utcnow()),),
            ).fetchone()
        return int(row["total"] or 0), int(row["active"] or 0)

    @staticmethod
    def public_row(row: sqlite3.Row | None) -> dict[str, Any]:
        if row is None:
            return {}
        expires = parse_dt(row["expires_at"])
        expired = bool(expires and expires <= utcnow())
        return {
            "id": row["id"],
            "name": row["name"],
            "prefix": row["prefix"],
            "created_at": row["created_at"],
            "last_used_at": row["last_used_at"],
            "expires_at": row["expires_at"],
            "revoked_at": row["revoked_at"],
            "request_count": row["request_count"],
            "prompt_tokens": row["prompt_tokens"],
            "completion_tokens": row["completion_tokens"],
            "tokens": row["prompt_tokens"] + row["completion_tokens"],
            "cost_usd": round(float(row["cost_usd"] or 0), 8),
            "active": not row["revoked_at"] and not expired,
            "expired": expired,
        }


# ---------------------------------------------------------------------------
# Protocol errors
# ---------------------------------------------------------------------------


class GatewayError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        *,
        error_type: str = "invalid_request_error",
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.error_type = error_type
        self.code = code


def _gemini_status(status: int) -> str:
    return {
        400: "INVALID_ARGUMENT",
        401: "UNAUTHENTICATED",
        403: "PERMISSION_DENIED",
        404: "NOT_FOUND",
        429: "RESOURCE_EXHAUSTED",
        500: "INTERNAL",
        502: "UNAVAILABLE",
        503: "UNAVAILABLE",
    }.get(status, "INTERNAL")


def _anthropic_error_type(status: int, error_type: str) -> str:
    if status == 401:
        return "authentication_error"
    if status == 403:
        return "permission_error"
    if status == 404:
        return "not_found_error"
    if status == 429:
        return "rate_limit_error"
    if status >= 500:
        return "api_error"
    if error_type in ("invalid_request_error", "authentication_error"):
        return error_type
    return "invalid_request_error"


def error_payload(
    protocol: str,
    status: int,
    message: str,
    *,
    error_type: str = "invalid_request_error",
    code: str | None = None,
) -> dict[str, Any]:
    if protocol == "anthropic":
        return {
            "type": "error",
            "error": {
                "type": _anthropic_error_type(status, error_type),
                "message": message,
            },
        }
    if protocol == "gemini":
        return {
            "error": {
                "code": status,
                "message": message,
                "status": _gemini_status(status),
            }
        }
    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": None,
            "code": code,
        }
    }


# ---------------------------------------------------------------------------
# Unified responses
# ---------------------------------------------------------------------------


def _collect(events: Iterator[dict[str, Any]]) -> dict[str, Any]:
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tools: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    error: str | None = None
    error_status = 500
    for event in events:
        kind = event.get("type")
        if kind == "text":
            text_parts.append(str(event.get("text") or ""))
        elif kind == "reasoning":
            reasoning_parts.append(str(event.get("text") or ""))
        elif kind == "tool_call":
            index = int(event.get("index") or 0)
            slot = tools.setdefault(
                index, {"id": None, "name": None, "arguments": ""}
            )
            if event.get("id"):
                slot["id"] = str(event["id"])
            if event.get("name"):
                slot["name"] = str(event["name"])
            if event.get("arguments"):
                slot["arguments"] += str(event["arguments"])
        elif kind == "usage":
            usage = {
                "prompt_tokens": int(event.get("prompt_tokens") or 0),
                "completion_tokens": int(event.get("completion_tokens") or 0),
                "cost_usd": float(event.get("cost_usd") or 0),
                "latency_ms": int(event.get("latency_ms") or 0),
            }
        elif kind == "done":
            finish_reason = str(event.get("finish_reason") or "stop")
        elif kind == "error":
            error = str(event.get("message") or "Terjadi kesalahan.")
            error_status = int(event.get("status") or 500)
    return {
        "text": "".join(text_parts),
        "reasoning": "".join(reasoning_parts),
        "tools": [tools[index] for index in sorted(tools) if tools[index]["name"]],
        "usage": usage,
        "finish_reason": finish_reason or ("tool_calls" if tools else "stop"),
        "error": error,
        "error_status": error_status,
    }


def _raise_for_error(result: dict[str, Any]) -> None:
    if result.get("error"):
        raise GatewayError(
            int(result.get("error_status") or 500),
            str(result["error"]),
        )


# ---------------------------------------------------------------------------
# Reasoning controls
# ---------------------------------------------------------------------------

_REASONING_LEVELS = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "default": "medium",
    "high": "high",
    "max": "high",
    "xhigh": "high",
}


def _reasoning_level(value: Any) -> str | None:
    return _REASONING_LEVELS.get(str(value or "").strip().lower())


def _anthropic_reasoning_effort(body: dict[str, Any]) -> str | None:
    """Map Claude's native thinking controls onto a backend effort level."""
    output = body.get("output_config") or body.get("outputConfig")
    if isinstance(output, dict):
        effort = _reasoning_level(output.get("effort"))
        if effort:
            return effort
    thinking = body.get("thinking")
    if not isinstance(thinking, dict):
        return None
    if str(thinking.get("type") or "").strip().lower() in ("disabled", "none"):
        return None
    budget = thinking.get("budget_tokens")
    try:
        budget = int(budget)
    except (TypeError, ValueError):
        return "medium"
    if budget <= 0:
        return None
    if budget <= 2048:
        return "low"
    if budget <= 8192:
        return "medium"
    return "high"


def _gemini_thinking(body: dict[str, Any]) -> tuple[str | None, bool]:
    """Return ``(effort, include_thoughts)`` from Gemini's thinkingConfig."""
    config = body.get("generationConfig") or body.get("generation_config") or {}
    if not isinstance(config, dict):
        return None, False
    thinking = config.get("thinkingConfig") or config.get("thinking_config") or {}
    if not isinstance(thinking, dict):
        return None, False
    include = bool(
        thinking.get("includeThoughts") or thinking.get("include_thoughts")
    )
    effort = _reasoning_level(
        thinking.get("thinkingLevel") or thinking.get("thinking_level")
    )
    if effort:
        return effort, include
    budget = thinking.get("thinkingBudget")
    if budget is None:
        budget = thinking.get("thinking_budget")
    try:
        budget = int(budget) if budget is not None else None
    except (TypeError, ValueError):
        budget = None
    if budget is None or budget == 0:
        return None, include
    if budget < 0:
        return "medium", include
    if budget <= 2048:
        return "low", include
    if budget <= 8192:
        return "medium", include
    return "high", include


# ---------------------------------------------------------------------------
# OpenAI adapter
# ---------------------------------------------------------------------------


def _normalize_openai_messages(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise GatewayError(400, "Field 'messages' wajib berisi minimal satu pesan.")
    messages: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user")
        if role == "developer":
            role = "system"
        if role not in {"system", "user", "assistant", "tool"}:
            raise GatewayError(400, f"Role pesan tidak didukung: {role}")
        message: dict[str, Any] = {"role": role}
        if "content" in item:
            message["content"] = item["content"]
        for key in (
            "name",
            "tool_calls",
            "tool_call_id",
            "reasoning_content",
        ):
            if item.get(key) is not None:
                message[key] = item[key]
        messages.append(message)
    if not messages:
        raise GatewayError(400, "Tidak ada pesan yang bisa diproses.")
    return messages


def _openai_stream(
    events: Iterator[dict[str, Any]],
    model: str,
    include_usage: bool,
) -> Iterator[str]:
    completion_id = "chatcmpl-" + uuid.uuid4().hex
    created = int(time.time())
    opened_tools: set[int] = set()
    usage: dict[str, Any] = {}
    finish_reason: str | None = None

    def chunk(delta: dict[str, Any], finish: str | None = None) -> str:
        payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {"index": 0, "delta": delta, "finish_reason": finish}
            ],
        }
        return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"

    yield chunk({"role": "assistant", "content": ""})

    for event in events:
        kind = event.get("type")
        if kind == "text":
            text = str(event.get("text") or "")
            if text:
                yield chunk({"content": text})
        elif kind == "reasoning":
            text = str(event.get("text") or "")
            if text:
                yield chunk({"reasoning_content": text})
        elif kind == "tool_call":
            index = int(event.get("index") or 0)
            function: dict[str, Any] = {}
            if event.get("name"):
                function["name"] = str(event["name"])
            if event.get("arguments") is not None:
                function["arguments"] = str(event.get("arguments") or "")
            call: dict[str, Any] = {
                "index": index,
                "function": function,
            }
            if index not in opened_tools:
                opened_tools.add(index)
                call["id"] = str(event.get("id") or f"call_{uuid.uuid4().hex[:24]}")
                call["type"] = "function"
            yield chunk({"tool_calls": [call]})
        elif kind == "usage":
            usage = {
                "prompt_tokens": int(event.get("prompt_tokens") or 0),
                "completion_tokens": int(event.get("completion_tokens") or 0),
                "total_tokens": int(event.get("prompt_tokens") or 0)
                + int(event.get("completion_tokens") or 0),
                "cost_usd": float(event.get("cost_usd") or 0),
            }
        elif kind == "ping":
            yield ": ping\n\n"
        elif kind == "error":
            yield "data: " + json.dumps(
                error_payload(
                    "openai",
                    int(event.get("status") or 500),
                    str(event.get("message") or "Terjadi kesalahan."),
                    code=event.get("code"),
                ),
                ensure_ascii=False,
            ) + "\n\n"
            return
        elif kind == "done":
            finish_reason = str(event.get("finish_reason") or "stop")

    if finish_reason is None or (finish_reason == "stop" and opened_tools):
        finish_reason = "tool_calls" if opened_tools else "stop"
    yield chunk({}, finish_reason)
    if include_usage and usage:
        yield "data: " + json.dumps(
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [],
                "usage": usage,
            },
            ensure_ascii=False,
        ) + "\n\n"
    yield "data: [DONE]\n\n"


def _openai_response(result: dict[str, Any], model: str) -> dict[str, Any]:
    _raise_for_error(result)
    tools = result.get("tools") or []
    message: dict[str, Any] = {
        "role": "assistant",
        "content": result.get("text") or "",
    }
    if result.get("reasoning"):
        message["reasoning_content"] = result["reasoning"]
    if tools:
        message["tool_calls"] = [
            {
                "id": tool.get("id") or f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {
                    "name": tool.get("name") or "tool",
                    "arguments": tool.get("arguments") or "{}",
                },
            }
            for tool in tools
        ]
        message["content"] = result.get("text") or None
    finish_reason = result.get("finish_reason") or "stop"
    if tools and finish_reason not in ("tool_calls", "length", "content_filter"):
        finish_reason = "tool_calls"
    usage = result.get("usage") or {}
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
                "logprobs": None,
            }
        ],
        "usage": {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "total_tokens": int(usage.get("prompt_tokens") or 0)
            + int(usage.get("completion_tokens") or 0),
            "cost_usd": float(usage.get("cost_usd") or 0),
        },
        "system_fingerprint": "kas-gateway",
    }


# ---------------------------------------------------------------------------
# Anthropic / Claude adapter
# ---------------------------------------------------------------------------


def _as_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [block for block in content if isinstance(block, dict)]
    return []


def _anthropic_image_url(block: dict[str, Any]) -> str | None:
    source = block.get("source")
    if not isinstance(source, dict):
        return None
    if source.get("type") == "base64":
        media_type = source.get("media_type") or "image/png"
        data = source.get("data") or ""
        return f"data:{media_type};base64,{data}" if data else None
    if source.get("type") == "url":
        return source.get("url")
    return None


def _anthropic_user_content(blocks: list[dict[str, Any]]) -> Any:
    texts: list[str] = []
    images: list[str] = []
    for block in blocks:
        kind = block.get("type")
        if kind == "text":
            texts.append(str(block.get("text") or ""))
        elif kind == "image":
            url = _anthropic_image_url(block)
            if url:
                images.append(url)
    if not images:
        return "\n".join(text for text in texts if text)
    parts: list[dict[str, Any]] = [
        {"type": "text", "text": text} for text in texts if text
    ]
    parts.extend(
        {"type": "image_url", "image_url": {"url": url}} for url in images
    )
    return parts


def anthropic_messages(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        raise GatewayError(400, "Field 'messages' harus berupa array.")
    messages: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user")
        blocks = _as_blocks(item.get("content"))
        if role == "assistant":
            texts: list[str] = []
            reasoning: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in blocks:
                kind = block.get("type")
                if kind == "text":
                    texts.append(str(block.get("text") or ""))
                elif kind == "thinking":
                    reasoning.append(str(block.get("thinking") or ""))
                elif kind == "tool_use":
                    tool_input = block.get("input")
                    if isinstance(tool_input, str):
                        try:
                            tool_input = json.loads(tool_input)
                        except ValueError:
                            tool_input = {}
                    if not isinstance(tool_input, dict):
                        tool_input = {}
                    tool_calls.append(
                        {
                            "id": str(block.get("id") or f"toolu_{uuid.uuid4().hex[:24]}"),
                            "type": "function",
                            "function": {
                                "name": str(block.get("name") or "tool"),
                                "arguments": json.dumps(
                                    tool_input, ensure_ascii=False
                                ),
                            },
                        }
                    )
            message: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text for text in texts if text),
            }
            if reasoning:
                message["reasoning_content"] = "\n".join(
                    part for part in reasoning if part
                )
            if tool_calls:
                message["tool_calls"] = tool_calls
            messages.append(message)
        elif role == "user":
            tool_messages: list[dict[str, Any]] = []
            user_blocks: list[dict[str, Any]] = []
            for block in blocks:
                kind = block.get("type")
                if kind == "tool_result":
                    tool_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(block.get("tool_use_id") or ""),
                            "content": content_text(block.get("content"))
                            or json.dumps(
                                block.get("content"), ensure_ascii=False
                            ),
                        }
                    )
                elif kind == "text" and str(block.get("text") or "").strip():
                    user_blocks.append(block)
                elif kind == "image":
                    user_blocks.append(block)
            messages.extend(tool_messages)
            content = _anthropic_user_content(user_blocks)
            if content_text(content).strip() or isinstance(content, list):
                messages.append({"role": "user", "content": content})
        else:
            # "system" is normally a top-level field; tolerate it here.
            text = content_text(item.get("content"))
            if text.strip():
                messages.append({"role": "system", "content": text})
    if not messages:
        raise GatewayError(400, "Tidak ada pesan yang bisa diproses.")
    return messages


def _anthropic_system(value: Any) -> str | None:
    if isinstance(value, str):
        return value or None
    if isinstance(value, list):
        texts = [
            str(block.get("text") or "")
            for block in value
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "\n".join(text for text in texts if text) or None
    return None


def _anthropic_tools(value: Any) -> list[dict[str, Any]] | None:
    if not isinstance(value, list) or not value:
        return None
    tools: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        if item.get("type") not in (None, "custom"):
            continue
        function: dict[str, Any] = {
            "name": str(item["name"]),
            "parameters": item.get("input_schema")
            or {"type": "object", "properties": {}},
        }
        if item.get("description"):
            function["description"] = str(item["description"])
        tools.append({"type": "function", "function": function})
    return tools or None


def _anthropic_tool_choice(value: Any) -> Any:
    if not isinstance(value, dict):
        return None
    kind = value.get("type")
    if kind == "auto":
        return "auto"
    if kind == "any":
        return "required"
    if kind == "none":
        return "none"
    if kind == "tool" and value.get("name"):
        return {"type": "function", "function": {"name": str(value["name"])}}
    return None


def _anthropic_stop_reason(finish: str | None, has_tools: bool) -> str:
    if has_tools or finish == "tool_calls":
        return "tool_use"
    if finish == "length":
        return "max_tokens"
    if finish in ("content_filter", "safety"):
        return "refusal"
    return "end_turn"


def _anthropic_response(result: dict[str, Any], model: str) -> dict[str, Any]:
    _raise_for_error(result)
    content: list[dict[str, Any]] = []
    if result.get("reasoning"):
        content.append(
            {
                "type": "thinking",
                "thinking": result["reasoning"],
                "signature": "",
            }
        )
    if result.get("text"):
        content.append({"type": "text", "text": result["text"]})
    for tool in result.get("tools") or []:
        content.append(
            {
                "type": "tool_use",
                "id": tool.get("id") or f"toolu_{uuid.uuid4().hex[:24]}",
                "name": tool.get("name") or "tool",
                "input": _safe_json_object(tool.get("arguments") or "{}"),
            }
        )
    if not content:
        content.append({"type": "text", "text": ""})
    usage = result.get("usage") or {}
    return {
        "id": "msg_" + uuid.uuid4().hex,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": _anthropic_stop_reason(
            result.get("finish_reason"), bool(result.get("tools"))
        ),
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
    }


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _anthropic_stream(
    events: Iterator[dict[str, Any]],
    model: str,
    request_messages: list[dict[str, Any]],
) -> Iterator[str]:
    message_id = "msg_" + uuid.uuid4().hex
    prompt_tokens = estimate_messages_tokens(request_messages)
    yield _sse_event(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": prompt_tokens, "output_tokens": 0},
            },
        },
    )

    next_index = 0
    current: dict[str, Any] | None = None
    emitted_block = False
    has_tools = False
    finish_reason: str | None = None
    output_chars = 0
    usage: dict[str, Any] = {}

    def start_block(index: int, block: dict[str, Any]) -> str:
        return _sse_event(
            "content_block_start",
            {"type": "content_block_start", "index": index, "content_block": block},
        )

    for event in events:
        kind = event.get("type")
        if kind == "text":
            text = str(event.get("text") or "")
            if not text:
                continue
            if current is None or current["kind"] != "text":
                if current is not None:
                    yield _sse_event(
                        "content_block_stop",
                        {"type": "content_block_stop", "index": current["index"]},
                    )
                current = {"kind": "text", "index": next_index}
                next_index += 1
                emitted_block = True
                yield start_block(current["index"], {"type": "text", "text": ""})
            output_chars += len(text)
            yield _sse_event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": current["index"],
                    "delta": {"type": "text_delta", "text": text},
                },
            )
        elif kind == "reasoning":
            text = str(event.get("text") or "")
            if not text:
                continue
            if current is None or current["kind"] != "thinking":
                if current is not None:
                    yield _sse_event(
                        "content_block_stop",
                        {"type": "content_block_stop", "index": current["index"]},
                    )
                current = {"kind": "thinking", "index": next_index}
                next_index += 1
                emitted_block = True
                yield start_block(
                    current["index"], {"type": "thinking", "thinking": ""}
                )
            output_chars += len(text)
            yield _sse_event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": current["index"],
                    "delta": {"type": "thinking_delta", "thinking": text},
                },
            )
        elif kind == "tool_call":
            tool_index = int(event.get("index") or 0)
            is_same = (
                current is not None
                and current["kind"] == "tool"
                and current["tool_index"] == tool_index
            )
            if not is_same:
                if current is not None:
                    yield _sse_event(
                        "content_block_stop",
                        {"type": "content_block_stop", "index": current["index"]},
                    )
                current = {
                    "kind": "tool",
                    "index": next_index,
                    "tool_index": tool_index,
                    "name": str(event.get("name") or "tool"),
                }
                next_index += 1
                emitted_block = True
                has_tools = True
                yield start_block(
                    current["index"],
                    {
                        "type": "tool_use",
                        "id": str(event.get("id") or f"toolu_{uuid.uuid4().hex[:24]}"),
                        "name": current["name"],
                        "input": {},
                    },
                )
            arguments = event.get("arguments")
            if arguments:
                yield _sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": current["index"],
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": str(arguments),
                        },
                    },
                )
        elif kind == "ping":
            yield _sse_event("ping", {"type": "ping"})
        elif kind == "usage":
            usage = event
        elif kind == "done":
            finish_reason = str(event.get("finish_reason") or "stop")
        elif kind == "error":
            if current is not None:
                yield _sse_event(
                    "content_block_stop",
                    {"type": "content_block_stop", "index": current["index"]},
                )
                current = None
            yield _sse_event(
                "error",
                error_payload(
                    "anthropic",
                    int(event.get("status") or 500),
                    str(event.get("message") or "Terjadi kesalahan."),
                ),
            )
            return

    if current is not None:
        yield _sse_event(
            "content_block_stop",
            {"type": "content_block_stop", "index": current["index"]},
        )
        current = None
    if not emitted_block:
        yield start_block(0, {"type": "text", "text": ""})
        yield _sse_event(
            "content_block_stop", {"type": "content_block_stop", "index": 0}
        )

    output_tokens = int(usage.get("completion_tokens") or 0)
    if not output_tokens:
        output_tokens = max(1, (output_chars + 3) // 4)
    yield _sse_event(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": _anthropic_stop_reason(finish_reason, has_tools),
                "stop_sequence": None,
            },
            "usage": {"output_tokens": output_tokens},
        },
    )
    yield _sse_event("message_stop", {"type": "message_stop"})


# ---------------------------------------------------------------------------
# Gemini adapter
# ---------------------------------------------------------------------------


def _gemini_parts(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, dict):
        return []
    return [part for part in content.get("parts") or [] if isinstance(part, dict)]


def _gemini_image_url(part: dict[str, Any]) -> str | None:
    inline = part.get("inlineData") or part.get("inline_data")
    if isinstance(inline, dict) and inline.get("data"):
        mime = inline.get("mimeType") or inline.get("mime_type") or "image/png"
        return f"data:{mime};base64,{inline['data']}"
    file_data = part.get("fileData") or part.get("file_data")
    if isinstance(file_data, dict):
        return file_data.get("fileUri") or file_data.get("file_uri")
    return None


THOUGHT_SIGNATURE_MARKER = "__mpthought__"


def _thought_signature(call_id: Any) -> str | None:
    """Extract the Gemini thought signature embedded in a Model Proxy tool id.

    Kaggle's Model Proxy encodes Gemini ``thoughtSignature`` values in the
    OpenAI tool-call id as ``call_... __mpthought__ <signature>``.  Native
    Gemini clients need the signature on the functionCall part, otherwise the
    next turn is rejected with "Function call is missing a thought_signature".
    """
    if not isinstance(call_id, str) or THOUGHT_SIGNATURE_MARKER not in call_id:
        return None
    signature = call_id.split(THOUGHT_SIGNATURE_MARKER, 1)[1].strip()
    return signature or None


def _gemini_tool_call_id(signature: Any) -> str:
    call_id = f"call_{uuid.uuid4().hex[:24]}"
    if isinstance(signature, str) and signature.strip():
        return f"{call_id}{THOUGHT_SIGNATURE_MARKER}{signature.strip()}"
    return call_id


def _gemini_system(value: Any) -> str | None:
    if isinstance(value, str):
        return value or None
    if isinstance(value, dict):
        texts = [
            str(part.get("text") or "")
            for part in _gemini_parts(value)
            if part.get("text")
        ]
        return "\n".join(texts) or None
    return None


def gemini_messages(body: dict[str, Any]) -> list[dict[str, Any]]:
    contents = body.get("contents")
    if not isinstance(contents, list) or not contents:
        raise GatewayError(400, "Field 'contents' wajib berisi minimal satu item.")
    messages: list[dict[str, Any]] = []
    system = _gemini_system(
        body.get("systemInstruction") or body.get("system_instruction")
    )
    if system:
        messages.append({"role": "system", "content": system})

    pending_calls: dict[str, list[str]] = {}
    for content in contents:
        if not isinstance(content, dict):
            continue
        role = str(content.get("role") or "user")
        parts = _gemini_parts(content)
        if role == "model":
            texts: list[str] = []
            thoughts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for part in parts:
                if part.get("text") is not None:
                    text = str(part.get("text") or "")
                    if part.get("thought"):
                        thoughts.append(text)
                    else:
                        texts.append(text)
                function_call = part.get("functionCall") or part.get("function_call")
                if isinstance(function_call, dict) and function_call.get("name"):
                    signature = part.get("thoughtSignature") or part.get(
                        "thought_signature"
                    )
                    call_id = _gemini_tool_call_id(signature)
                    name = str(function_call["name"])
                    pending_calls.setdefault(name, []).append(call_id)
                    arguments = function_call.get("args")
                    tool_calls.append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(
                                    arguments or {}, ensure_ascii=False
                                ),
                            },
                        }
                    )
            message: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text for text in texts if text),
            }
            if thoughts:
                message["reasoning_content"] = "\n".join(
                    thought for thought in thoughts if thought
                )
            if tool_calls:
                message["tool_calls"] = tool_calls
            messages.append(message)
        else:
            tool_messages: list[dict[str, Any]] = []
            user_blocks: list[dict[str, Any]] = []
            for part in parts:
                function_response = part.get("functionResponse") or part.get(
                    "function_response"
                )
                if isinstance(function_response, dict) and function_response.get("name"):
                    name = str(function_response["name"])
                    ids = pending_calls.get(name) or []
                    call_id = ids.pop(0) if ids else f"call_{name}"
                    response = function_response.get("response")
                    tool_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": json.dumps(
                                response if response is not None else {},
                                ensure_ascii=False,
                            ),
                        }
                    )
                    continue
                if part.get("text") is not None:
                    user_blocks.append(
                        {"type": "text", "text": str(part.get("text") or "")}
                    )
                elif part.get("inlineData") or part.get("inline_data") or part.get(
                    "fileData"
                ) or part.get("file_data"):
                    url = _gemini_image_url(part)
                    if url:
                        user_blocks.append(
                            {"type": "image_url", "image_url": {"url": url}}
                        )
            messages.extend(tool_messages)
            if user_blocks:
                if any(block.get("type") == "image_url" for block in user_blocks):
                    messages.append({"role": "user", "content": user_blocks})
                else:
                    text = "\n".join(
                        str(block.get("text") or "")
                        for block in user_blocks
                        if block.get("type") == "text"
                    )
                    if text.strip():
                        messages.append({"role": "user", "content": text})
    if not messages:
        raise GatewayError(400, "Tidak ada konten yang bisa diproses.")
    return messages


def _gemini_tools(value: Any) -> list[dict[str, Any]] | None:
    if not isinstance(value, list) or not value:
        return None
    tools: list[dict[str, Any]] = []
    for group in value:
        if not isinstance(group, dict):
            continue
        declarations = group.get("functionDeclarations") or group.get(
            "function_declarations"
        )
        if not isinstance(declarations, list):
            continue
        for declaration in declarations:
            if not isinstance(declaration, dict) or not declaration.get("name"):
                continue
            function: dict[str, Any] = {
                "name": str(declaration["name"]),
                "parameters": declaration.get("parameters")
                or declaration.get("parametersJsonSchema")
                or {"type": "object", "properties": {}},
            }
            if declaration.get("description"):
                function["description"] = str(declaration["description"])
            tools.append({"type": "function", "function": function})
    return tools or None


def _gemini_tool_choice(body: dict[str, Any]) -> Any:
    config = body.get("toolConfig") or body.get("tool_config")
    if not isinstance(config, dict):
        return None
    calling = config.get("functionCallingConfig") or config.get(
        "function_calling_config"
    )
    if not isinstance(calling, dict):
        return None
    mode = str(calling.get("mode") or "AUTO").upper()
    if mode == "NONE":
        return "none"
    if mode == "ANY":
        names = calling.get("allowedFunctionNames") or calling.get(
            "allowed_function_names"
        )
        if isinstance(names, list) and len(names) == 1:
            return {"type": "function", "function": {"name": str(names[0])}}
        return "required"
    return "auto"


def _gemini_finish(reason: str | None) -> str:
    if reason == "length":
        return "MAX_TOKENS"
    if reason in ("content_filter", "safety"):
        return "SAFETY"
    return "STOP"


def _gemini_usage(usage: dict[str, Any]) -> dict[str, Any]:
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    return {
        "promptTokenCount": prompt,
        "candidatesTokenCount": completion,
        "totalTokenCount": prompt + completion,
    }


def _gemini_response(result: dict[str, Any], model: str) -> dict[str, Any]:
    _raise_for_error(result)
    parts: list[dict[str, Any]] = []
    if result.get("reasoning"):
        parts.append({"text": result["reasoning"], "thought": True})
    if result.get("text"):
        parts.append({"text": result["text"]})
    for tool in result.get("tools") or []:
        part: dict[str, Any] = {
            "functionCall": {
                "name": tool.get("name") or "tool",
                "args": _safe_json_object(tool.get("arguments") or "{}"),
            }
        }
        signature = _thought_signature(tool.get("id"))
        if signature:
            part["thoughtSignature"] = signature
        parts.append(part)
    if not parts:
        parts.append({"text": ""})
    return {
        "candidates": [
            {
                "content": {"parts": parts, "role": "model"},
                "finishReason": _gemini_finish(result.get("finish_reason")),
                "index": 0,
                "safetyRatings": [],
            }
        ],
        "usageMetadata": _gemini_usage(result.get("usage") or {}),
        "modelVersion": model,
    }


def _gemini_chunks(
    events: Iterator[dict[str, Any]],
    model: str,
) -> Iterator[dict[str, Any]]:
    tools: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    emitted_text = False
    for event in events:
        kind = event.get("type")
        if kind == "text":
            text = str(event.get("text") or "")
            if text:
                emitted_text = True
                yield {
                    "candidates": [
                        {
                            "content": {
                                "parts": [{"text": text}],
                                "role": "model",
                            },
                            "index": 0,
                        }
                    ]
                }
        elif kind == "reasoning":
            text = str(event.get("text") or "")
            if text:
                emitted_text = True
                yield {
                    "candidates": [
                        {
                            "content": {
                                "parts": [{"text": text, "thought": True}],
                                "role": "model",
                            },
                            "index": 0,
                        }
                    ]
                }
        elif kind == "tool_call":
            index = int(event.get("index") or 0)
            slot = tools.setdefault(
                index, {"id": None, "name": None, "arguments": ""}
            )
            if event.get("id"):
                slot["id"] = str(event["id"])
            if event.get("name"):
                slot["name"] = str(event["name"])
            if event.get("arguments"):
                slot["arguments"] += str(event["arguments"])
        elif kind == "usage":
            usage = event
        elif kind == "ping":
            yield {"_ping": True}
        elif kind == "done":
            finish_reason = str(event.get("finish_reason") or "stop")
        elif kind == "error":
            raise GatewayError(
                int(event.get("status") or 500),
                str(event.get("message") or "Terjadi kesalahan."),
            )

    parts: list[dict[str, Any]] = []
    for index in sorted(tools):
        tool = tools[index]
        if not tool.get("name"):
            continue
        part: dict[str, Any] = {
            "functionCall": {
                "name": tool["name"],
                "args": _safe_json_object(tool.get("arguments") or "{}"),
            }
        }
        signature = _thought_signature(tool.get("id"))
        if signature:
            part["thoughtSignature"] = signature
        parts.append(part)
    if not parts and not emitted_text:
        parts.append({"text": ""})
    candidate: dict[str, Any] = {
        "finishReason": _gemini_finish(finish_reason),
        "index": 0,
        "safetyRatings": [],
    }
    if parts:
        candidate["content"] = {"parts": parts, "role": "model"}
    yield {
        "candidates": [candidate],
        "usageMetadata": _gemini_usage(usage),
        "modelVersion": model,
    }


def _gemini_sse(events: Iterator[dict[str, Any]], model: str) -> Iterator[str]:
    try:
        for chunk in _gemini_chunks(events, model):
            if chunk.get("_ping"):
                yield ": ping\n\n"
            else:
                yield "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"
    except GatewayError as exc:
        yield "data: " + json.dumps(
            error_payload("gemini", exc.status, exc.message), ensure_ascii=False
        ) + "\n\n"


# ---------------------------------------------------------------------------
# Gateway registration
# ---------------------------------------------------------------------------


def register(
    app: FastAPI,
    backend: Any,
    *,
    db_path: str | os.PathLike[str],
    base_url: str = DEFAULT_BASE_URL,
) -> None:
    store = KeyStore(db_path)
    store.ensure_schema()
    base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
    total_keys, _ = store.counts()
    if total_keys == 0:
        logger.info(
            "Provider gateway aktif di %s — belum ada token API. "
            "Buat dengan: python3 manage.py create-key \"nama\"",
            base_url,
        )

    def model_count() -> int:
        try:
            return len(backend.list_models())
        except Exception:  # noqa: BLE001
            return 0

    def admin_denied() -> JSONResponse:
        return JSONResponse(
            {
                "detail": (
                    "Kunci admin diperlukan. Set ADMIN_TOKEN di server, atau "
                    "buat token lewat terminal: python3 manage.py create-key "
                    "--name 'laptop'."
                )
            },
            status_code=401,
        )

    def protocol_for(request: Request) -> str:
        path = request.url.path
        if path.startswith("/v1beta"):
            return "gemini"
        if path.startswith("/v1/messages"):
            return "anthropic"
        if request.headers.get("anthropic-version") or (
            request.headers.get("x-api-key") and not request.headers.get("authorization")
        ):
            return "anthropic"
        if request.headers.get("x-goog-api-key") or request.query_params.get("key"):
            return "gemini"
        return "openai"

    def extract_token(request: Request) -> str:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        for header in ("x-api-key", "x-goog-api-key", "api-key"):
            value = request.headers.get(header)
            if value:
                return value.strip()
        return (request.query_params.get("key") or "").strip()

    def authenticate(request: Request) -> dict[str, Any] | None:
        if os.getenv("PROVIDER_ALLOW_ANONYMOUS", "").lower() in (
            "1",
            "true",
            "yes",
        ):
            return {"id": 0, "name": "anonymous"}
        token = extract_token(request)
        if not token:
            total, _ = store.counts()
            hint = (
                " Belum ada token: buat dengan `python3 manage.py create-key`."
                if total == 0
                else ""
            )
            raise GatewayError(
                401,
                "API key tidak ditemukan. Kirim header Authorization: Bearer "
                "<token>, x-api-key, atau x-goog-api-key." + hint,
                error_type="authentication_error",
                code="invalid_api_key",
            )
        row = store.find(token)
        if row is None:
            raise GatewayError(
                401,
                "API key tidak valid.",
                error_type="authentication_error",
                code="invalid_api_key",
            )
        if row["revoked_at"]:
            raise GatewayError(
                401,
                "API key sudah dicabut.",
                error_type="authentication_error",
                code="invalid_api_key",
            )
        expires = parse_dt(row["expires_at"])
        if expires and expires <= utcnow():
            raise GatewayError(
                401,
                "API key sudah kedaluwarsa.",
                error_type="authentication_error",
                code="invalid_api_key",
            )
        store.mark_used(int(row["id"]))
        public = store.public_row(row)
        public["_id"] = row["id"]
        return public

    def instrument(
        events: Iterator[dict[str, Any]], key_id: int
    ) -> Iterator[dict[str, Any]]:
        usage: dict[str, Any] = {}
        try:
            for event in events:
                if event.get("type") == "usage":
                    usage = event
                yield event
        finally:
            if key_id:
                store.add_usage(
                    key_id,
                    int(usage.get("prompt_tokens") or 0),
                    int(usage.get("completion_tokens") or 0),
                    float(usage.get("cost_usd") or 0),
                )

    def resolve_or_error(value: Any) -> dict[str, Any]:
        name = str(value or "").strip()
        entry = backend.resolve_model(name) if name else backend.default_model()
        if entry is None:
            raise GatewayError(
                404,
                f"Model tidak dikenal: {name or '(kosong)'}. Lihat GET /v1/models.",
                error_type="invalid_request_error",
                code="model_not_found",
            )
        return entry

    def quota_guard() -> None:
        message = None
        try:
            message = backend.quota_error()
        except Exception:  # noqa: BLE001
            message = None
        if message:
            raise GatewayError(
                429,
                message,
                error_type="rate_limit_error",
                code="insufficient_quota",
            )

    async def json_body(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            raise GatewayError(400, "Body harus berupa JSON yang valid.")
        if not isinstance(body, dict):
            raise GatewayError(400, "Body JSON harus berupa object.")
        return body

    def build_request(
        body: dict[str, Any],
        messages: list[dict[str, Any]],
        entry: dict[str, Any],
        kind: str,
        key: dict[str, Any],
        *,
        max_tokens: Any = None,
        temperature: Any = None,
        top_p: Any = None,
        stop: Any = None,
        tools: Any = None,
        tool_choice: Any = None,
        reasoning_effort: Any = None,
        include_thoughts: Any = None,
    ) -> dict[str, Any]:
        effort = str(reasoning_effort or "").strip().lower()
        if effort not in {"low", "medium", "high"}:
            effort = ""
        return {
            "model": entry["slug"],
            "messages": messages,
            "max_tokens": clamp_tokens(max_tokens),
            "temperature": temperature,
            "top_p": top_p,
            "stop": normalize_stop(stop),
            "tools": tools or None,
            "tool_choice": tool_choice,
            "reasoning_effort": effort or None,
            "include_thoughts": bool(include_thoughts),
            "_kind": kind,
            "_api_key_id": int(key.get("_id") or key.get("id") or 0),
        }

    # -- protocol error handler -------------------------------------------

    @app.exception_handler(GatewayError)
    async def gateway_error_handler(  # type: ignore[no-untyped-def]
        request: Request, exc: GatewayError
    ) -> JSONResponse:
        if request.url.path.startswith("/api/"):
            return JSONResponse({"detail": exc.message}, status_code=exc.status)
        return JSONResponse(
            error_payload(
                protocol_for(request),
                exc.status,
                exc.message,
                error_type=exc.error_type,
                code=exc.code,
            ),
            status_code=exc.status,
        )

    # -- model discovery ---------------------------------------------------

    def openai_model(entry: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": entry["slug"],
            "object": "model",
            "created": 1735689600,
            "owned_by": entry.get("provider") or "kaggle",
            "name": entry.get("name") or entry["slug"],
            "metadata": {
                "provider": entry.get("provider"),
                "reasoning": bool(entry.get("reasoning")),
                "available_locally": entry.get("available"),
            },
            "capabilities": capability_map(entry),
        }

    def anthropic_model(entry: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "model",
            "id": entry["slug"],
            "display_name": entry.get("name") or entry["slug"],
            "created_at": "2025-01-01T00:00:00Z",
            "capabilities": capability_map(entry),
        }

    def gemini_model(entry: dict[str, Any]) -> dict[str, Any]:
        return {
            "name": "models/" + entry["slug"],
            "displayName": entry.get("name") or entry["slug"],
            "description": (
                f"{entry.get('provider') or 'Kaggle'} · akses lewat "
                "Kaggle AI Studio gateway"
            ),
            "inputTokenLimit": 1_000_000,
            "outputTokenLimit": DEFAULT_MAX_TOKENS,
            "supportedGenerationMethods": [
                "generateContent",
                "streamGenerateContent",
                "countTokens",
            ],
            "version": entry.get("version_slug") or entry["slug"],
            "capabilities": capability_map(entry),
        }

    @app.get("/v1/models", tags=["OpenAI", "Anthropic"])
    async def list_models(request: Request) -> JSONResponse:  # type: ignore[no-untyped-def]
        authenticate(request)
        models = backend.list_models()
        if protocol_for(request) == "anthropic":
            return JSONResponse(
                {
                    "data": [anthropic_model(entry) for entry in models],
                    "has_more": False,
                    "first_id": models[0]["slug"] if models else None,
                    "last_id": models[-1]["slug"] if models else None,
                }
            )
        return JSONResponse(
            {
                "object": "list",
                "data": [openai_model(entry) for entry in models],
            }
        )

    @app.get("/v1/models/{model_id:path}", tags=["OpenAI", "Anthropic"])
    async def get_model(model_id: str, request: Request) -> JSONResponse:  # type: ignore[no-untyped-def]
        authenticate(request)
        entry = resolve_or_error(model_id)
        if protocol_for(request) == "anthropic":
            return JSONResponse(anthropic_model(entry))
        return JSONResponse(openai_model(entry))

    @app.get("/v1beta/models", tags=["Gemini"])
    async def gemini_list_models(request: Request) -> JSONResponse:  # type: ignore[no-untyped-def]
        authenticate(request)
        return JSONResponse(
            {"models": [gemini_model(entry) for entry in backend.list_models()]}
        )

    @app.get("/v1beta/models/{model_id:path}", tags=["Gemini"])
    async def gemini_get_model(model_id: str, request: Request) -> JSONResponse:  # type: ignore[no-untyped-def]
        authenticate(request)
        name = model_id[7:] if model_id.startswith("models/") else model_id
        entry = resolve_or_error(name)
        return JSONResponse(gemini_model(entry))

    # -- OpenAI chat completions ------------------------------------------

    async def openai_chat(request: Request) -> StreamingResponse | JSONResponse:  # type: ignore[no-untyped-def]
        key = authenticate(request)
        body = await json_body(request)
        messages = _normalize_openai_messages(body.get("messages"))
        entry = resolve_or_error(body.get("model"))
        quota_guard()
        request_data = build_request(
            body,
            messages,
            entry,
            "api-openai",
            key,
            max_tokens=body.get("max_tokens")
            or body.get("max_completion_tokens")
            or body.get("max_output_tokens"),
            temperature=body.get("temperature"),
            top_p=body.get("top_p"),
            stop=body.get("stop"),
            tools=body.get("tools"),
            tool_choice=body.get("tool_choice"),
            reasoning_effort=body.get("reasoning_effort")
            or (body.get("reasoning") or {}).get("effort")
            if isinstance(body.get("reasoning"), dict)
            else body.get("reasoning_effort"),
        )
        events = instrument(backend.stream(request_data), request_data["_api_key_id"])
        if body.get("stream"):
            return StreamingResponse(
                _openai_stream(
                    events,
                    entry["slug"],
                    bool((body.get("stream_options") or {}).get("include_usage")),
                ),
                media_type="text/event-stream",
                headers=STREAM_HEADERS,
            )
        result = await run_in_threadpool(_collect, events)
        return JSONResponse(_openai_response(result, entry["slug"]))

    @app.post("/v1/chat/completions", tags=["OpenAI"])
    async def openai_chat_route(request: Request):  # type: ignore[no-untyped-def]
        return await openai_chat(request)

    @app.post("/v1beta/openai/chat/completions", tags=["OpenAI", "Gemini"])
    async def gemini_openai_chat_route(request: Request):  # type: ignore[no-untyped-def]
        return await openai_chat(request)

    @app.get("/v1beta/openai/models", tags=["OpenAI", "Gemini"])
    async def gemini_openai_models(request: Request) -> JSONResponse:  # type: ignore[no-untyped-def]
        authenticate(request)
        return JSONResponse(
            {
                "object": "list",
                "data": [openai_model(entry) for entry in backend.list_models()],
            }
        )

    # -- Anthropic messages ------------------------------------------------

    async def anthropic_create(request: Request):  # type: ignore[no-untyped-def]
        key = authenticate(request)
        body = await json_body(request)
        messages = anthropic_messages(body.get("messages"))
        system = _anthropic_system(body.get("system"))
        if system:
            messages.insert(0, {"role": "system", "content": system})
        entry = resolve_or_error(body.get("model"))
        quota_guard()
        request_data = build_request(
            body,
            messages,
            entry,
            "api-anthropic",
            key,
            max_tokens=body.get("max_tokens"),
            temperature=body.get("temperature"),
            top_p=body.get("top_p"),
            stop=body.get("stop_sequences"),
            tools=_anthropic_tools(body.get("tools")),
            tool_choice=_anthropic_tool_choice(body.get("tool_choice")),
            reasoning_effort=_anthropic_reasoning_effort(body),
        )
        events = instrument(backend.stream(request_data), request_data["_api_key_id"])
        if body.get("stream"):
            return StreamingResponse(
                _anthropic_stream(events, entry["slug"], messages),
                media_type="text/event-stream",
                headers=STREAM_HEADERS,
            )
        result = await run_in_threadpool(_collect, events)
        return JSONResponse(_anthropic_response(result, entry["slug"]))

    @app.post("/v1/messages", tags=["Anthropic"])
    async def anthropic_messages_route(request: Request):  # type: ignore[no-untyped-def]
        return await anthropic_create(request)

    @app.post("/v1/messages/count_tokens", tags=["Anthropic"])
    async def anthropic_count_tokens(request: Request) -> JSONResponse:  # type: ignore[no-untyped-def]
        authenticate(request)
        body = await json_body(request)
        messages = anthropic_messages(body.get("messages"))
        system = _anthropic_system(body.get("system"))
        if system:
            messages.insert(0, {"role": "system", "content": system})
        return JSONResponse({"input_tokens": estimate_messages_tokens(messages)})

    # -- Gemini generateContent -------------------------------------------

    async def gemini_action(model_path: str, request: Request):  # type: ignore[no-untyped-def]
        key = authenticate(request)
        if ":" not in model_path:
            raise GatewayError(404, "Aksi Gemini tidak dikenal.")
        raw_model, action = model_path.rsplit(":", 1)
        if raw_model.startswith("models/"):
            raw_model = raw_model[7:]
        entry = resolve_or_error(raw_model)
        body = await json_body(request)

        if action == "countTokens":
            messages = gemini_messages(body)
            return JSONResponse(
                {"totalTokens": estimate_messages_tokens(messages)}
            )
        if action not in ("generateContent", "streamGenerateContent"):
            raise GatewayError(404, f"Aksi Gemini tidak didukung: {action}")

        messages = gemini_messages(body)
        config = body.get("generationConfig") or body.get("generation_config") or {}
        if not isinstance(config, dict):
            config = {}
        reasoning_effort, include_thoughts = _gemini_thinking(body)
        quota_guard()
        request_data = build_request(
            body,
            messages,
            entry,
            "api-gemini",
            key,
            max_tokens=config.get("maxOutputTokens")
            or config.get("max_output_tokens"),
            temperature=config.get("temperature"),
            top_p=config.get("topP") or config.get("top_p"),
            stop=config.get("stopSequences") or config.get("stop_sequences"),
            tools=_gemini_tools(body.get("tools")),
            tool_choice=_gemini_tool_choice(body),
            reasoning_effort=reasoning_effort,
            include_thoughts=include_thoughts,
        )
        events = instrument(backend.stream(request_data), request_data["_api_key_id"])

        if action == "streamGenerateContent":
            if (request.query_params.get("alt") or "").lower() == "sse":
                return StreamingResponse(
                    _gemini_sse(events, entry["slug"]),
                    media_type="text/event-stream",
                    headers=STREAM_HEADERS,
                )
            chunks = await run_in_threadpool(lambda: list(_gemini_chunks(events, entry["slug"])))
            return JSONResponse(chunks)

        result = await run_in_threadpool(_collect, events)
        return JSONResponse(_gemini_response(result, entry["slug"]))

    @app.post("/v1beta/models/{model_path:path}", tags=["Gemini"])
    async def gemini_action_route(model_path: str, request: Request):  # type: ignore[no-untyped-def]
        return await gemini_action(model_path, request)

    # -- provider dashboard/admin -----------------------------------------

    @app.get("/api/provider/info", tags=["Provider"])
    def provider_info(request: Request) -> dict[str, Any]:
        models = backend.list_models()
        total_keys, active_keys = store.counts()
        configured = admin_configured()
        return {
            "name": "Kaggle AI Studio Gateway",
            "base_url": base_url,
            "model_count": len(models),
            "example_model": models[0]["slug"] if models else None,
            "key_prefix": KEY_PREFIX,
            "max_tokens": DEFAULT_MAX_TOKENS,
            "remote_fallback": bool(
                getattr(backend, "remote_fallback_enabled", lambda: False)()
            ),
            "admin": {
                "configured": configured,
                "local_open": admin_allowed(request),
                "hint": (
                    "Kirim header X-Admin-Token sesuai ADMIN_TOKEN."
                    if configured
                    else "Set ADMIN_TOKEN untuk akses admin dari domain publik."
                ),
            },
            "keys": {"total": total_keys, "active": active_keys},
            "capabilities": [
                {
                    "key": key,
                    "name": label,
                    "description": CAPABILITY_DESCRIPTIONS[key],
                    "supported": any(
                        capability_map(model).get(key) is True for model in models
                    ),
                    "models": sum(
                        1
                        for model in models
                        if capability_map(model).get(key) is True
                    ),
                    "total": len(models),
                }
                for key, label in CAPABILITY_LABELS.items()
            ],
            "protocols": {
                "openai": {
                    "chat": "/v1/chat/completions",
                    "models": "/v1/models",
                },
                "anthropic": {
                    "messages": "/v1/messages",
                    "count_tokens": "/v1/messages/count_tokens",
                    "models": "/v1/models",
                },
                "gemini": {
                    "generate": "/v1beta/models/{model}:generateContent",
                    "stream": "/v1beta/models/{model}:streamGenerateContent?alt=sse",
                    "models": "/v1beta/models",
                },
            },
        }

    @app.get("/api/provider/keys", tags=["Provider"])
    def provider_keys(request: Request):  # type: ignore[no-untyped-def]
        if not admin_allowed(request):
            return admin_denied()
        total, active = store.counts()
        return {"keys": store.list(), "total": total, "active": active}

    @app.post("/api/provider/keys", tags=["Provider"])
    async def provider_create_key(request: Request):  # type: ignore[no-untyped-def]
        if not admin_allowed(request):
            return admin_denied()
        body = await json_body(request)
        name = str(body.get("name") or "API key").strip()[:100] or "API key"
        try:
            days = int(body.get("expires_in_days") or 0)
        except (TypeError, ValueError):
            days = 0
        days = max(0, min(days, 3650)) or None
        secret, item = store.create(name, days)
        return JSONResponse({"key": secret, "item": item}, status_code=201)

    @app.post("/api/provider/keys/{key_id}/rotate", tags=["Provider"])
    def provider_rotate_key(key_id: int, request: Request):  # type: ignore[no-untyped-def]
        if not admin_allowed(request):
            return admin_denied()
        row = store.get(key_id)
        if row is None:
            return JSONResponse({"detail": "Token tidak ditemukan."}, status_code=404)
        store.revoke(key_id)
        secret, item = store.create(row["name"], None)
        return {"key": secret, "item": item}

    @app.delete("/api/provider/keys/{key_id}", tags=["Provider"])
    def provider_revoke_key(key_id: int, request: Request):  # type: ignore[no-untyped-def]
        if not admin_allowed(request):
            return admin_denied()
        if not store.revoke(key_id):
            return JSONResponse(
                {"detail": "Token tidak ditemukan atau sudah dicabut."},
                status_code=404,
            )
        return {"ok": True, "id": key_id}
