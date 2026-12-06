"""Kaggle AI Studio — dashboard and LLM provider gateway.

The app talks to the same Kaggle Model Proxy used by the official
`kaggle-benchmarks` library and exposes the full model catalog through
OpenAI, Anthropic and Gemini compatible endpoints (see ``provider.py``).

It provides:

* a token-authenticated LLM gateway at ``/v1/...`` and ``/v1beta/...``,
* a streaming multi-model chat UI and benchmark runner,
* live quota tracking (daily $10 / monthly $100 by default),
* automatic refresh of the short-lived Model Proxy token.

Run with:  python app.py   (listens on 0.0.0.0:8000)
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import html
import io
from collections import deque
import json
import logging
import os
import queue
import re
import sqlite3
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import openai
import uvicorn
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:  # optional dependency, listed in requirements.txt
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - .env support is optional
    load_dotenv = None  # type: ignore[assignment]

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
DATA_DIR = APP_DIR / "data"
VENDOR_DIR = APP_DIR / "vendor"
DOCS_PATH = APP_DIR / "docs" / "API.md"
DB_PATH = DATA_DIR / "studio.db"
CREDENTIALS_PATH = DATA_DIR / "credentials.json"
KAGGLE_TOKEN_PATH = DATA_DIR / "kaggle_access_token"

DATA_DIR.mkdir(parents=True, exist_ok=True)

# Load data/.env or the project .env before the provider reads its settings.
if load_dotenv is not None:
    load_dotenv(APP_DIR / ".env")
    load_dotenv(DATA_DIR / ".env")

import provider as provider_gateway  # noqa: E402  (needs .env loaded first)

PUBLIC_BASE_URL = (
    os.getenv("PUBLIC_BASE_URL") or os.getenv("PROVIDER_BASE_URL") or "https://llm.riau.ai"
).rstrip("/")

# An optional Kaggle API access token (KGAT_...) can be supplied by placing it
# in data/kaggle_access_token.  Both SDK lookup paths are pointed at that file
# so it takes precedence over the notebook's own credentials.  The token is
# never echoed by any API endpoint.
if KAGGLE_TOKEN_PATH.exists():
    _token_file = str(KAGGLE_TOKEN_PATH)
    os.environ["KAGGLE_API_TOKEN"] = _token_file
    os.environ["KAGGLE_API_V1_TOKEN"] = _token_file

# The vendored copy of kaggle-benchmarks is imported from here.  Keeping it
# inside the app makes the project self-contained and pins the exact version
# that was tested.
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

# kaggle-benchmarks reads these at import time.  They are only used to build
# the module-level convenience objects; the app always passes an explicit
# model and fresh credentials to each run.
os.environ.setdefault("LLM_DEFAULT", "google/gemini-3.5-flash-lite")
os.environ.setdefault("LLM_DEFAULT_EVAL", "google/gemini-3.5-flash-lite")
os.environ.setdefault("LLMS_AVAILABLE", "google/gemini-3.5-flash-lite")
# Use the in-memory client: the app stores its own results in SQLite and does
# not need kaggle-benchmarks to write .task.json / .run.json files.
os.environ.setdefault("BENCHMARK_MODE", "TESTING")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("kaggle-ai-studio")

APP_VERSION = "1.1.0"
DEFAULT_MONTHLY_BUDGET = 100.0
DEFAULT_DAILY_BUDGET = 10.0
MAX_CHAT_TOKENS = 8192
MAX_BENCHMARK_MODELS = 5
MODEL_PROBE_TTL = timedelta(hours=24)
TOKEN_REFRESH_MARGIN = timedelta(minutes=15)


# ---------------------------------------------------------------------------
# Small utilities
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


def sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def cost_from_usage(usage: Any) -> float:
    """Return the Model Proxy cost in USD from an OpenAI usage object."""
    if usage is None:
        return 0.0
    cost = getattr(usage, "cost", None)
    if cost is None:
        extra = getattr(usage, "model_extra", None) or {}
        cost = extra.get("cost")
    if isinstance(cost, dict):
        return (
            float(cost.get("input_tokens_cost_nanodollars", 0) or 0)
            + float(cost.get("output_tokens_cost_nanodollars", 0) or 0)
        ) / 1_000_000_000
    return 0.0


def usage_tokens(usage: Any) -> tuple[int, int]:
    if usage is None:
        return 0, 0
    return int(getattr(usage, "prompt_tokens", 0) or 0), int(
        getattr(usage, "completion_tokens", 0) or 0
    )


def friendly_error(exc: Exception) -> str:
    if isinstance(exc, openai.NotFoundError):
        return (
            "Model ini tidak tersedia untuk kuota Anda. Pilih model lain di "
            "halaman Models; daftar yang tersedia bisa berubah."
        )
    if isinstance(exc, openai.AuthenticationError):
        return (
            "Token Kaggle Model Proxy kedaluwarsa atau tidak valid. "
            "Klik Refresh di kanan atas untuk membuat token baru."
        )
    if isinstance(exc, openai.RateLimitError):
        return (
            "Kuota harian/bulanan atau rate limit tercapai. Cek kartu kuota "
            "di Dashboard, lalu coba lagi setelah reset."
        )
    if isinstance(exc, openai.APITimeoutError):
        return "Permintaan ke Kaggle Model Proxy timeout. Coba lagi."
    if isinstance(exc, openai.BadRequestError):
        return f"Permintaan ditolak oleh Model Proxy: {str(exc)[:500]}"
    return str(exc)[:800]


# ---------------------------------------------------------------------------
# SQLite storage
# ---------------------------------------------------------------------------


def db_connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def init_db() -> None:
    with db_connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                kind TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                cost_usd REAL NOT NULL DEFAULT 0,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'ok',
                detail TEXT,
                api_key_id INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts);

            CREATE TABLE IF NOT EXISTS benchmark_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                task_id TEXT NOT NULL,
                task_name TEXT NOT NULL,
                model TEXT NOT NULL,
                passed INTEGER NOT NULL DEFAULT 0,
                cost_usd REAL NOT NULL DEFAULT 0,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                output TEXT,
                error TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_benchmark_ts ON benchmark_runs(ts);

            CREATE TABLE IF NOT EXISTS model_status (
                slug TEXT PRIMARY KEY,
                available INTEGER,
                checked_at TEXT,
                error TEXT,
                input_rate REAL,
                output_rate REAL,
                latency_ms INTEGER,
                input_tokens INTEGER,
                output_tokens INTEGER
            );

            CREATE TABLE IF NOT EXISTS kaggle_workers (
                model_slug TEXT PRIMARY KEY,
                worker_id TEXT NOT NULL,
                ready INTEGER NOT NULL DEFAULT 0,
                last_seen REAL NOT NULL,
                started_at REAL NOT NULL
            );
            """
        )
        # Migration for databases created before the provider gateway existed.
        columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(requests)")
        }
        if "api_key_id" not in columns:
            conn.execute("ALTER TABLE requests ADD COLUMN api_key_id INTEGER")


_db_lock = threading.Lock()


def record_request(
    kind: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd: float,
    latency_ms: int,
    status: str = "ok",
    detail: str | None = None,
    api_key_id: int | None = None,
) -> None:
    with _db_lock:
        conn = db_connect()
        try:
            conn.execute(
                """
                INSERT INTO requests
                  (ts, kind, model, prompt_tokens, completion_tokens, cost_usd,
                   latency_ms, status, detail, api_key_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    iso(utcnow()),
                    kind,
                    model,
                    int(prompt_tokens or 0),
                    int(completion_tokens or 0),
                    float(cost_usd or 0),
                    int(latency_ms or 0),
                    status,
                    (detail or "")[:1200],
                    api_key_id,
                ),
            )
            conn.commit()
        finally:
            conn.close()


def record_benchmark(
    task_id: str,
    task_name: str,
    model: str,
    passed: bool,
    cost_usd: float,
    latency_ms: int,
    output: str | None,
    error: str | None,
) -> None:
    with _db_lock, db_connect() as conn:
        conn.execute(
            """
            INSERT INTO benchmark_runs
              (ts, task_id, task_name, model, passed, cost_usd, latency_ms,
               output, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                iso(utcnow()),
                task_id,
                task_name,
                model,
                1 if passed else 0,
                float(cost_usd or 0),
                int(latency_ms or 0),
                (output or "")[:4000],
                (error or "")[:2000] or None,
            ),
        )


def usage_summary() -> dict[str, Any]:
    now = utcnow()
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    month_start = today_start.replace(day=1)

    with db_connect() as conn:
        def totals(since: datetime) -> dict[str, Any]:
            row = conn.execute(
                """
                SELECT COUNT(*) AS requests,
                       COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                       COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                       COALESCE(SUM(cost_usd), 0) AS cost_usd
                FROM requests WHERE ts >= ?
                """,
                (iso(since),),
            ).fetchone()
            return {
                "requests": row["requests"],
                "tokens": row["prompt_tokens"] + row["completion_tokens"],
                "cost_usd": round(row["cost_usd"], 8),
            }

        by_model = [
            dict(row)
            for row in conn.execute(
                """
                SELECT model, COUNT(*) AS requests,
                       COALESCE(SUM(cost_usd), 0) AS cost_usd,
                       COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS tokens
                FROM requests WHERE ts >= ?
                GROUP BY model ORDER BY cost_usd DESC, requests DESC
                """,
                (iso(month_start),),
            ).fetchall()
        ]
        recent = [
            dict(row)
            for row in conn.execute(
                """
                SELECT ts, kind, model, prompt_tokens, completion_tokens,
                       cost_usd, latency_ms, status
                FROM requests ORDER BY id DESC LIMIT 12
                """
            ).fetchall()
        ]
        bench = conn.execute(
            """
            SELECT COUNT(*) AS runs, COALESCE(SUM(passed), 0) AS passed,
                   COALESCE(SUM(cost_usd), 0) AS cost_usd
            FROM benchmark_runs WHERE ts >= ?
            """,
            (iso(month_start),),
        ).fetchone()

    return {
        "today": totals(today_start),
        "month": totals(month_start),
        "by_model": by_model,
        "recent": recent,
        "benchmarks_month": {
            "runs": bench["runs"],
            "passed": bench["passed"],
            "cost_usd": round(bench["cost_usd"], 8),
        },
    }


# ---------------------------------------------------------------------------
# Kaggle authentication + quota
# ---------------------------------------------------------------------------


class CredentialManager:
    """Owns the short-lived Model Proxy token and refreshes it transparently."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._api = None
        self.url = os.getenv("MODEL_PROXY_URL", "").rstrip("/")
        self.key = os.getenv("MODEL_PROXY_API_KEY", "")
        self.expiry = parse_dt(os.getenv("MODEL_PROXY_EXPIRY_TIME"))
        self.last_refresh: datetime | None = None
        self.last_error: str | None = None
        self.using_api_token = KAGGLE_TOKEN_PATH.exists()
        # A user-supplied Kaggle token must issue a fresh proxy token; any
        # saved proxy token may belong to the notebook's default account.
        if not self.using_api_token:
            self._load_saved()

    # -- persistence -----------------------------------------------------

    def _load_saved(self) -> None:
        try:
            payload = json.loads(CREDENTIALS_PATH.read_text())
        except (OSError, ValueError):
            return
        saved_expiry = parse_dt(payload.get("expiry"))
        # Prefer the saved token only when it is newer than the env token.
        if payload.get("key") and saved_expiry and saved_expiry > (
            self.expiry or datetime.min.replace(tzinfo=timezone.utc)
        ):
            self.url = payload.get("url", self.url).rstrip("/")
            self.key = payload["key"]
            self.expiry = saved_expiry

    def _save(self) -> None:
        try:
            CREDENTIALS_PATH.write_text(
                json.dumps(
                    {
                        "url": self.url,
                        "key": self.key,
                        "expiry": iso(self.expiry),
                    }
                )
            )
            CREDENTIALS_PATH.chmod(0o600)
        except OSError as exc:
            logger.warning("Could not persist credentials: %s", exc)

    # -- Kaggle API ------------------------------------------------------

    def _get_api(self):
        if self._api is None:
            from kaggle.api.kaggle_api_extended import KaggleApi

            api = KaggleApi()
            api.authenticate()
            self._api = api
        return self._api

    def refresh(self, force: bool = False) -> None:
        with self._lock:
            now = utcnow()
            if (
                not force
                and self.key
                and self.expiry
                and self.expiry - now > TOKEN_REFRESH_MARGIN
            ):
                return
            try:
                from kagglesdk.models.types.model_proxy_api_service import (
                    ApiCreateDefaultModelProxyTokenRequest,
                )

                api = self._get_api()
                with api.build_kaggle_client() as client:
                    response = client.models.model_proxy_api_client.create_default_model_proxy_token(
                        ApiCreateDefaultModelProxyTokenRequest()
                    )
                self.url = (response.base_uri or self.url).rstrip("/")
                self.key = response.token
                self.expiry = parse_dt(iso(response.expiry_time))
                self.last_refresh = now
                self.last_error = None
                self._save()
                os.environ["MODEL_PROXY_URL"] = self.url
                os.environ["MODEL_PROXY_API_KEY"] = self.key
                if self.expiry:
                    os.environ["MODEL_PROXY_EXPIRY_TIME"] = iso(self.expiry) or ""
                logger.info("Model Proxy token refreshed (expires %s)", iso(self.expiry))
            except Exception as exc:  # noqa: BLE001 - surfaced to the UI
                self.last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Could not refresh Model Proxy token: %s", self.last_error)
                if not self.key:
                    raise

    def ensure(self) -> tuple[str, str]:
        if not self.key or not self.expiry or self.expiry - utcnow() <= TOKEN_REFRESH_MARGIN:
            self.refresh(force=False)
        if not self.key:
            raise RuntimeError(self.last_error or "Model Proxy credentials are unavailable")
        return self.url, self.key

    def status(self) -> dict[str, Any]:
        now = utcnow()
        valid = bool(self.key and self.expiry and self.expiry > now)
        return {
            "valid": valid,
            "expires_at": iso(self.expiry),
            "last_refresh": iso(self.last_refresh),
            "error": self.last_error,
            "base_url": self.url or None,
            "auth_source": "kaggle_api_token" if self.using_api_token else "notebook",
        }

    # -- quota -----------------------------------------------------------

    def quota(self, force: bool = False) -> dict[str, Any]:
        global _quota_cache
        with _quota_lock:
            now = time.monotonic()
            if (
                not force
                and _quota_cache["data"]
                and now - _quota_cache["at"] < 25
            ):
                return _quota_cache["data"]
            try:
                from kagglesdk.models.types.model_proxy_api_service import (
                    ApiGetModelProxyQuotasRequest,
                )

                api = self._get_api()
                with api.build_kaggle_client() as client:
                    response = client.models.model_proxy_api_client.get_model_proxy_quotas(
                        ApiGetModelProxyQuotasRequest()
                    )
                balances = []
                for item in response.quota_balances or []:
                    period = getattr(item.refill_period, "name", str(item.refill_period))
                    period = period.lower().replace("refill_period_", "")
                    used = float(item.quota_used or 0)
                    allowed = float(item.total_quota_allowed or 0)
                    balances.append(
                        {
                            "period": period,
                            "used_usd": round(used, 6),
                            "allowed_usd": round(allowed, 2),
                            "remaining_usd": round(max(0.0, allowed - used), 6),
                            "percent": round((used / allowed * 100) if allowed else 0, 2),
                            "refill_time": iso(item.refill_time),
                        }
                    )
                data = {
                    "balances": balances,
                    "monthly": next(
                        (b for b in balances if b["period"] == "monthly"), None
                    ),
                    "daily": next(
                        (b for b in balances if b["period"] == "daily"), None
                    ),
                    "checked_at": iso(utcnow()),
                    "error": None,
                }
                _quota_cache = {"at": now, "data": data}
                return data
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not read quota: %s", exc)
                data = _quota_cache["data"] or {
                    "balances": [],
                    "monthly": None,
                    "daily": None,
                    "checked_at": iso(utcnow()),
                    "error": None,
                }
                data = dict(data)
                data["error"] = f"{type(exc).__name__}: {exc}"
                _quota_cache = {"at": now, "data": data}
                return data


_quota_lock = threading.Lock()
_quota_cache: dict[str, Any] = {"at": 0.0, "data": None}
creds = CredentialManager()


# ---------------------------------------------------------------------------
# Model catalog + availability probes
# ---------------------------------------------------------------------------

# Capability labels exposed to the dashboard and protocol model catalogs.
# Vision is derived from the official Kaggle catalog's input modalities;
# Thinking from supports_reasoning_effort.  Tools are handled by the gateway
# for every model.  Embedding/Decision are declared but have no endpoint.
CAPABILITY_NAMES = ("tools", "thinking", "vision", "embedding", "decision")
VISION_MODALITIES = {"MODALITY_IMAGE", "MODALITY_VIDEO"}


def capabilities_for(
    reasoning: bool, input_modalities: Any = None
) -> dict[str, bool | None]:
    """Build the per-model capability map used by the dashboard and gateway."""
    modalities: set[str] = set()
    if isinstance(input_modalities, (list, tuple, set)):
        for item in input_modalities:
            # Kaggle SDK returns Modality enums, not plain strings.
            modalities.add(str(getattr(item, "name", None) or item))
    vision: bool | None = None
    if modalities:
        vision = bool(modalities & VISION_MODALITIES)
    return {
        "tools": True,
        "thinking": bool(reasoning),
        "vision": vision,
        "embedding": False,
        "decision": False,
    }


FALLBACK_MODELS: list[dict[str, Any]] = [
    {"slug": "google/gemini-3.8-flash", "name": "Gemini 3.8 Flash", "provider": "Google", "reasoning": True},
    {"slug": "anthropic/claude-haiku-4-5@20251001", "name": "Claude Haiku 4.5", "provider": "Anthropic", "reasoning": True},
    {"slug": "anthropic/claude-haiku-5-5", "name": "Claude Haiku 5.5", "provider": "Anthropic", "reasoning": True},
    {"slug": "anthropic/claude-opus-4-5@20251101", "name": "Claude Opus 4.5", "provider": "Anthropic", "reasoning": True},
    {"slug": "anthropic/claude-opus-4-6@default", "name": "Claude Opus 4.6", "provider": "Anthropic", "reasoning": True},
    {"slug": "anthropic/claude-opus-4-7@default", "name": "Claude Opus 4.7", "provider": "Anthropic", "reasoning": True},
    {"slug": "anthropic/claude-opus-4-8@default", "name": "Claude Opus 4.8", "provider": "Anthropic", "reasoning": True},
    {"slug": "anthropic/claude-opus-5@default", "name": "Claude Opus 5", "provider": "Anthropic", "reasoning": True},
    {"slug": "anthropic/claude-opus-5-5@default", "name": "Claude Opus 5.5", "provider": "Anthropic", "reasoning": True},
    {"slug": "anthropic/claude-sonnet-4-6@default", "name": "Claude Sonnet 4.6", "provider": "Anthropic", "reasoning": True},
    {"slug": "anthropic/claude-sonnet-5@default", "name": "Claude Sonnet 5", "provider": "Anthropic", "reasoning": True},
    {"slug": "anthropic/claude-sonnet-5-5@default", "name": "Claude Sonnet 5.5", "provider": "Anthropic", "reasoning": True},
    {"slug": "google/gemini-3-flash-preview", "name": "Gemini 3 Flash Preview", "provider": "Google", "reasoning": True},
    {"slug": "google/gemini-3.1-flash-lite-preview", "name": "Gemini 3.1 Flash-Lite Preview", "provider": "Google", "reasoning": True},
    {"slug": "google/gemini-3.1-pro-preview", "name": "Gemini 3.1 Pro Preview", "provider": "Google", "reasoning": True},
    {"slug": "google/gemini-3.5-flash-lite", "name": "Gemini 3.5 Flash-Lite", "provider": "Google", "reasoning": True},
    {"slug": "google/gemini-3.6-flash", "name": "Gemini 3.6 Flash", "provider": "Google", "reasoning": True},
    {"slug": "google/gemini-4-argon", "name": "Gemini 4 Argon", "provider": "Google", "reasoning": True},
    {"slug": "google/gemini-4-hydrogen", "name": "Gemini 4 Hydrogen", "provider": "Google", "reasoning": True},
    {"slug": "google/gemini-4-neon", "name": "Gemini 4 Neon", "provider": "Google", "reasoning": True},
]

for _model in FALLBACK_MODELS:
    _model.setdefault(
        "version_slug", _model["slug"].split("/")[-1].replace("@", "-")
    )
    _model.setdefault(
        "capabilities", capabilities_for(_model.get("reasoning", False))
    )

_catalog_lock = threading.Lock()
_catalog: list[dict[str, Any]] = list(FALLBACK_MODELS)
_catalog_source = "fallback"


def fetch_catalog() -> list[dict[str, Any]]:
    global _catalog, _catalog_source
    try:
        from kagglesdk.benchmarks.types.benchmarks_api_service import (
            ApiListBenchmarkModelsRequest,
        )

        api = creds._get_api()
        models: list[dict[str, Any]] = []
        seen_slugs: set[str] = set()
        page_token: str | None = None
        seen_tokens: set[str] = set()
        with api.build_kaggle_client() as client:
            # The API paginates (20 per page by default); follow every page so
            # the catalog contains the full model lineup, not just page one.
            while True:
                request = ApiListBenchmarkModelsRequest()
                if page_token:
                    request.page_token = page_token
                response = client.benchmarks.benchmarks_api_client.list_benchmark_models(
                    request
                )
                for item in response.benchmark_models or []:
                    version = getattr(item, "version", None)
                    slug = getattr(version, "model_proxy_slug", None)
                    if not slug or slug in seen_slugs:
                        continue
                    seen_slugs.add(slug)
                    org = getattr(version, "organization", None)
                    models.append(
                        {
                            "slug": slug,
                            "version_slug": getattr(version, "slug", None)
                            or slug.split("/")[-1].replace("@", "-"),
                            "name": getattr(item, "display_name", None) or slug,
                            "provider": getattr(org, "name", None) or slug.split("/")[0].title(),
                            "reasoning": bool(getattr(version, "supports_reasoning_effort", False)),
                            "capabilities": capabilities_for(
                                getattr(version, "supports_reasoning_effort", False),
                                getattr(version, "input_modalities", None),
                            ),
                        }
                    )
                page_token = getattr(response, "next_page_token", None)
                if not page_token or page_token in seen_tokens:
                    break
                seen_tokens.add(page_token)
        if models:
            models.sort(key=lambda m: (m["provider"], m["name"]))
            with _catalog_lock:
                _catalog = models
                _catalog_source = "kaggle"
            logger.info("Loaded %d models from Kaggle", len(models))
            return models
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load model catalog from Kaggle: %s", exc)
    return _catalog


def get_catalog() -> list[dict[str, Any]]:
    with _catalog_lock:
        return list(_catalog)


def model_info(slug: str) -> dict[str, Any] | None:
    return next((m for m in get_catalog() if m["slug"] == slug), None)


def model_statuses() -> dict[str, dict[str, Any]]:
    with db_connect() as conn:
        rows = conn.execute("SELECT * FROM model_status").fetchall()
    return {row["slug"]: dict(row) for row in rows}


def save_model_status(
    slug: str,
    available: bool | None,
    error: str | None,
    input_rate: float | None = None,
    output_rate: float | None = None,
    latency_ms: int | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
) -> None:
    with _db_lock, db_connect() as conn:
        conn.execute(
            """
            INSERT INTO model_status
              (slug, available, checked_at, error, input_rate, output_rate,
               latency_ms, input_tokens, output_tokens)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(slug) DO UPDATE SET
              available=excluded.available,
              checked_at=excluded.checked_at,
              error=excluded.error,
              input_rate=excluded.input_rate,
              output_rate=excluded.output_rate,
              latency_ms=excluded.latency_ms,
              input_tokens=excluded.input_tokens,
              output_tokens=excluded.output_tokens
            """,
            (
                slug,
                None if available is None else (1 if available else 0),
                iso(utcnow()),
                error,
                input_rate,
                output_rate,
                latency_ms,
                input_tokens,
                output_tokens,
            ),
        )


def make_client(timeout: float = 120.0) -> openai.OpenAI:
    url, key = creds.ensure()
    base = url.rstrip("/")
    if base.endswith("/openapi"):
        base = base[: -len("/openapi")]
    return openai.OpenAI(
        api_key=key,
        base_url=base + "/openapi",
        timeout=timeout,
        max_retries=0,
    )


def probe_model(slug: str, _retry: bool = True) -> dict[str, Any]:
    """Send a tiny request to check availability and measure pricing."""
    started = time.perf_counter()
    try:
        client = make_client(timeout=45)
        response = client.chat.completions.create(
            model=slug,
            messages=[
                {
                    "role": "user",
                    "content": "Reply with the single word: pong",
                }
            ],
            max_tokens=24,
        )
        latency = int((time.perf_counter() - started) * 1000)
        usage = response.usage
        prompt_tokens, completion_tokens = usage_tokens(usage)
        cost = cost_from_usage(usage)
        input_rate = (
            cost * (prompt_tokens / max(prompt_tokens + completion_tokens, 1))
            / max(prompt_tokens, 1)
            * 1_000_000
            if cost and prompt_tokens
            else None
        )
        # The split above is only a rough fallback; use the exact cost fields
        # when the proxy provides them.
        cost_obj = getattr(usage, "cost", None) or {}
        if isinstance(cost_obj, dict):
            input_nano = float(cost_obj.get("input_tokens_cost_nanodollars", 0) or 0)
            output_nano = float(cost_obj.get("output_tokens_cost_nanodollars", 0) or 0)
            input_rate = (
                input_nano / prompt_tokens / 1_000 if prompt_tokens else None
            )
            output_rate = (
                output_nano / completion_tokens / 1_000 if completion_tokens else None
            )
        else:
            output_rate = None
        result = {
            "slug": slug,
            "available": True,
            "error": None,
            "input_rate": input_rate,
            "output_rate": output_rate,
            "latency_ms": latency,
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
        }
    except openai.NotFoundError as exc:
        result = {
            "slug": slug,
            "available": False,
            "error": "Model tidak tersedia untuk token ini.",
            "input_rate": None,
            "output_rate": None,
            "latency_ms": None,
            "input_tokens": None,
            "output_tokens": None,
        }
        logger.info("Probe %s: unavailable (%s)", slug, str(exc)[:120])
    except openai.AuthenticationError:
        try:
            if not _retry:
                raise
            creds.refresh(force=True)
            return probe_model(slug, _retry=False)
        except Exception as exc:  # noqa: BLE001
            result = {
                "slug": slug,
                "available": None,
                "error": f"auth: {exc}",
                "input_rate": None,
                "output_rate": None,
                "latency_ms": None,
                "input_tokens": None,
                "output_tokens": None,
            }
    except Exception as exc:  # noqa: BLE001
        result = {
            "slug": slug,
            "available": None,
            "error": f"{type(exc).__name__}: {str(exc)[:300]}",
            "input_rate": None,
            "output_rate": None,
            "latency_ms": None,
            "input_tokens": None,
            "output_tokens": None,
        }
        logger.info("Probe %s: unknown (%s)", slug, result["error"])

    save_model_status(**result)
    return result


_probe_lock = threading.Lock()


def probe_all(force: bool = False) -> None:
    if not _probe_lock.acquire(blocking=False):
        return
    try:
        catalog = fetch_catalog()
        existing = model_statuses()
        now = utcnow()
        for model in catalog:
            slug = model["slug"]
            row = existing.get(slug)
            checked = parse_dt(row["checked_at"]) if row else None
            if (
                not force
                and checked
                and now - checked < MODEL_PROBE_TTL
                and row.get("available") is not None
            ):
                continue
            probe_model(slug)
            time.sleep(0.35)
        logger.info("Model availability probe finished")
    finally:
        _probe_lock.release()


_started = False
_started_lock = threading.Lock()


def start_background_tasks() -> None:
    global _started
    with _started_lock:
        if _started:
            return
        _started = True

    def runner() -> None:
        try:
            creds.refresh()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Initial credential refresh failed: %s", exc)
        try:
            creds.quota(force=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Initial quota read failed: %s", exc)
        probe_all()

    threading.Thread(target=runner, daemon=True, name="startup-probe").start()


# ---------------------------------------------------------------------------
# Benchmark engine (official kaggle-benchmarks library)
# ---------------------------------------------------------------------------

try:
    import kbench_tasks
    import kaggle_benchmarks as kbench

    KBENCH_AVAILABLE = True
    KBENCH_VERSION = getattr(kbench, "__version__", "unknown")
    KBENCH_IMPORT_ERROR = None
except Exception as exc:  # noqa: BLE001
    kbench_tasks = None  # type: ignore[assignment]
    kbench = None  # type: ignore[assignment]
    KBENCH_AVAILABLE = False
    KBENCH_VERSION = None
    KBENCH_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
    logger.warning("kaggle-benchmarks is not available: %s", KBENCH_IMPORT_ERROR)


def _extract_run(run: Any) -> dict[str, Any]:
    assertions = [
        {"passed": bool(item.passed), "expectation": item.expectation}
        for item in (getattr(run, "assertion_results", None) or [])
    ]
    passed = bool(assertions) and all(item["passed"] for item in assertions)

    response = ""
    prompt_tokens = 0
    completion_tokens = 0
    cost_nano = 0.0
    latency_ms = 0
    for message in getattr(getattr(run, "chat", None), "history", []) or []:
        meta = getattr(message, "_meta", None) or {}
        if "input_tokens" not in meta:
            continue
        response = str(getattr(message, "content", ""))
        prompt_tokens += int(meta.get("input_tokens", 0) or 0)
        completion_tokens += int(meta.get("output_tokens", 0) or 0)
        cost_nano += float(meta.get("input_tokens_cost_nanodollars", 0) or 0)
        cost_nano += float(meta.get("output_tokens_cost_nanodollars", 0) or 0)
        latency_ms = max(latency_ms, int(meta.get("total_backend_latency_ms", 0) or 0))

    status = getattr(run, "status", None)
    status_name = getattr(status, "name", str(status))
    error = getattr(run, "error_message", None)
    if error:
        passed = False

    return {
        "passed": passed,
        "assertions": assertions,
        "output": response,
        "error": error,
        "status": status_name,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": cost_nano / 1_000_000_000,
        "latency_ms": latency_ms,
    }


def run_kbench_sample(task: dict[str, Any], model_slug: str) -> dict[str, Any]:
    if not KBENCH_AVAILABLE:
        raise RuntimeError(f"kaggle-benchmarks tidak tersedia: {KBENCH_IMPORT_ERROR}")

    from kaggle_benchmarks.kaggle.model_proxy import ModelProxy

    url, key = creds.ensure()
    info = model_info(model_slug) or {"name": model_slug}
    started = time.perf_counter()
    captured = io.StringIO()
    try:
        llm = ModelProxy(model=model_slug, api_key=key, base_url=url)
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            run = task["fn"].run(llm=llm, **task["params"])
        extracted = _extract_run(run)
        result = {
            "task_id": task["id"],
            "task_name": task["name"],
            "model": model_slug,
            "model_name": info["name"],
            "passed": bool(extracted["passed"]),
            "assertions": extracted["assertions"],
            "output": extracted["output"][:4000],
            "error": extracted["error"],
            "prompt_tokens": extracted["prompt_tokens"],
            "completion_tokens": extracted["completion_tokens"],
            "cost_usd": extracted["cost_usd"],
            "latency_ms": extracted["latency_ms"],
            "duration_ms": int((time.perf_counter() - started) * 1000),
        }
    except Exception as exc:  # noqa: BLE001
        result = {
            "task_id": task["id"],
            "task_name": task["name"],
            "model": model_slug,
            "model_name": info["name"],
            "passed": False,
            "assertions": [],
            "output": "",
            "error": friendly_error(exc),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
            "latency_ms": 0,
            "duration_ms": int((time.perf_counter() - started) * 1000),
        }

    record_request(
        kind="benchmark",
        model=model_slug,
        prompt_tokens=result["prompt_tokens"],
        completion_tokens=result["completion_tokens"],
        cost_usd=result["cost_usd"],
        latency_ms=result["latency_ms"] or result["duration_ms"],
        status="ok" if not result["error"] else "error",
        detail=f"{task['id']}: {result['output'][:200]}",
    )
    record_benchmark(
        task_id=task["id"],
        task_name=task["name"],
        model=model_slug,
        passed=result["passed"],
        cost_usd=result["cost_usd"],
        latency_ms=result["latency_ms"] or result["duration_ms"],
        output=result["output"],
        error=result["error"],
    )
    return result


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="Kaggle AI Studio", version=APP_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def no_cache_static(request: Request, call_next):  # type: ignore[no-untyped-def]
    """Always serve the newest frontend assets to open browser tabs."""
    response = await call_next(request)
    if request.url.path.startswith("/static/") or request.url.path == "/":
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response


class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    system: str | None = None
    max_tokens: int = Field(default=2048, ge=16, le=MAX_CHAT_TOKENS)
    reasoning_effort: str | None = Field(
        default=None, pattern="^(none|low|medium|high)$"
    )
    # OpenAI-style tool definitions, used by the provider gateway when a model
    # has to be executed through a Kaggle task run.
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None


class BenchmarkRequest(BaseModel):
    task_ids: list[str]
    models: list[str]


@app.get("/")
def index() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/favicon.svg")
def favicon() -> FileResponse:
    return FileResponse(STATIC_DIR / "favicon.svg")


DOCS_HTML = """<!doctype html>
<html lang="id">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <meta name="theme-color" content="#070b14" />
    <title>Dokumentasi API — Kaggle AI Studio</title>
    <style>
      :root { color-scheme: dark; }
      * { box-sizing: border-box; }
      body {
        margin: 0;
        background: #070b14;
        color: #e2e8f0;
        font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
        line-height: 1.65;
      }
      header {
        position: sticky; top: 0; z-index: 2;
        display: flex; align-items: center; justify-content: space-between;
        gap: 16px; padding: 12px 22px;
        background: rgba(7, 11, 20, 0.92);
        border-bottom: 1px solid #1e293b;
        backdrop-filter: blur(10px);
      }
      header strong { font-size: 13px; letter-spacing: .02em; }
      header nav { display: flex; gap: 14px; font-size: 12px; }
      a { color: #67e8f9; text-decoration: none; }
      a:hover { text-decoration: underline; }
      main { max-width: 1000px; margin: 0 auto; padding: 30px 22px 90px; }
      h1, h2, h3, h4 { line-height: 1.3; }
      h1 { font-size: 30px; margin-top: 0; }
      h2 { margin-top: 44px; padding-bottom: 8px; border-bottom: 1px solid #1e293b; }
      h3 { margin-top: 30px; }
      pre {
        background: #0b1220; border: 1px solid #1e293b; border-radius: 10px;
        padding: 14px 16px; overflow: auto; font-size: 12.5px;
      }
      code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
      :not(pre) > code { background: #111c31; padding: 2px 5px; border-radius: 5px; font-size: .9em; }
      table { border-collapse: collapse; width: 100%; display: block; overflow: auto; }
      th, td { border: 1px solid #1e293b; padding: 8px 10px; text-align: left; vertical-align: top; }
      th { background: #111c31; }
      blockquote { margin: 14px 0; padding: 4px 14px; border-left: 3px solid #22d3ee; background: rgba(34,211,238,.06); }
      hr { border: 0; border-top: 1px solid #1e293b; margin: 34px 0; }
      ul, ol { padding-left: 22px; }
      .docs-note { color: #94a3b8; font-size: 12px; margin-top: 36px; border-top: 1px solid #1e293b; padding-top: 16px; }
    </style>
  </head>
  <body>
    <header>
      <strong>Kaggle AI Studio · API Docs</strong>
      <nav>
        <a href="/">← Dashboard</a>
        <a href="/api/docs.md">Markdown</a>
        <a href="/docs">Swagger</a>
      </nav>
    </header>
    <main>
      <!--DOCS_CONTENT-->
      <p class="docs-note">Sumber: <code>docs/API.md</code> di repository.</p>
    </main>
  </body>
</html>
"""


def _api_docs_source() -> str:
    try:
        return DOCS_PATH.read_text(encoding="utf-8")
    except OSError:
        return "# Dokumentasi tidak ditemukan\n\nFile `docs/API.md` tidak tersedia di server ini.\n"


@app.get("/guide", response_class=HTMLResponse, include_in_schema=False)
@app.get("/docs/api", response_class=HTMLResponse, include_in_schema=False)
def api_docs_guide() -> HTMLResponse:
    """Render docs/API.md as a readable web page."""
    source = _api_docs_source()
    try:
        import markdown  # optional; also pulled in by panel

        body = markdown.markdown(
            source, extensions=["tables", "fenced_code", "toc", "sane_lists"]
        )
    except ImportError:
        body = "<pre>" + html.escape(source) + "</pre>"
    return HTMLResponse(DOCS_HTML.replace("<!--DOCS_CONTENT-->", body))


@app.get("/api/docs.md", response_class=PlainTextResponse, include_in_schema=False)
def api_docs_raw() -> PlainTextResponse:
    """Serve the raw Markdown source for download/copy."""
    return PlainTextResponse(_api_docs_source(), media_type="text/markdown; charset=utf-8")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "time": iso(utcnow()), "version": APP_VERSION}


@app.get("/api/status")
def status() -> dict[str, Any]:
    models = get_catalog()
    statuses = model_statuses()
    available = sum(1 for m in models if statuses.get(m["slug"], {}).get("available") == 1)
    unknown = sum(
        1
        for m in models
        if statuses.get(m["slug"], {}).get("available") is None
    )
    quota = creds.quota()
    return {
        "app": "Kaggle AI Studio",
        "version": APP_VERSION,
        "server_time": iso(utcnow()),
        "credential": creds.status(),
        "quota": quota,
        "catalog": {
            "total": len(models),
            "available": available,
            "unknown": unknown,
            "source": _catalog_source,
        },
        "engine": {
            "kaggle_benchmarks": KBENCH_AVAILABLE,
            "version": KBENCH_VERSION,
            "error": KBENCH_IMPORT_ERROR,
        },
    }


@app.get("/api/quota")
def quota(force: bool = False) -> dict[str, Any]:
    return creds.quota(force=force)


@app.get("/api/models")
def models() -> dict[str, Any]:
    statuses = model_statuses()
    items = []
    for model in get_catalog():
        row = statuses.get(model["slug"], {})
        items.append(
            {
                **model,
                "available": None
                if row.get("available") is None
                else bool(row.get("available")),
                "checked_at": row.get("checked_at"),
                "error": row.get("error"),
                "input_rate_per_mtok": row.get("input_rate"),
                "output_rate_per_mtok": row.get("output_rate"),
                "latency_ms": row.get("latency_ms"),
            }
        )
    return {
        "models": items,
        "source": _catalog_source,
        "probe_running": _probe_lock.locked(),
    }


@app.post("/api/models/refresh")
def refresh_models() -> dict[str, Any]:
    if _probe_lock.locked():
        return {"started": False, "message": "Probe sedang berjalan."}
    threading.Thread(target=probe_all, kwargs={"force": True}, daemon=True).start()
    return {"started": True, "message": "Probe model dimulai."}


@app.post("/api/refresh")
def refresh_all() -> dict[str, Any]:
    try:
        creds.refresh(force=True)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Gagal refresh token: {exc}")
    creds.quota(force=True)
    return {"ok": True, "credential": creds.status()}


@app.get("/api/usage")
def usage() -> dict[str, Any]:
    return usage_summary()


@app.get("/api/benchmark/tasks")
def benchmark_tasks() -> dict[str, Any]:
    if not KBENCH_AVAILABLE:
        return {
            "available": False,
            "error": KBENCH_IMPORT_ERROR,
            "tasks": [],
        }
    tasks = [
        {
            "id": task["id"],
            "name": task["name"],
            "icon": task["icon"],
            "description": task["description"],
            "preview": task["preview"],
        }
        for task in kbench_tasks.TASKS
    ]
    return {"available": True, "engine": KBENCH_VERSION, "tasks": tasks}


def _chat_messages(payload: ChatRequest) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if payload.system and payload.system.strip():
        messages.append({"role": "system", "content": payload.system.strip()[:8000]})
    for item in payload.messages[-40:]:
        content = item.content.strip()
        if content:
            messages.append({"role": item.role, "content": content[:24000]})
    if not messages:
        raise HTTPException(status_code=400, detail="Pesan tidak boleh kosong.")
    return messages


_THINK_TAGS = ("think", "thinking")
_THINK_OPEN_TAGS = tuple(f"<{name}>" for name in _THINK_TAGS)
_THINK_CLOSE_TAGS = tuple(f"</{name}>" for name in _THINK_TAGS)


class _ThinkTagSplitter:
    """Separate `` thinking…</think>`` blocks from streamed model content.

    Some models return their reasoning inline as think tags instead of a
    dedicated ``reasoning_content`` field.  Partial tags are buffered so a tag
    split across two chunks is still recognized.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._inside = False

    @staticmethod
    def _partial_suffix(text: str, tags: tuple[str, ...]) -> int:
        lowered = text.lower()
        longest = min(len(lowered), max(len(tag) for tag in tags) - 1)
        for size in range(longest, 0, -1):
            suffix = lowered[-size:]
            if any(tag.startswith(suffix) for tag in tags):
                return size
        return 0

    def feed(self, text: str) -> list[tuple[str, str]]:
        self._buffer += text
        output: list[tuple[str, str]] = []
        while self._buffer:
            tags = _THINK_CLOSE_TAGS if self._inside else _THINK_OPEN_TAGS
            lowered = self._buffer.lower()
            positions = [lowered.find(tag) for tag in tags]
            positions = [pos for pos in positions if pos >= 0]
            if positions:
                pos = min(positions)
                kind = "reasoning" if self._inside else "text"
                if pos:
                    output.append((kind, self._buffer[:pos]))
                matched = next(tag for tag in tags if lowered.startswith(tag, pos))
                self._buffer = self._buffer[pos + len(matched) :]
                self._inside = not self._inside
                continue
            keep = self._partial_suffix(self._buffer, tags)
            emit = self._buffer[: len(self._buffer) - keep]
            if emit:
                output.append(
                    ("reasoning" if self._inside else "text", emit)
                )
            self._buffer = self._buffer[len(self._buffer) - keep :]
            break
        return output

    def flush(self) -> list[tuple[str, str]]:
        if not self._buffer:
            return []
        kind = "reasoning" if self._inside else "text"
        text, self._buffer = self._buffer, ""
        return [(kind, text)]


def _completion_kwargs(payload: ChatRequest) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": payload.model,
        "messages": _chat_messages(payload),
        "max_tokens": payload.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if payload.reasoning_effort and payload.reasoning_effort != "none":
        kwargs["reasoning_effort"] = payload.reasoning_effort
    return kwargs


@app.post("/api/chat")
def chat(payload: ChatRequest) -> StreamingResponse:
    info = model_info(payload.model)
    if info is None:
        raise HTTPException(status_code=404, detail="Model tidak dikenal.")
    status_row = model_statuses().get(payload.model, {})
    if status_row.get("available") == 0:
        raise HTTPException(
            status_code=400,
            detail="Model ini tidak tersedia untuk kuota Anda. Pilih model lain.",
        )
    if not payload.messages:
        raise HTTPException(status_code=400, detail="Pesan tidak boleh kosong.")

    quota_data = creds.quota()
    monthly = quota_data.get("monthly")
    if monthly and monthly.get("remaining_usd", 1) < 0.005:
        raise HTTPException(
            status_code=402,
            detail="Sisa kuota bulanan kurang dari $0.005. Tunggu reset kuota.",
        )

    def generate():
        started = time.perf_counter()
        usage = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        splitter = (
            _ThinkTagSplitter()
            if payload.reasoning_effort and payload.reasoning_effort != "none"
            else None
        )
        status = "ok"
        error_message: str | None = None
        try:
            kwargs = _completion_kwargs(payload)
            try:
                stream = make_client().chat.completions.create(**kwargs)
            except openai.AuthenticationError:
                creds.refresh(force=True)
                stream = make_client().chat.completions.create(**kwargs)
            except openai.BadRequestError as exc:
                # Some models reject reasoning_effort; retry without it.
                if "reasoning_effort" in kwargs and "reasoning" in str(exc).lower():
                    kwargs.pop("reasoning_effort", None)
                    stream = make_client().chat.completions.create(**kwargs)
                else:
                    raise

            yield sse(
                "meta",
                {
                    "model": payload.model,
                    "model_name": info["name"],
                    "started_at": iso(utcnow()),
                },
            )

            for chunk in stream:
                if getattr(chunk, "usage", None):
                    usage = chunk.usage
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                if delta is None:
                    continue
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    reasoning_parts.append(reasoning)
                    yield sse("reasoning", {"text": reasoning})
                text = getattr(delta, "content", None)
                if text:
                    if splitter is None:
                        content_parts.append(text)
                        yield sse("delta", {"text": text})
                    else:
                        for kind, piece in splitter.feed(text):
                            if not piece:
                                continue
                            if kind == "reasoning":
                                reasoning_parts.append(piece)
                                yield sse("reasoning", {"text": piece})
                            else:
                                content_parts.append(piece)
                                yield sse("delta", {"text": piece})
            if splitter is not None:
                for kind, piece in splitter.flush():
                    if not piece:
                        continue
                    if kind == "reasoning":
                        reasoning_parts.append(piece)
                        yield sse("reasoning", {"text": piece})
                    else:
                        content_parts.append(piece)
                        yield sse("delta", {"text": piece})

            prompt_tokens, completion_tokens = usage_tokens(usage)
            cost = cost_from_usage(usage)
            latency = int((time.perf_counter() - started) * 1000)
            record_request(
                kind="chat",
                model=payload.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost,
                latency_ms=latency,
                status="ok",
                detail="".join(content_parts)[:300],
            )
            yield sse(
                "usage",
                {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "cost_usd": cost,
                    "latency_ms": latency,
                },
            )
            yield sse(
                "done",
                {
                    "content": "".join(content_parts),
                    "reasoning": "".join(reasoning_parts),
                    "cost_usd": cost,
                    "latency_ms": latency,
                },
            )
        except GeneratorExit:
            raise
        except Exception as exc:  # noqa: BLE001
            status = "error"
            error_message = friendly_error(exc)
            record_request(
                kind="chat",
                model=payload.model,
                prompt_tokens=0,
                completion_tokens=0,
                cost_usd=0,
                latency_ms=int((time.perf_counter() - started) * 1000),
                status="error",
                detail=error_message,
            )
            logger.warning("Chat error (%s): %s", payload.model, exc)
            yield sse("error", {"message": error_message})
        finally:
            logger.info(
                "chat model=%s status=%s content=%d reasoning=%d",
                payload.model,
                status,
                len("".join(content_parts)),
                len("".join(reasoning_parts)),
            )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/benchmark")
def benchmark(payload: BenchmarkRequest) -> StreamingResponse:
    if not KBENCH_AVAILABLE:
        raise HTTPException(
            status_code=503,
            detail=f"kaggle-benchmarks tidak tersedia: {KBENCH_IMPORT_ERROR}",
        )
    task_ids = list(dict.fromkeys(payload.task_ids))
    model_slugs = list(dict.fromkeys(payload.models))
    if not task_ids or not model_slugs:
        raise HTTPException(
            status_code=400, detail="Pilih minimal satu task dan satu model."
        )
    if len(model_slugs) > MAX_BENCHMARK_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Maksimal {MAX_BENCHMARK_MODELS} model per benchmark.",
        )
    tasks = []
    for task_id in task_ids:
        task = kbench_tasks.TASKS_BY_ID.get(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"Task tidak dikenal: {task_id}")
        tasks.append(task)
    for slug in model_slugs:
        if model_info(slug) is None:
            raise HTTPException(status_code=404, detail=f"Model tidak dikenal: {slug}")

    quota_data = creds.quota()
    monthly = quota_data.get("monthly")
    if monthly and monthly.get("remaining_usd", 1) < 0.01:
        raise HTTPException(
            status_code=402,
            detail="Sisa kuota bulanan kurang dari $0.01. Tunggu reset kuota.",
        )

    events: queue.Queue[tuple[str, Any] | None] = queue.Queue()
    total = len(tasks) * len(model_slugs)

    def worker() -> None:
        started = time.perf_counter()
        results: list[dict[str, Any]] = []
        done = 0
        try:
            events.put(
                (
                    "start",
                    {
                        "total": total,
                        "tasks": [
                            {"id": t["id"], "name": t["name"]} for t in tasks
                        ],
                        "models": [
                            {
                                "slug": slug,
                                "name": (model_info(slug) or {}).get("name", slug),
                            }
                            for slug in model_slugs
                        ],
                    },
                )
            )
            for task in tasks:
                for slug in model_slugs:
                    events.put(
                        (
                            "progress",
                            {
                                "done": done,
                                "total": total,
                                "task_id": task["id"],
                                "task_name": task["name"],
                                "model": slug,
                                "model_name": (model_info(slug) or {}).get("name", slug),
                            },
                        )
                    )
                    result = run_kbench_sample(task, slug)
                    results.append(result)
                    done += 1
                    events.put(("result", result))
            passed = sum(1 for r in results if r["passed"])
            events.put(
                (
                    "done",
                    {
                        "total": total,
                        "passed": passed,
                        "failed": total - passed,
                        "errors": sum(1 for r in results if r.get("error")),
                        "cost_usd": round(
                            sum(float(r.get("cost_usd", 0)) for r in results), 8
                        ),
                        "duration_ms": int((time.perf_counter() - started) * 1000),
                        "results": results,
                    },
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Benchmark failed")
            events.put(("error", {"message": friendly_error(exc)}))
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True, name="benchmark-worker").start()

    def generate():
        while True:
            try:
                item = events.get(timeout=15)
            except queue.Empty:
                yield ": ping\n\n"
                continue
            if item is None:
                break
            event, data = item
            yield sse(event, data)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Kaggle-hosted benchmark runner (full 40-model catalog)
# ---------------------------------------------------------------------------

KAGGLE_TASK_DIR = DATA_DIR / "kaggle_tasks"
MAX_KAGGLE_BENCHMARK_MODELS = 20
_TERMINAL_SUFFIXES = ("_COMPLETED", "_ERRORED")


class KaggleBenchmarkRequest(BaseModel):
    task_ids: list[str] = Field(..., min_length=1)
    models: list[str] = Field(..., min_length=1)
    wait_seconds: int = Field(default=1800, ge=60, le=7200)


def _version_slug(slug: str) -> str:
    return slug.split("/")[-1].replace("@", "-")


def _kaggle_task_source(task_id: str) -> str:
    """Standalone notebook code for one task, executable on Kaggle."""
    source = Path(kbench_tasks.__file__).read_text(encoding="utf-8")
    task = kbench_tasks.TASKS_BY_ID[task_id]
    return (
        source
        + f"\n\nTASKS_BY_ID[{task_id!r}]['fn'].run(kbench.llm, **{task['params']!r})\n"
    )


def _ensure_kaggle_task(api, task_id: str) -> str:
    KAGGLE_TASK_DIR.mkdir(parents=True, exist_ok=True)
    path = KAGGLE_TASK_DIR / f"{task_id}.py"
    path.write_text(_kaggle_task_source(task_id), encoding="utf-8")
    with api.build_kaggle_client() as kaggle:
        info = api._get_benchmark_task(task_id, kaggle, allow_not_found=True)
        state = getattr(info, "creation_state", None) if info else None
        name = getattr(state, "name", str(state)) if state is not None else ""
        if name.endswith("_COMPLETED"):
            return "sudah tersedia"
        with contextlib.redirect_stdout(io.StringIO()):
            api.benchmarks_tasks_push_cli(
                task_id, str(path), wait=900, poll_interval=10
            )
    return "dipush ke Kaggle"


def _run_log_text(api, run_id: int) -> str:
    from kagglesdk.benchmarks.types.benchmark_tasks_api_service import (
        ApiGetBenchmarkTaskRunLogsRequest,
    )

    try:
        with api.build_kaggle_client() as kaggle:
            request = ApiGetBenchmarkTaskRunLogsRequest()
            request.run_id = run_id
            response = api.with_retry(
                kaggle.benchmarks.benchmark_tasks_api_client.get_benchmark_task_run_logs
            )(request)
        if "text/event-stream" in (response.headers.get("Content-Type") or ""):
            lines = []
            for line in response.iter_lines():
                text = line.decode("utf-8", "replace") if isinstance(line, bytes) else line
                if text.startswith("data:"):
                    raw = text[5:].lstrip()
                    try:
                        entry = json.loads(raw)
                    except ValueError:
                        entry = raw
                    lines.append(
                        entry.get("data", "") if isinstance(entry, dict) else str(entry)
                    )
            return "\n".join(lines)
        try:
            entries = json.loads(response.text)
        except ValueError:
            return response.text
        if isinstance(entries, list):
            return "\n".join(
                item.get("data", "") if isinstance(item, dict) else str(item)
                for item in entries
            )
        return response.text
    except Exception:  # logs may not exist yet
        return ""


def _parse_run_log(log: str, state_name: str) -> dict[str, Any]:
    summary = re.search(
        r"RESULT:\s*(\d+)\s+out of\s+(\d+)\s+assertions passed", log
    )
    if summary:
        passed = int(summary.group(1)) == int(summary.group(2))
    else:
        passed = state_name.endswith("_COMPLETED") and "❌ Fail" not in log

    assertions = []
    for line in log.splitlines():
        if "✅ Pass" in line or "❌ Fail" in line:
            positive = "✅ Pass" in line
            expectation = re.sub(
                r"^(?:\s*\d+\s+)?\S+:\s*", "", line.split("✅")[0].split("❌")[0]
            ).strip()
            assertions.append({"passed": positive, "expectation": expectation})

    output_match = re.search(
        r"\[RESPONSE:[^\]]*\]\s*\n(.*?)\n[-=]{10,}", log, re.DOTALL
    )
    cost_match = re.search(r"Cost:\s*\$([\d.]+)", log)
    tokens_match = re.search(r"Input:\s*(\d+)\s*·\s*Output:\s*(\d+)", log)
    latency_match = re.search(r"Latency:\s*(\d+)\s*ms", log)
    return {
        "passed": passed,
        "assertions": assertions,
        "output": (output_match.group(1).strip() if output_match else log[-1200:]),
        "error": None if passed else (state_name.rsplit("_", 1)[-1].title() + " (lihat output)"),
        "prompt_tokens": int(tokens_match.group(1)) if tokens_match else 0,
        "completion_tokens": int(tokens_match.group(2)) if tokens_match else 0,
        "cost_usd": float(cost_match.group(1)) if cost_match else 0.0,
        "latency_ms": int(latency_match.group(1)) if latency_match else 0,
        "duration_ms": 0,
    }


def _kaggle_tool_source(tools: list[dict[str, Any]] | None) -> str:
    """Build notebook code that turns OpenAI tools into kbench callables."""
    definitions: list[dict[str, Any]] = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function") or {}
        if not isinstance(function, dict) or not function.get("name"):
            continue
        definitions.append(
            {
                "name": str(function["name"]),
                "description": str(function.get("description") or ""),
                "parameters": function.get("parameters") or {},
            }
        )
    return (
        "TOOL_DEFS = "
        + json.dumps(definitions, ensure_ascii=False)
        + "\n\n"
        + _kaggle_tool_code()
    )


def _kaggle_tool_code() -> str:
    """Notebook helper that converts OpenAI tools into kbench callables."""
    return '''import inspect
from typing import Any

_TYPE_MAP = {
    "string": str, "integer": int, "number": float,
    "boolean": bool, "array": list, "object": dict,
}


def _build_tools(definitions):
    tools = []
    for definition in definitions or []:
        try:
            parameters = definition.get("parameters") or {}
            props = parameters.get("properties") or {}
            required = set(parameters.get("required") or [])
            params = []
            for name, spec in props.items():
                annotation = _TYPE_MAP.get(spec.get("type"), Any)
                if name in required:
                    params.append(inspect.Parameter(
                        name, inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        annotation=annotation
                    ))
                else:
                    params.append(inspect.Parameter(
                        name, inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        default=None, annotation=annotation,
                    ))

            def stub(**kwargs):
                return kwargs

            stub.__name__ = definition["name"]
            stub.__doc__ = definition.get("description") or ""
            stub.__signature__ = inspect.Signature(params)
            tools.append(stub)
        except Exception:
            pass
    return tools


TOOLS = _build_tools(TOOL_DEFS)
'''


def _kaggle_chat_system(payload: "ChatRequest") -> str:
    """System prompt sent to the Kaggle-hosted chat task."""
    history = "\n".join(
        f"{item.role.upper()}: {item.content}" for item in payload.messages[:-1]
    )
    system = (payload.system or "") + (
        f"\n\nRiwayat percakapan sebelumnya:\n{history}" if history else ""
    )
    if payload.tools:
        names = [
            str(tool.get("function", {}).get("name") or "")
            for tool in payload.tools
            if isinstance(tool, dict)
        ]
        example = json.dumps(
            {
                "tool_calls": [
                    {
                        "id": "call_1",
                        "name": names[0] if names else "nama_tool",
                        "arguments": {},
                    }
                ]
            },
            ensure_ascii=False,
        )
        system += (
            "\n\nFUNCTION CALLING MODE\n"
            "Anda memiliki tool/function berikut dalam format OpenAI (JSON):\n"
            + json.dumps(payload.tools, ensure_ascii=False, indent=2)
            + "\n\nBila anda perlu memanggil tool, balas HANYA dengan objek JSON "
            "valid seperti ini: "
            + example
            + "\nSertakan semua panggilan di dalam array \"tool_calls\". Isi "
            "\"arguments\" dengan object JSON sesuai skema tool. Jangan tulis "
            "penjelasan, markdown, atau code fence. Bila tidak ada tool yang "
            "perlu dipanggil, jawab seperti biasa dengan teks.\n"
            "Nama tool yang diizinkan: "
            + ", ".join(name for name in names if name)
        )
        choice = payload.tool_choice
        if isinstance(choice, dict):
            function = choice.get("function")
            required_name = (
                function.get("name") if isinstance(function, dict) else None
            )
            if required_name:
                system += f"\nWAJIB memanggil tool: {required_name}."
        elif isinstance(choice, str):
            if choice.strip().lower() == "required":
                system += "\nWAJIB memanggil minimal satu tool."
            elif choice.strip().lower() == "none":
                system += "\nJangan panggil tool apa pun; jawab dengan teks biasa."
    return system


def _kaggle_respond_code() -> str:
    """Notebook helper that calls the LLM with bounded output tokens.

    Kaggle reserves quota based on the requested max output tokens.  Without
    an explicit limit the reservation uses the model maximum, which can exceed
    the remaining quota and make the run fail with HTTP 403.
    """
    return '''def _respond(llm, system, tools, max_tokens, reasoning):
    base = {}
    if max_tokens:
        key = (
            "max_output_tokens"
            if str(getattr(llm, "model", "") or "").startswith("google/")
            else "max_tokens"
        )
        base[key] = int(max_tokens)
    if reasoning and reasoning != "none":
        base["reasoning"] = reasoning
    attempts = []
    if tools:
        attempts.append(dict(base, tools=tools))
    attempts.append(dict(base))
    attempts.append({k: v for k, v in base.items() if k != "reasoning"})
    attempts.append({})
    last = None
    for kwargs in attempts:
        try:
            return llm.respond(system=system or None, **kwargs)
        except Exception as exc:
            text = str(exc).lower()
            if "quota" in text or "permission" in text or "403" in text:
                raise
            last = exc
    if last is not None:
        raise last
    return llm.respond(system=system or None)


'''


def _kaggle_chat_source(payload: "ChatRequest") -> str:
    """Notebook source that answers one chat turn on Kaggle infrastructure."""
    system = _kaggle_chat_system(payload)
    tool_source = _kaggle_tool_source(payload.tools)
    return f'''import json

import kaggle_benchmarks as kbench
from kaggle_benchmarks import actors

SYSTEM = {system!r}
MESSAGES = {[{"role": m.role, "content": m.content} for m in payload.messages]!r}
MAX_TOKENS = {payload.max_tokens!r}
REASONING = {payload.reasoning_effort!r}

{tool_source}

{_kaggle_respond_code()}

@kbench.task(name="kas-chat", description="One chat turn executed on Kaggle.")
def kas_chat(llm):
    with kbench.chats.new("kas-chat"):
        actors.user.send(MESSAGES[-1]["content"])
        response = _respond(llm, SYSTEM, TOOLS, MAX_TOKENS, REASONING)

    calls = []
    for tc in (getattr(response, "tool_calls", None) or []):
        calls.append({{
            "id": getattr(tc, "call_id", None),
            "name": getattr(tc, "name", None),
            "arguments": getattr(tc, "arguments", {{}}),
        }})
    usage = getattr(response, "usage", None)
    result = {{
        "content": response.content,
        "tool_calls": calls,
        "finish_reason": "tool_calls" if calls else "stop",
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
        "cost_usd": (
            getattr(usage, "total_cost_nanodollars", None) or 0
        ) / 1_000_000_000,
        "latency_ms": getattr(usage, "total_backend_latency_ms", None) or 0,
    }}
    with open("chat_result.json", "w") as handle:
        json.dump(result, handle)


kas_chat.run(kbench.llm)
'''


def _wait_for_task_creation(api, kaggle, task_id: str, timeout: int = 900) -> None:
    """Wait until Kaggle finishes validating a newly pushed task version."""
    from kagglesdk.benchmarks.types.benchmark_tasks_api_service import (
        BenchmarkTaskVersionCreationState as State,
    )

    pending = {
        State.BENCHMARK_TASK_VERSION_CREATION_STATE_QUEUED,
        State.BENCHMARK_TASK_VERSION_CREATION_STATE_RUNNING,
        State.BENCHMARK_TASK_VERSION_CREATION_STATE_VALIDATING,
    }
    deadline = time.monotonic() + timeout
    while True:
        info = api._get_benchmark_task(task_id, kaggle, allow_not_found=True)
        state = getattr(info, "creation_state", None) if info else None
        if state == State.BENCHMARK_TASK_VERSION_CREATION_STATE_COMPLETED:
            return
        if state not in pending:
            error = getattr(info, "creation_error_message", None) or getattr(
                info, "error", None
            )
            detail = f" ({error})" if error else ""
            raise RuntimeError(f"Pembuatan task Kaggle gagal: {state}{detail}")
        if time.monotonic() > deadline:
            raise TimeoutError("Validasi task Kaggle melewati batas waktu 15 menit.")
        time.sleep(5)


def _push_kaggle_task_source(
    api,
    task_id: str,
    source: str,
    validation_model_slug: str | None = None,
) -> str:
    """Push an explicit notebook source (always creates a new version).

    Kaggle validates every new task version by running it with the account's
    default model.  When ``validation_model_slug`` is given, the validation
    stage is pointed at the model the user actually selected.  That validation
    run already produces the chat artifact, so callers can reuse it instead of
    scheduling a second run (and avoid the extra default-model run).
    """
    KAGGLE_TASK_DIR.mkdir(parents=True, exist_ok=True)
    path = KAGGLE_TASK_DIR / f"{task_id}.py"
    path.write_text(source, encoding="utf-8")

    if validation_model_slug:
        try:
            from kagglesdk.benchmarks.types.benchmark_tasks_api_service import (
                ApiCreateBenchmarkTaskRequest,
                ApiTaskCreationValidationConfig,
                ApiValidationStage,
                BenchmarkTaskValidationStage,
            )
        except ImportError:  # older kagglesdk: fall back to the CLI flow
            validation_model_slug = None

    if validation_model_slug:
        api._validate_task_in_file(task_id, str(path), source)
        notebook = api._convert_py_to_notebook(source)
        with api.build_kaggle_client() as kaggle:
            request = ApiCreateBenchmarkTaskRequest()
            request.slug = task_id
            request.text = notebook
            config = ApiTaskCreationValidationConfig()
            stage = ApiValidationStage()
            stage.type = (
                BenchmarkTaskValidationStage
                .BENCHMARK_TASK_VALIDATION_STAGE_DEFAULT_CANDIDATE
            )
            stage.default_model_version_slug = validation_model_slug
            config.validation_stages = [stage]
            request.validation_config = config
            with contextlib.redirect_stdout(io.StringIO()):
                response = api.with_retry(
                    kaggle.benchmarks.benchmark_tasks_api_client
                    .create_benchmark_task
                )(request)
                error = getattr(response, "error", None)
                if error:
                    raise ValueError(f"Failed to push task: {error}")
                _wait_for_task_creation(api, kaggle, task_id)
        return "validated"

    with contextlib.redirect_stdout(io.StringIO()):
        api.benchmarks_tasks_push_cli(task_id, str(path), wait=900, poll_interval=10)
    return "pushed"


def _download_kaggle_file(api, task_id: str, version_slug: str, run_id: int, name: str) -> dict[str, Any] | None:
    target = DATA_DIR / "kaggle_runs"
    target.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        api.benchmarks_tasks_download_cli(
            task_id, model=version_slug, output=str(target), force=True
        )
    candidates = [
        path
        for path in (target / task_id).rglob(name)
        if str(run_id) in str(path.parent)
    ]
    if not candidates:
        candidates = list((target / task_id).rglob(name))
    if not candidates:
        return None
    path = max(candidates, key=lambda item: item.stat().st_mtime)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


KAGGLE_RELAY_TASK_ID = "kas-chat-relay-v2"
_kaggle_relay_lock = threading.Lock()
_kaggle_relay_pending: dict[str, Any] | None = None

_kaggle_chat_lock = threading.Lock()


def _kaggle_relay_token() -> str:
    """Stable token embedded in the Kaggle task and checked by our endpoint."""
    secret = (os.getenv("ADMIN_TOKEN") or "kaggle-ai-studio").encode("utf-8")
    return hmac.new(secret, b"kaggle-chat-relay-v1", hashlib.sha256).hexdigest()


def _kaggle_relay_available() -> bool:
    """Relay needs a public HTTPS URL that Kaggle notebooks can reach."""
    if os.getenv("KAGGLE_CHAT_RELAY", "1").strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }:
        return False
    base = PUBLIC_BASE_URL.lower()
    return (
        base.startswith("https://")
        and "localhost" not in base
        and "127.0.0.1" not in base
        and "0.0.0.0" not in base
    )


def _set_kaggle_relay_pending(payload: dict[str, Any]) -> None:
    global _kaggle_relay_pending
    with _kaggle_relay_lock:
        _kaggle_relay_pending = payload


def _clear_kaggle_relay_pending() -> None:
    global _kaggle_relay_pending
    with _kaggle_relay_lock:
        _kaggle_relay_pending = None


def _kaggle_relay_payload(payload: "ChatRequest") -> dict[str, Any]:
    return {
        "messages": [
            {"role": message.role, "content": message.content}
            for message in payload.messages
        ],
        "system": _kaggle_chat_system(payload),
        "max_tokens": payload.max_tokens,
        "reasoning_effort": payload.reasoning_effort,
        "tools": payload.tools,
        "tool_choice": payload.tool_choice,
    }


def _kaggle_relay_source() -> str:
    """Static notebook source reused for every chat run.

    The source contains no conversation data.  It fetches the pending turn
    from our relay endpoint, so the same Kaggle task version can be scheduled
    again and again without pushing a new version.
    """
    relay_url = (
        f"{PUBLIC_BASE_URL}/api/kaggle-chat/next?token={_kaggle_relay_token()}"
    )
    return f'''import json
import urllib.request

import kaggle_benchmarks as kbench
from kaggle_benchmarks import actors

RELAY_URL = {relay_url!r}
_HEADERS = {{
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json",
}}
with urllib.request.urlopen(
    urllib.request.Request(RELAY_URL, headers=_HEADERS), timeout=60
) as _response:
    PAYLOAD = json.loads(_response.read().decode("utf-8"))

SYSTEM = str(PAYLOAD.get("system") or "")
MESSAGES = PAYLOAD.get("messages") or []
MAX_TOKENS = int(PAYLOAD.get("max_tokens") or 2048)
REASONING = PAYLOAD.get("reasoning_effort")
TOOL_DEFS = PAYLOAD.get("tools") or []

{_kaggle_tool_code()}

{_kaggle_respond_code()}

@kbench.task(
    name={KAGGLE_RELAY_TASK_ID!r},
    description="One chat turn executed on Kaggle (reused relay session).",
)
def kas_chat(llm):
    with kbench.chats.new({KAGGLE_RELAY_TASK_ID!r}):
        actors.user.send(MESSAGES[-1]["content"])
        response = _respond(llm, SYSTEM, TOOLS, MAX_TOKENS, REASONING)

    calls = []
    for tc in (getattr(response, "tool_calls", None) or []):
        calls.append({{
            "id": getattr(tc, "call_id", None),
            "name": getattr(tc, "name", None),
            "arguments": getattr(tc, "arguments", {{}}),
        }})
    usage = getattr(response, "usage", None)
    result = {{
        "content": response.content,
        "tool_calls": calls,
        "finish_reason": "tool_calls" if calls else "stop",
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
        "cost_usd": (
            getattr(usage, "total_cost_nanodollars", None) or 0
        ) / 1_000_000_000,
        "latency_ms": getattr(usage, "total_backend_latency_ms", None) or 0,
    }}
    with open("chat_result.json", "w") as handle:
        json.dump(result, handle)


kas_chat.run(kbench.llm)
'''


def _kaggle_run_ids(api, task_id: str, version_slug: str) -> set[int]:
    with api.build_kaggle_client() as kaggle:
        runs = api._fetch_task_runs(kaggle, task_id, models=[version_slug])
    return {int(run.id) for run in runs}


def _schedule_kaggle_run(api, task_id: str, version_slug: str) -> None:
    from kagglesdk.benchmarks.types.benchmark_tasks_api_service import (
        ApiBatchScheduleBenchmarkTaskRunsRequest,
    )

    with api.build_kaggle_client() as kaggle:
        request = ApiBatchScheduleBenchmarkTaskRunsRequest()
        request.task_slugs = [api._make_task_slug(task_id)]
        request.model_version_slugs = [version_slug]
        api.with_retry(
            kaggle.benchmarks.benchmark_tasks_api_client
            .batch_schedule_benchmark_task_runs
        )(request)


def _wait_for_new_kaggle_run(
    api,
    task_id: str,
    version_slug: str,
    known_ids: set[int],
    status_cb: Any = None,
) -> Any:
    deadline = time.monotonic() + 900
    last_state = None
    while True:
        with api.build_kaggle_client() as kaggle:
            runs = api._fetch_task_runs(kaggle, task_id, models=[version_slug])
        candidates = [run for run in runs if int(run.id) not in known_ids]
        if candidates:
            run = max(candidates, key=lambda item: int(item.id))
            state_name = getattr(run.state, "name", str(run.state))
            if status_cb and state_name != last_state:
                last_state = state_name
                status_cb(f"Run Kaggle: {state_name.rsplit('_', 1)[-1].title()}")
            if state_name.endswith(_TERMINAL_SUFFIXES):
                return run
        if time.monotonic() > deadline:
            raise TimeoutError("Run chat Kaggle melewati batas waktu 15 menit.")
        time.sleep(6)


def _kaggle_chat_turn_relay(
    entry: dict[str, Any],
    payload: ChatRequest,
    status_cb: Any = None,
) -> dict[str, Any]:
    """Reuse one Kaggle task version for every chat turn."""
    with _kaggle_chat_lock:
        version_slug = entry.get("version_slug") or _version_slug(payload.model)
        api = creds._get_api()
        _set_kaggle_relay_pending(_kaggle_relay_payload(payload))
        try:
            with api.build_kaggle_client() as kaggle:
                info = api._get_benchmark_task(
                    KAGGLE_RELAY_TASK_ID, kaggle, allow_not_found=True
                )
            state_name = (
                getattr(info.creation_state, "name", str(info.creation_state))
                if info is not None
                else None
            )
            failed_states = (
                "_ERRORED",
                "_VALIDATION_FAILED",
                "_NO_MODEL_SPECIFIED",
            )
            created = info is None or (
                state_name is not None and state_name.endswith(failed_states)
            )
            if status_cb:
                status_cb(
                    "Membuat sesi Kaggle (sekali)…"
                    if created
                    else "Menyiapkan sesi Kaggle…"
                )
            if created:
                note = _push_kaggle_task_source(
                    api,
                    KAGGLE_RELAY_TASK_ID,
                    _kaggle_relay_source(),
                    validation_model_slug=version_slug,
                )
                logger.info("Relay task created (%s)", note)
            elif not state_name.endswith("_COMPLETED"):
                with api.build_kaggle_client() as kaggle:
                    _wait_for_task_creation(api, kaggle, KAGGLE_RELAY_TASK_ID)

            if status_cb:
                status_cb(
                    "Sesi siap; menjalankan pesan pertama…"
                    if created
                    else "Menjalankan di sesi Kaggle yang sama…"
                )
            known_ids: set[int] = set()
            if not created:
                known_ids = _kaggle_run_ids(api, KAGGLE_RELAY_TASK_ID, version_slug)
                _schedule_kaggle_run(api, KAGGLE_RELAY_TASK_ID, version_slug)
            run = _wait_for_new_kaggle_run(
                api,
                KAGGLE_RELAY_TASK_ID,
                version_slug,
                known_ids,
                status_cb,
            )
            state_name = getattr(run.state, "name", str(run.state))
            if state_name.endswith("_ERRORED"):
                detail = getattr(run, "error_message", "") or "Run gagal."
                raise RuntimeError(detail)

            result = _download_kaggle_file(
                api,
                KAGGLE_RELAY_TASK_ID,
                version_slug,
                int(run.id),
                "chat_result.json",
            )
            if result is None:
                raise RuntimeError(
                    "File hasil chat tidak ditemukan di artifact Kaggle."
                )
            tool_calls = result.get("tool_calls")
            return {
                "content": str(result.get("content") or ""),
                "tool_calls": tool_calls if isinstance(tool_calls, list) else [],
                "finish_reason": str(result.get("finish_reason") or ""),
                "prompt_tokens": int(result.get("input_tokens") or 0),
                "completion_tokens": int(result.get("output_tokens") or 0),
                "cost_usd": float(result.get("cost_usd") or 0),
                "latency_ms": int(result.get("latency_ms") or 0),
                "version_slug": version_slug,
            }
        finally:
            _clear_kaggle_relay_pending()


def _kaggle_chat_turn_legacy(
    entry: dict[str, Any],
    payload: ChatRequest,
    status_cb: Any = None,
) -> dict[str, Any]:
    """Run one chat turn on Kaggle infrastructure and return its artifact.

    Kaggle only exposes the full model catalog to notebook runs, so this is the
    fallback used by the provider gateway for models that are not available
    through the local Model Proxy token.  Runs are serialized because the
    Kaggle CLI returns the most recent run for a task/model pair.
    """
    with _kaggle_chat_lock:
        version_slug = entry.get("version_slug") or _version_slug(payload.model)
        api = creds._get_api()
        if status_cb:
            status_cb("Mengirim task ke Kaggle…")
        note = _push_kaggle_task_source(
            api,
            "kas-chat",
            _kaggle_chat_source(payload),
            validation_model_slug=version_slug,
        )
        validated = note == "validated"
        if status_cb:
            status_cb(
                "Task divalidasi dengan model pilihan; mengambil hasil…"
                if validated
                else f"{note}; menjadwalkan run…"
            )

        if not validated:
            from kagglesdk.benchmarks.types.benchmark_tasks_api_service import (
                ApiBatchScheduleBenchmarkTaskRunsRequest,
            )

            with api.build_kaggle_client() as kaggle:
                request = ApiBatchScheduleBenchmarkTaskRunsRequest()
                request.task_slugs = [api._make_task_slug("kas-chat")]
                request.model_version_slugs = [version_slug]
                api.with_retry(
                    kaggle.benchmarks.benchmark_tasks_api_client
                    .batch_schedule_benchmark_task_runs
                )(request)

        deadline = time.monotonic() + 900
        run = None
        last_state = None
        while True:
            with api.build_kaggle_client() as kaggle:
                runs = api._fetch_task_runs(kaggle, "kas-chat", models=[version_slug])
            if runs:
                run = runs[0]
                state_name = getattr(run.state, "name", str(run.state))
                if status_cb and state_name != last_state:
                    last_state = state_name
                    status_cb(f"Run Kaggle: {state_name.rsplit('_', 1)[-1].title()}")
                if state_name.endswith(_TERMINAL_SUFFIXES):
                    break
            if time.monotonic() > deadline:
                raise TimeoutError("Run chat Kaggle melewati batas waktu 15 menit.")
            time.sleep(6)

        if run is None:
            raise RuntimeError("Run chat Kaggle tidak ditemukan.")
        result = _download_kaggle_file(
            api, "kas-chat", version_slug, int(run.id), "chat_result.json"
        )
        if result is None:
            raise RuntimeError("File hasil chat tidak ditemukan di artifact Kaggle.")
        tool_calls = result.get("tool_calls")
        return {
            "content": str(result.get("content") or ""),
            "tool_calls": tool_calls if isinstance(tool_calls, list) else [],
            "finish_reason": str(result.get("finish_reason") or ""),
            "prompt_tokens": int(result.get("input_tokens") or 0),
            "completion_tokens": int(result.get("output_tokens") or 0),
            "cost_usd": float(result.get("cost_usd") or 0),
            "latency_ms": int(result.get("latency_ms") or 0),
            "version_slug": version_slug,
        }


def kaggle_chat_turn(
    entry: dict[str, Any],
    payload: ChatRequest,
    status_cb: Any = None,
) -> dict[str, Any]:
    """Run one chat turn, preferring a persistent Kaggle worker session."""
    if _kaggle_relay_available():
        worker_enabled = os.getenv("KAGGLE_CHAT_WORKER", "1").strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        if worker_enabled:
            try:
                return _kaggle_chat_turn_worker(entry, payload, status_cb)
            except _WorkerSetupError as exc:
                logger.warning("Worker Kaggle gagal disiapkan: %s", exc)
            except TimeoutError:
                raise
        try:
            return _kaggle_chat_turn_relay(entry, payload, status_cb)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Relay Kaggle gagal: %s", exc)
    return _kaggle_chat_turn_legacy(entry, payload, status_cb)


KAGGLE_WORKER_TASK_ID = "kas-chat-worker-v4"
_kaggle_worker_lock = threading.Lock()
_worker_states: dict[str, dict[str, Any]] = {}
_job_states: dict[str, dict[str, Any]] = {}
_job_queues: dict[str, deque[str]] = {}
_worker_setup_locks: dict[str, threading.Lock] = {}
_WORKER_LIFETIME = 14400
_WORKER_IDLE_TIMEOUT = 7200
_WORKER_START_TIMEOUT = 240
_JOB_TIMEOUT = 180


class _WorkerSetupError(RuntimeError):
    """Raised before any chat job was submitted to a Kaggle worker."""


def _check_relay_token(token: str) -> None:
    if not hmac.compare_digest(token, _kaggle_relay_token()):
        raise HTTPException(status_code=403, detail="Token relay tidak valid.")


def _save_worker_state(model_slug: str, state: dict[str, Any]) -> None:
    with _db_lock, db_connect() as conn:
        conn.execute(
            """
            INSERT INTO kaggle_workers
                (model_slug, worker_id, ready, last_seen, started_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(model_slug) DO UPDATE SET
                worker_id = excluded.worker_id,
                ready = excluded.ready,
                last_seen = excluded.last_seen,
                started_at = excluded.started_at
            """,
            (
                model_slug,
                str(state.get("worker_id") or ""),
                int(bool(state.get("ready"))),
                float(state.get("last_seen") or time.time()),
                float(state.get("started_at") or time.time()),
            ),
        )


def _delete_worker_state(model_slug: str) -> None:
    with _db_lock, db_connect() as conn:
        conn.execute(
            "DELETE FROM kaggle_workers WHERE model_slug = ?", (model_slug,)
        )


def _load_worker_states() -> None:
    """Restore live workers after a server restart."""
    if _worker_states:
        return
    now = time.time()
    with _db_lock, db_connect() as conn:
        rows = conn.execute("SELECT * FROM kaggle_workers").fetchall()
    for row in rows:
        model_slug = str(row["model_slug"])
        expired = (
            now - float(row["last_seen"]) > _WORKER_IDLE_TIMEOUT
            or now - float(row["started_at"]) > _WORKER_LIFETIME
        )
        if expired:
            _delete_worker_state(model_slug)
            continue
        with _kaggle_worker_lock:
            _worker_states[model_slug] = {
                "worker_id": str(row["worker_id"]),
                "bootstrap": False,
                "ready": bool(row["ready"]),
                "last_seen": float(row["last_seen"]),
                "started_at": float(row["started_at"]),
            }
    if rows:
        logger.info("Restored %d Kaggle worker session(s)", len(rows))


def _worker_invalidate(model_slug: str) -> None:
    with _kaggle_worker_lock:
        _worker_states.pop(model_slug, None)
        queue = _job_queues.get(model_slug)
        if queue is not None:
            queue.clear()
    _delete_worker_state(model_slug)


def _kaggle_worker_source() -> str:
    """Persistent notebook: polls for jobs and posts results back to us."""
    return f'''import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

import kaggle_benchmarks as kbench
from kaggle_benchmarks import actors

BASE = {PUBLIC_BASE_URL!r}
TOKEN = {_kaggle_relay_token()!r}
TASK_NAME = {KAGGLE_WORKER_TASK_ID!r}
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"


def _request(method, path, params=None, data=None):
    url = BASE + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    payload = None
    headers = {{"User-Agent": UA, "Accept": "application/json"}}
    if data is not None:
        payload = json.dumps(data).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        url, data=payload, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read().decode("utf-8")
            return json.loads(raw) if raw else None
    except Exception:
        # Origin/Cloudflare may briefly fail (502) during a server restart.
        # Never let a transient relay error kill the long-lived worker.
        return None


TOOL_DEFS = []

{_kaggle_tool_code()}

{_kaggle_respond_code()}

@kbench.task(
    name={KAGGLE_WORKER_TASK_ID!r},
    description="Persistent chat worker that handles many turns in one run.",
)
def chat_worker(llm):
    model = str(getattr(llm, "model", "") or os.getenv("LLM_DEFAULT", ""))
    model_slug = model.split("/")[-1].replace("@", "-")
    config = _request(
        "GET",
        "/api/kaggle-chat/worker/config",
        {{"token": TOKEN, "model": model_slug}},
    )
    if not config:
        return
    worker_id = str(config["worker_id"])

    if config.get("bootstrap"):
        # Validation run: consume the seed job and exit quickly.
        _request(
            "GET",
            "/api/kaggle-chat/next",
            {{"token": TOKEN, "model": model_slug, "worker_id": worker_id}},
        )
        _request(
            "POST",
            "/api/kaggle-chat/worker/stopped",
            params={{"token": TOKEN, "model": model_slug, "worker_id": worker_id}},
        )
        return

    _request(
        "POST",
        "/api/kaggle-chat/worker/ready",
        params={{"token": TOKEN, "model": model_slug, "worker_id": worker_id}},
        data={{"model": model_slug, "worker_id": worker_id}},
    )
    started = time.monotonic()
    last_activity = started
    last_heartbeat = 0.0
    lifetime = int(config.get("lifetime", {_WORKER_LIFETIME}))
    idle_timeout = int(config.get("idle_timeout", {_WORKER_IDLE_TIMEOUT}))

    while (
        time.monotonic() - started < lifetime
        and time.monotonic() - last_activity < idle_timeout
    ):
        if time.monotonic() - last_heartbeat >= 10:
            _request(
                "POST",
                "/api/kaggle-chat/worker/heartbeat",
                params={{"token": TOKEN, "model": model_slug, "worker_id": worker_id}},
                data={{"model": model_slug, "worker_id": worker_id}},
            )
            last_heartbeat = time.monotonic()
        job = _request(
            "GET",
            "/api/kaggle-chat/next",
            {{"token": TOKEN, "model": model_slug, "worker_id": worker_id}},
        )
        if job:
            last_activity = time.monotonic()
            if job.get("stop"):
                break
            data = job.get("payload") or {{}}
            system = str(data.get("system") or "")
            messages = data.get("messages") or []
            tools = _build_tools(data.get("tools") or [])
            max_tokens = int(data.get("max_tokens") or 2048)
            reasoning = data.get("reasoning_effort")
            try:
                with kbench.chats.new(TASK_NAME):
                    actors.user.send(messages[-1]["content"])
                    response = _respond(
                        llm, system, tools, max_tokens, reasoning
                    )
            except Exception as exc:
                # Report the failure instead of dying, so the gateway can
                # return an error without starting another Kaggle run.
                _request(
                    "POST",
                    "/api/kaggle-chat/result",
                    params={{"token": TOKEN}},
                    data={{
                        "job_id": job["id"],
                        "worker_id": worker_id,
                        "model": model_slug,
                        "error": str(exc),
                    }},
                )
                continue

            calls = []
            for tc in (getattr(response, "tool_calls", None) or []):
                calls.append({{
                    "id": getattr(tc, "call_id", None),
                    "name": getattr(tc, "name", None),
                    "arguments": getattr(tc, "arguments", {{}}),
                }})
            usage = getattr(response, "usage", None)
            result = {{
                "content": response.content,
                "tool_calls": calls,
                "finish_reason": "tool_calls" if calls else "stop",
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                "cost_usd": (
                    getattr(usage, "total_cost_nanodollars", None) or 0
                ) / 1_000_000_000,
                "latency_ms": getattr(usage, "total_backend_latency_ms", None) or 0,
            }}
            _request(
                "POST",
                "/api/kaggle-chat/result",
                params={{"token": TOKEN}},
                data={{
                    "job_id": job["id"],
                    "worker_id": worker_id,
                    "model": model_slug,
                    "result": result,
                }},
            )
        else:
            time.sleep(2)

    _request(
        "POST",
        "/api/kaggle-chat/worker/stopped",
        params={{"token": TOKEN, "model": model_slug, "worker_id": worker_id}},
    )


chat_worker.run(kbench.llm)
'''


def _worker_setup_lock(model_slug: str) -> threading.Lock:
    """One setup lock per model so concurrent turns share a single worker run."""
    with _kaggle_worker_lock:
        lock = _worker_setup_locks.get(model_slug)
        if lock is None:
            lock = threading.Lock()
            _worker_setup_locks[model_slug] = lock
        return lock


def _ensure_kaggle_worker(
    api,
    model_slug: str,
    version_slug: str,
    status_cb: Any = None,
) -> dict[str, Any]:
    # OpenCode (and other clients) may send several turns at once, e.g. a chat
    # request plus a title request.  Without this lock every concurrent turn
    # schedules its own Kaggle run, so a single conversation ends up with two
    # worker sessions.  Serialize setup per model and let the second caller
    # reuse the worker created by the first.
    with _worker_setup_lock(model_slug):
        return _ensure_kaggle_worker_locked(api, model_slug, version_slug, status_cb)


def _ensure_kaggle_worker_locked(
    api,
    model_slug: str,
    version_slug: str,
    status_cb: Any = None,
) -> dict[str, Any]:
    with _kaggle_worker_lock:
        state = _worker_states.get(model_slug)
        if (
            state
            and state.get("ready")
            and time.time() - state.get("last_seen", 0) < 90
        ):
            return state

    try:
        with api.build_kaggle_client() as kaggle:
            info = api._get_benchmark_task(
                KAGGLE_WORKER_TASK_ID, kaggle, allow_not_found=True
            )
        state_name = (
            getattr(info.creation_state, "name", str(info.creation_state))
            if info is not None
            else None
        )
        failed_states = ("_ERRORED", "_VALIDATION_FAILED", "_NO_MODEL_SPECIFIED")
        needs_create = info is None or (
            state_name is not None and state_name.endswith(failed_states)
        )
        bootstrap_id = None
        if needs_create:
            bootstrap_id = uuid.uuid4().hex
            with _kaggle_worker_lock:
                _worker_states[model_slug] = {
                    "worker_id": bootstrap_id,
                    "bootstrap": True,
                    "ready": False,
                    "last_seen": time.time(),
                    "started_at": time.time(),
                }
                _job_states[bootstrap_id] = {
                    "status": "pending",
                    "model": model_slug,
                    "payload": {"bootstrap": True},
                    "created": time.time(),
                }
                _job_queues.setdefault(model_slug, deque()).append(bootstrap_id)
            if status_cb:
                status_cb("Membuat sesi kerja Kaggle (sekali)…")
            _push_kaggle_task_source(
                api,
                KAGGLE_WORKER_TASK_ID,
                _kaggle_worker_source(),
                validation_model_slug=version_slug,
            )
        elif state_name and not state_name.endswith("_COMPLETED"):
            with api.build_kaggle_client() as kaggle:
                _wait_for_task_creation(api, kaggle, KAGGLE_WORKER_TASK_ID)

        if not needs_create:
            # A previously started worker may have become ready while we were
            # talking to the Kaggle API; reuse it instead of starting another.
            with _kaggle_worker_lock:
                current = _worker_states.get(model_slug)
                if (
                    current
                    and current.get("ready")
                    and time.time() - current.get("last_seen", 0) < 90
                ):
                    return current

        worker_id = uuid.uuid4().hex
        with _kaggle_worker_lock:
            if bootstrap_id:
                _job_states.pop(bootstrap_id, None)
            state = {
                "worker_id": worker_id,
                "bootstrap": False,
                "ready": False,
                "last_seen": time.time(),
                "started_at": time.time(),
            }
            _worker_states[model_slug] = state
            _save_worker_state(model_slug, state)
        if status_cb:
            status_cb("Menjalankan worker Kaggle…")
        _schedule_kaggle_run(api, KAGGLE_WORKER_TASK_ID, version_slug)
    except Exception as exc:
        _worker_invalidate(model_slug)
        raise _WorkerSetupError(str(exc)) from exc

    deadline = time.monotonic() + _WORKER_START_TIMEOUT
    while time.monotonic() < deadline:
        with _kaggle_worker_lock:
            current = _worker_states.get(model_slug)
            if (
                current
                and current.get("ready")
                and time.time() - current.get("last_seen", 0) < 90
            ):
                return current
        time.sleep(1)
    _worker_invalidate(model_slug)
    raise _WorkerSetupError("Worker Kaggle tidak siap dalam batas waktu.")


def _kaggle_chat_turn_worker(
    entry: dict[str, Any],
    payload: ChatRequest,
    status_cb: Any = None,
) -> dict[str, Any]:
    """Chat through a long-lived Kaggle worker; no run per message."""
    version_slug = entry.get("version_slug") or _version_slug(payload.model)
    model_slug = version_slug
    api = creds._get_api()

    for attempt in range(2):
        state = _ensure_kaggle_worker(api, model_slug, version_slug, status_cb)
        job_id = uuid.uuid4().hex
        with _kaggle_worker_lock:
            _job_states[job_id] = {
                "status": "pending",
                "model": model_slug,
                "payload": _kaggle_relay_payload(payload),
                "created": time.time(),
            }
            _job_queues.setdefault(model_slug, deque()).append(job_id)
        if status_cb and attempt == 0:
            status_cb("Mengirim ke sesi Kaggle yang aktif…")

        result = None
        deadline = time.monotonic() + _JOB_TIMEOUT
        while time.monotonic() < deadline:
            with _kaggle_worker_lock:
                job = _job_states.get(job_id)
                if job and job.get("status") == "done":
                    result = job.get("result") or {}
                    break
                if job and job.get("status") == "error":
                    raise RuntimeError(str(job.get("error") or "Worker gagal."))
            time.sleep(0.4)
        with _kaggle_worker_lock:
            _job_states.pop(job_id, None)
            if result is None:
                queue = _job_queues.get(model_slug)
                if queue is not None and job_id in queue:
                    queue.remove(job_id)
        if result is not None:
            tool_calls = result.get("tool_calls")
            return {
                "content": str(result.get("content") or ""),
                "tool_calls": tool_calls if isinstance(tool_calls, list) else [],
                "finish_reason": str(result.get("finish_reason") or ""),
                "prompt_tokens": int(result.get("input_tokens") or 0),
                "completion_tokens": int(result.get("output_tokens") or 0),
                "cost_usd": float(result.get("cost_usd") or 0),
                "latency_ms": int(result.get("latency_ms") or 0),
                "version_slug": version_slug,
            }
        _worker_invalidate(model_slug)
    raise TimeoutError("Worker Kaggle tidak merespons tepat waktu.")


@app.get("/api/kaggle-chat/worker/config")
def kaggle_worker_config(token: str = "", model: str = "") -> JSONResponse:
    _check_relay_token(token)
    logger.info("Kaggle worker config requested for %s", model)
    with _kaggle_worker_lock:
        state = _worker_states.get(model)
        if not state:
            raise HTTPException(status_code=404, detail="Worker tidak terdaftar.")
        payload = {
            "worker_id": state["worker_id"],
            "bootstrap": bool(state.get("bootstrap")),
            "idle_timeout": _WORKER_IDLE_TIMEOUT,
            "lifetime": _WORKER_LIFETIME,
        }
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.post("/api/kaggle-chat/worker/ready")
@app.post("/api/kaggle-chat/worker/heartbeat")
@app.post("/api/kaggle-chat/worker/stopped")
def kaggle_worker_signal(
    request: Request,
    token: str = "",
    model: str = "",
    worker_id: str = "",
    body: dict[str, Any] = Body(default={}),
) -> JSONResponse:
    _check_relay_token(token)
    logger.info("Kaggle worker signal for %s (%s)", model, worker_id[:8])
    path = request.url.path.rsplit("/", 1)[-1]
    with _kaggle_worker_lock:
        state = _worker_states.get(model)
        if state and state.get("worker_id") == worker_id:
            state["last_seen"] = time.time()
            if path == "ready":
                state["ready"] = True
            elif path == "stopped":
                state["ready"] = False
            if path == "stopped":
                _delete_worker_state(model)
            else:
                _save_worker_state(model, state)
    return JSONResponse({"ok": True})


@app.post("/api/kaggle-chat/result")
def kaggle_worker_result(
    token: str = "",
    body: dict[str, Any] = Body(...),
) -> JSONResponse:
    _check_relay_token(token)
    model = str(body.get("model") or "")
    worker_id = str(body.get("worker_id") or "")
    job_id = str(body.get("job_id") or "")
    with _kaggle_worker_lock:
        state = _worker_states.get(model)
        if state and state.get("worker_id") != worker_id:
            raise HTTPException(status_code=409, detail="Worker sudah usang.")
        job = _job_states.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job tidak ditemukan.")
        if body.get("error"):
            job["error"] = str(body["error"])
            job["status"] = "error"
        else:
            job["result"] = body.get("result") or {}
            job["status"] = "done"
    return JSONResponse({"ok": True})


@app.get("/api/kaggle-chat/next")
def kaggle_chat_next(
    token: str = "",
    model: str = "",
    worker_id: str = "",
) -> JSONResponse:
    """Return the next pending chat job to a Kaggle relay or worker."""
    _check_relay_token(token)

    if model and worker_id:
        with _kaggle_worker_lock:
            state = _worker_states.get(model)
            if not state or state.get("worker_id") != worker_id:
                # Tell the orphaned run to exit instead of leaving it polling
                # (and consuming a Kaggle session) until its lifetime expires.
                return JSONResponse(
                    {"stop": True}, headers={"Cache-Control": "no-store"}
                )
            queue = _job_queues.get(model)
            while queue:
                job_id = queue.popleft()
                job = _job_states.get(job_id)
                if job and job.get("status") == "pending":
                    response = {
                        "id": job_id,
                        "payload": job.get("payload") or {},
                        "bootstrap": bool((job.get("payload") or {}).get("bootstrap")),
                    }
                    return JSONResponse(
                        response, headers={"Cache-Control": "no-store"}
                    )
        raise HTTPException(status_code=404, detail="Tidak ada pesan tertunda.")

    with _kaggle_relay_lock:
        payload = _kaggle_relay_pending
    if payload is None:
        raise HTTPException(status_code=404, detail="Tidak ada pesan tertunda.")
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


@app.post("/api/chat-kaggle")
def chat_kaggle(payload: ChatRequest) -> StreamingResponse:
    """Chat with any catalog model by running one turn on Kaggle infrastructure."""
    entry = model_info(payload.model)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model tidak dikenal: {payload.model}")
    if not payload.messages:
        raise HTTPException(status_code=400, detail="Pesan tidak boleh kosong.")

    events: queue.Queue = queue.Queue()
    started = time.perf_counter()

    def worker() -> None:
        try:
            events.put(
                (
                    "meta",
                    {
                        "model": payload.model,
                        "model_name": entry["name"],
                        "mode": "kaggle",
                        "started_at": iso(utcnow()),
                    },
                )
            )
            result = kaggle_chat_turn(
                entry,
                payload,
                status_cb=lambda message: events.put(
                    ("status", {"message": message})
                ),
            )
            content = result["content"]
            prompt_tokens = result["prompt_tokens"]
            completion_tokens = result["completion_tokens"]
            cost = result["cost_usd"]
            latency = result["latency_ms"]
            events.put(("delta", {"text": content}))
            events.put(
                (
                    "usage",
                    {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                        "cost_usd": cost,
                        "latency_ms": latency,
                    },
                )
            )
            events.put(("done", {"content": content, "cost_usd": cost, "latency_ms": latency}))
            record_request(
                kind="chat",
                model=payload.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost,
                latency_ms=latency,
                status="ok",
                detail="kaggle",
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Kaggle chat failed")
            message = friendly_error(exc)
            record_request(
                kind="chat",
                model=payload.model,
                prompt_tokens=0,
                completion_tokens=0,
                cost_usd=0,
                latency_ms=int((time.perf_counter() - started) * 1000),
                status="error",
                detail=message,
            )
            events.put(("error", {"message": message}))
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True, name="kaggle-chat-worker").start()

    def generate():
        while True:
            try:
                item = events.get(timeout=15)
            except queue.Empty:
                yield ": ping\n\n"
                continue
            if item is None:
                break
            event, data = item
            yield sse(event, data)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _download_run_json(api, task_id: str, version_slug: str, run_id: int) -> dict[str, Any] | None:
    """Download the official .run.json artifact for a completed Kaggle run."""
    target = DATA_DIR / "kaggle_runs"
    target.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        api.benchmarks_tasks_download_cli(
            task_id, model=version_slug, output=str(target), force=True
        )
    candidates = [
        path
        for path in (target / task_id).rglob("*.run.json")
        if str(run_id) in path.name
    ]
    if not candidates:
        candidates = [
            path
            for path in (target / task_id).rglob("*.run.json")
            if _version_slug(str(json.loads(path.read_text()).get("modelVersion", {}).get("slug", "")))
            == _version_slug(version_slug)
        ]
    if not candidates:
        return None
    path = max(candidates, key=lambda item: item.stat().st_mtime)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _parse_run_json(data: dict[str, Any]) -> dict[str, Any]:
    state = str(data.get("state", ""))
    aggregated = next(
        (
            item.get("booleanResult")
            for item in data.get("results", [])
            if item.get("type") == "AGGREGATED"
        ),
        None,
    )
    assertions = [
        {
            "passed": str(item.get("status", "")).endswith("PASSED"),
            "expectation": item.get("expectation") or "",
        }
        for item in data.get("assertions", [])
    ]
    passed = bool(aggregated) if aggregated is not None else all(
        item["passed"] for item in assertions
    )

    outputs = []
    prompt_tokens = completion_tokens = cost_nano = latency = 0
    for conversation in data.get("conversations", []):
        for request in conversation.get("requests", []):
            for content in request.get("contents", []):
                if content.get("role") == "CONTENT_ROLE_ASSISTANT":
                    outputs.extend(
                        part.get("text", "")
                        for part in content.get("parts", [])
                        if part.get("text")
                    )
            metrics = request.get("metrics") or {}
            prompt_tokens += int(metrics.get("inputTokens") or 0)
            completion_tokens += int(metrics.get("outputTokens") or 0)
            cost_nano += int(metrics.get("inputTokensCostNanodollars") or 0)
            cost_nano += int(metrics.get("outputTokensCostNanodollars") or 0)
            latency += int(metrics.get("totalBackendLatencyMs") or 0)

    def _elapsed() -> int:
        try:
            start = parse_dt(data.get("startTime"))
            end = parse_dt(data.get("endTime"))
            if start and end:
                return int((end - start).total_seconds() * 1000)
        except Exception:  # noqa: BLE001
            pass
        return 0

    return {
        "passed": passed and state.endswith("_COMPLETED"),
        "assertions": assertions,
        "output": "\n".join(outputs).strip() or "(tanpa output teks)",
        "error": None if passed else ("Run gagal di Kaggle" if state.endswith("_ERRORED") else "Sebagian assertion gagal"),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": round(cost_nano / 1_000_000_000, 8),
        "latency_ms": latency,
        "duration_ms": _elapsed(),
    }


@app.post("/api/kaggle-benchmark")
def kaggle_benchmark(payload: KaggleBenchmarkRequest) -> StreamingResponse:
    """Run tasks on Kaggle infrastructure, which has the full model catalog."""
    task_ids = list(dict.fromkeys(payload.task_ids))
    model_slugs = list(dict.fromkeys(payload.models))
    if not task_ids or not model_slugs:
        raise HTTPException(status_code=400, detail="Pilih task dan model terlebih dahulu.")
    if len(model_slugs) > MAX_KAGGLE_BENCHMARK_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Maksimal {MAX_KAGGLE_BENCHMARK_MODELS} model per run Kaggle.",
        )
    tasks = []
    for task_id in task_ids:
        task = kbench_tasks.TASKS_BY_ID.get(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"Task tidak dikenal: {task_id}")
        tasks.append(task)
    models = []
    for slug in model_slugs:
        entry = model_info(slug)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Model tidak dikenal: {slug}")
        models.append(entry)

    total = len(tasks) * len(models)
    events: queue.Queue = queue.Queue()

    def worker() -> None:
        started = time.perf_counter()
        results: list[dict[str, Any]] = []
        try:
            api = creds._get_api()
            events.put(
                (
                    "start",
                    {
                        "total": total,
                        "mode": "kaggle",
                        "tasks": [{"id": t["id"], "name": t["name"]} for t in tasks],
                        "models": [{"slug": m["slug"], "name": m["name"]} for m in models],
                    },
                )
            )
            for task in tasks:
                note = _ensure_kaggle_task(api, task["id"])
                events.put(
                    (
                        "progress",
                        {
                            "done": len(results),
                            "total": total,
                            "task_name": task["name"],
                            "model_name": note,
                        },
                    )
                )
                version_slugs = [m.get("version_slug") or _version_slug(m["slug"]) for m in models]
                model_by_key = {
                    _version_slug(m["slug"]): m for m in models
                }
                from kagglesdk.benchmarks.types.benchmark_tasks_api_service import (
                    ApiBatchScheduleBenchmarkTaskRunsRequest,
                )

                with api.build_kaggle_client() as kaggle:
                    request = ApiBatchScheduleBenchmarkTaskRunsRequest()
                    request.task_slugs = [api._make_task_slug(task["id"])]
                    request.model_version_slugs = version_slugs
                    response = api.with_retry(
                        kaggle.benchmarks.benchmark_tasks_api_client.batch_schedule_benchmark_task_runs
                    )(request)

                deadline = time.monotonic() + payload.wait_seconds
                by_model: dict[str, Any] = {}
                while True:
                    with api.build_kaggle_client() as kaggle:
                        runs = api._fetch_task_runs(
                            kaggle, task["id"], models=version_slugs
                        )
                    by_model = {
                        _version_slug(str(run.model_version_slug)): run for run in runs
                    }
                    states = {
                        key: getattr(run.state, "name", str(run.state))
                        for key, run in by_model.items()
                    }
                    events.put(
                        (
                            "progress",
                            {
                                "done": len(results),
                                "total": total,
                                "task_name": task["name"],
                                "model_name": ", ".join(
                                    f"{key}: {name.rsplit('_', 1)[-1].title()}"
                                    for key, name in list(states.items())[:3]
                                )
                                or "Menunggu run dijadwalkan…",
                                "states": states,
                            },
                        )
                    )
                    scheduled_keys = {_version_slug(s) for s in version_slugs}
                    if scheduled_keys and scheduled_keys.issubset(by_model) and all(
                        name.endswith(_TERMINAL_SUFFIXES) for name in states.values()
                    ):
                        break
                    if time.monotonic() > deadline:
                        raise TimeoutError(
                            "Run Kaggle belum selesai dalam batas waktu. "
                            "Cek 'kaggle benchmarks tasks status " + task["id"] + "'."
                        )
                    time.sleep(8)

                for key, run in by_model.items():
                    model = model_by_key.get(key)
                    if model is None:
                        continue
                    state_name = getattr(run.state, "name", str(run.state))
                    artifact = _download_run_json(api, task["id"], key, int(run.id))
                    if artifact is not None:
                        parsed = _parse_run_json(artifact)
                    else:
                        parsed = _parse_run_log(
                            _run_log_text(api, int(run.id)), state_name
                        )
                    result = {
                        "task_id": task["id"],
                        "task_name": task["name"],
                        "model": model["slug"],
                        "model_name": model["name"],
                        **parsed,
                    }
                    if not parsed["passed"] and getattr(run, "error_message", None):
                        result["error"] = str(run.error_message)[:400]
                    results.append(result)
                    events.put(("result", result))

            passed = sum(1 for r in results if r["passed"])
            events.put(
                (
                    "done",
                    {
                        "total": total,
                        "passed": passed,
                        "failed": total - passed,
                        "errors": sum(1 for r in results if r.get("error")),
                        "cost_usd": round(
                            sum(float(r.get("cost_usd", 0)) for r in results), 8
                        ),
                        "duration_ms": int((time.perf_counter() - started) * 1000),
                        "results": results,
                    },
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Kaggle benchmark failed")
            events.put(("error", {"message": friendly_error(exc)}))
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True, name="kaggle-benchmark-worker").start()

    def generate():
        while True:
            try:
                item = events.get(timeout=15)
            except queue.Empty:
                yield ": ping\n\n"
                continue
            if item is None:
                break
            event, data = item
            yield sse(event, data)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Provider gateway bridge (OpenAI / Anthropic / Gemini)
# ---------------------------------------------------------------------------


def _provider_tool_names(tools: Any) -> set[str]:
    names: set[str] = set()
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function") or {}
        name = function.get("name") if isinstance(function, dict) else None
        if name:
            names.add(str(name))
    return names


def _provider_normalize_tool_calls(raw: Any, allowed: set[str]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return calls
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = str(
            item.get("name")
            or item.get("tool")
            or (item.get("function") or {}).get("name")
            or ""
        )
        if not name or (allowed and name not in allowed):
            continue
        arguments = item.get("arguments", item.get("args"))
        if arguments is None:
            arguments = {}
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
            except (TypeError, ValueError):
                parsed = {"value": arguments}
        else:
            parsed = arguments
        if not isinstance(parsed, dict):
            parsed = {"value": parsed}
        call_id = str(
            item.get("id")
            or item.get("call_id")
            or f"call_{uuid.uuid4().hex[:24]}"
        )
        calls.append(
            {
                "id": call_id,
                "name": name,
                "arguments": json.dumps(parsed, ensure_ascii=False),
            }
        )
    return calls


def _provider_extract_json_objects(text: str) -> list[str]:
    """Yield balanced top-level JSON objects found anywhere in *text*."""
    candidates: list[str] = []
    for fence in re.finditer(r"```(?:json)?\s*(.*?)```", text, re.S | re.I):
        candidates.append(fence.group(1).strip())
    for start, char in enumerate(text):
        if char != "{":
            continue
        depth = 0
        in_string = False
        escaped = False
        for end in range(start, len(text)):
            current = text[end]
            if in_string:
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    in_string = False
            elif current == '"':
                in_string = True
            elif current == "{":
                depth += 1
            elif current == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : end + 1])
                    break
    return candidates


def _provider_parse_tool_calls(
    content: str, tools: Any
) -> tuple[str, list[dict[str, Any]]]:
    """Extract JSON tool calls from a Kaggle chat completion."""
    allowed = _provider_tool_names(tools)
    text = str(content or "").strip()
    candidates = [text] + _provider_extract_json_objects(text)
    for candidate in candidates:
        if not candidate or not candidate.lstrip().startswith("{"):
            continue
        try:
            payload = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        if isinstance(payload.get("tool_calls"), list):
            calls = _provider_normalize_tool_calls(payload["tool_calls"], allowed)
            if calls:
                return "", calls
        if payload.get("name") and (not allowed or str(payload["name"]) in allowed):
            calls = _provider_normalize_tool_calls([payload], allowed)
            if calls:
                return "", calls
    return text, []


class _ProviderTracker:
    """Collects usage from the unified event stream for bookkeeping."""

    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cost_usd = 0.0
        self.text_chars = 0
        self.finish_reason: str | None = None
        self.status = "ok"
        self.detail = ""

    def observe(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "text":
            self.text_chars += len(str(event.get("text") or ""))
        elif kind == "reasoning":
            self.text_chars += len(str(event.get("text") or ""))
        elif kind == "usage":
            self.prompt_tokens = int(event.get("prompt_tokens") or 0)
            self.completion_tokens = int(event.get("completion_tokens") or 0)
            self.cost_usd = float(event.get("cost_usd") or 0)
        elif kind == "done":
            self.finish_reason = str(event.get("finish_reason") or "stop")
        elif kind == "error":
            self.status = "error"
            self.detail = str(event.get("message") or "error")


class ProviderBridge:
    """Adapter between the protocol gateway and Kaggle Model Proxy / Kaggle runs."""

    def list_models(self) -> list[dict[str, Any]]:
        statuses = model_statuses()
        items: list[dict[str, Any]] = []
        for model in get_catalog():
            row = statuses.get(model["slug"], {})
            available = row.get("available")
            items.append(
                {
                    **model,
                    "available": None if available is None else bool(available),
                }
            )
        return items

    def default_model(self) -> dict[str, Any] | None:
        preferred = os.getenv("PROVIDER_DEFAULT_MODEL", "google/gemini-3.5-flash-lite")
        entry = self.resolve_model(preferred)
        if entry is not None:
            return entry
        models = self.list_models()
        return models[0] if models else None

    def resolve_model(self, value: str) -> dict[str, Any] | None:
        from urllib.parse import unquote

        raw = unquote(str(value or "").strip())
        if not raw:
            return None
        if raw.startswith("models/"):
            raw = raw[len("models/") :]
        if raw.startswith("/"):
            raw = raw[1:]
        candidates = {raw, raw.casefold()}
        if ":" in raw and "/" not in raw:
            candidates.add(raw.replace(":", "/", 1))
        if raw.startswith("models/"):
            candidates.add(raw[len("models/") :])

        models = self.list_models()
        aliases: dict[str, list[dict[str, Any]]] = {}

        def add_alias(entry: dict[str, Any], alias: str | None) -> None:
            clean = str(alias or "").strip()
            if not clean:
                return
            aliases.setdefault(clean.casefold(), []).append(entry)

        for entry in models:
            slug = str(entry["slug"])
            version = str(entry.get("version_slug") or "")
            name = str(entry.get("name") or "")
            tail = slug.split("/")[-1]
            variants = {
                slug,
                version,
                name,
                tail,
                tail.replace("@", "-"),
                tail.split("@")[0],
            }
            for variant in variants:
                add_alias(entry, variant)
            # "google:gemini-x" and "provider/model-without-revision" aliases.
            if "/" in slug:
                provider, model_tail = slug.split("/", 1)
                add_alias(entry, f"{provider}:{model_tail}")
                add_alias(entry, f"{provider}/{model_tail.split('@')[0]}")

        for candidate in candidates:
            matches = aliases.get(candidate.casefold()) or []
            unique = {str(item["slug"]): item for item in matches}
            if len(unique) == 1:
                return next(iter(unique.values()))
        # Last resort: match only the tail after "/" (e.g. "anthropic/claude-x").
        if "/" in raw:
            tail = raw.split("/")[-1]
            matches = aliases.get(tail.casefold()) or []
            unique = {str(item["slug"]): item for item in matches}
            if len(unique) == 1:
                return next(iter(unique.values()))
        return None

    def remote_fallback_enabled(self) -> bool:
        value = os.getenv("PROVIDER_REMOTE_FALLBACK", "auto").strip().lower()
        return KBENCH_AVAILABLE and value not in {
            "0",
            "false",
            "off",
            "no",
            "local",
            "disabled",
        }

    def quota_error(self) -> str | None:
        try:
            data = creds.quota()
        except Exception:  # noqa: BLE001
            return None
        monthly = data.get("monthly") if isinstance(data, dict) else None
        if not monthly:
            return None
        try:
            remaining = float(monthly.get("remaining_usd", 1))
        except (TypeError, ValueError):
            return None
        if remaining < 0.005:
            return (
                "Sisa kuota bulanan kurang dari $0.005. Tunggu reset kuota "
                "Kaggle lalu coba lagi."
            )
        return None

    # -- routing ---------------------------------------------------------

    def stream(self, request_data: dict[str, Any]) -> Iterable[dict[str, Any]]:
        entry = self.resolve_model(str(request_data.get("model") or ""))
        if entry is None:
            yield {
                "type": "error",
                "status": 404,
                "code": "model_not_found",
                "message": (
                    "Model tidak dikenal. Lihat GET /v1/models untuk daftar "
                    "model yang tersedia."
                ),
            }
            return
        request_data["model"] = entry["slug"]

        tracker = _ProviderTracker()
        started = time.perf_counter()
        used_remote = False
        emitted = False
        force_remote = os.getenv("PROVIDER_REMOTE_ALL", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "all",
        }
        status_row = model_statuses().get(entry["slug"], {})
        use_remote = force_remote or (
            self.remote_fallback_enabled() and status_row.get("available") == 0
        )

        try:
            if use_remote:
                used_remote = True
                events = self._remote_events(request_data, entry)
            else:
                events = self._local_events(request_data)
            try:
                for event in events:
                    tracker.observe(event)
                    emitted = True
                    yield event
            except GeneratorExit:
                tracker.status = "aborted"
                raise
            except Exception as exc:  # noqa: BLE001
                if (
                    not emitted
                    and self.remote_fallback_enabled()
                    and _provider_model_unavailable(exc)
                ):
                    used_remote = True
                    logger.info(
                        "Provider: %s tidak tersedia lokal, beralih ke Kaggle: %s",
                        entry["slug"],
                        exc,
                    )
                    yield {
                        "type": "status",
                        "message": "Model dialihkan ke infrastruktur Kaggle…",
                    }
                    for event in self._remote_events(request_data, entry):
                        tracker.observe(event)
                        emitted = True
                        yield event
                else:
                    message = friendly_error(exc)
                    tracker.status = "error"
                    tracker.detail = message[:300]
                    logger.warning(
                        "Provider stream error (%s): %s", entry["slug"], exc
                    )
                    yield {
                        "type": "error",
                        "status": _provider_error_status(exc),
                        "message": message,
                    }
        finally:
            if not tracker.prompt_tokens:
                tracker.prompt_tokens = provider_gateway.estimate_messages_tokens(
                    request_data.get("messages") or []
                )
            if not tracker.completion_tokens and tracker.text_chars:
                tracker.completion_tokens = max(1, (tracker.text_chars + 3) // 4)
            record_request(
                kind=str(request_data.get("_kind") or "api"),
                model=entry["slug"],
                prompt_tokens=tracker.prompt_tokens,
                completion_tokens=tracker.completion_tokens,
                cost_usd=tracker.cost_usd,
                latency_ms=int((time.perf_counter() - started) * 1000),
                status=tracker.status,
                detail=tracker.detail
                or ("remote" if used_remote else "local"),
                api_key_id=request_data.get("_api_key_id"),
            )

    # -- local Model Proxy ------------------------------------------------

    def _openai_kwargs(self, request_data: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": request_data["model"],
            "messages": request_data["messages"],
            "max_tokens": int(request_data.get("max_tokens") or 2048),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if request_data.get("temperature") is not None:
            kwargs["temperature"] = float(request_data["temperature"])
        if request_data.get("top_p") is not None:
            kwargs["top_p"] = float(request_data["top_p"])
        if request_data.get("stop"):
            kwargs["stop"] = request_data["stop"]
        if request_data.get("tools"):
            kwargs["tools"] = request_data["tools"]
            if request_data.get("tool_choice"):
                kwargs["tool_choice"] = request_data["tool_choice"]
        if request_data.get("reasoning_effort"):
            kwargs["reasoning_effort"] = request_data["reasoning_effort"]
        if request_data.get("include_thoughts"):
            kwargs["extra_body"] = {"include_thoughts": True}
        return kwargs

    def _open_local_stream(self, request_data: dict[str, Any]):
        kwargs = self._openai_kwargs(request_data)
        last_error: Exception | None = None
        for attempt in range(6):
            try:
                return make_client(timeout=180).chat.completions.create(**kwargs)
            except openai.AuthenticationError as exc:
                last_error = exc
                if attempt == 0:
                    creds.refresh(force=True)
                    continue
                raise
            except openai.BadRequestError as exc:
                last_error = exc
                text = str(exc).lower()
                changed = False
                if "reasoning_effort" in kwargs and "reasoning" in text:
                    kwargs.pop("reasoning_effort", None)
                    changed = True
                elif "extra_body" in kwargs and (
                    "include_thoughts" in text or "extra_body" in text
                ):
                    kwargs.pop("extra_body", None)
                    changed = True
                elif "stream_options" in kwargs and (
                    "stream_options" in text or "include_usage" in text
                ):
                    kwargs.pop("stream_options", None)
                    changed = True
                elif "max_completion_tokens" in text and "max_tokens" in kwargs:
                    kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
                    changed = True
                elif "max_tokens" in text and "max_completion_tokens" in kwargs:
                    kwargs["max_tokens"] = kwargs.pop("max_completion_tokens")
                    changed = True
                elif "temperature" in text and "temperature" in kwargs:
                    kwargs.pop("temperature", None)
                    changed = True
                elif "top_p" in text and "top_p" in kwargs:
                    kwargs.pop("top_p", None)
                    changed = True
                elif "stop" in text and "stop" in kwargs:
                    kwargs.pop("stop", None)
                    changed = True
                if changed:
                    continue
                raise
        if last_error:
            raise last_error
        raise RuntimeError("Tidak bisa membuka stream Model Proxy.")

    def _local_events(
        self, request_data: dict[str, Any]
    ) -> Iterable[dict[str, Any]]:
        stream = self._open_local_stream(request_data)
        finish_reason: str | None = None
        splitter = (
            _ThinkTagSplitter()
            if request_data.get("reasoning_effort")
            or request_data.get("include_thoughts")
            else None
        )
        for chunk in stream:
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                prompt_tokens, completion_tokens = usage_tokens(usage)
                yield {
                    "type": "usage",
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "cost_usd": cost_from_usage(usage),
                }
            for choice in getattr(chunk, "choices", None) or []:
                delta = getattr(choice, "delta", None)
                if delta is not None:
                    reasoning = getattr(delta, "reasoning_content", None) or getattr(
                        delta, "reasoning", None
                    )
                    if reasoning:
                        yield {"type": "reasoning", "text": reasoning}
                    text = getattr(delta, "content", None)
                    if text:
                        if splitter is None:
                            yield {"type": "text", "text": text}
                        else:
                            for kind, piece in splitter.feed(text):
                                if piece:
                                    yield {"type": kind, "text": piece}
                    for position, call in enumerate(
                        getattr(delta, "tool_calls", None) or []
                    ):
                        function = getattr(call, "function", None)
                        yield {
                            "type": "tool_call",
                            "index": getattr(call, "index", position) or position,
                            "id": getattr(call, "id", None),
                            "name": getattr(function, "name", None),
                            "arguments": getattr(function, "arguments", None) or "",
                        }
                    legacy = getattr(delta, "function_call", None)
                    if legacy is not None:
                        yield {
                            "type": "tool_call",
                            "index": 0,
                            "id": None,
                            "name": getattr(legacy, "name", None),
                            "arguments": getattr(legacy, "arguments", None) or "",
                        }
                finish = getattr(choice, "finish_reason", None)
                if finish:
                    finish_reason = finish
        if splitter is not None:
            for kind, piece in splitter.flush():
                if piece:
                    yield {"type": kind, "text": piece}
        yield {"type": "done", "finish_reason": finish_reason or "stop"}

    # -- Kaggle fallback (full model catalog) -----------------------------

    def _remote_payload(
        self, request_data: dict[str, Any], entry: dict[str, Any]
    ) -> ChatRequest | None:
        system_parts: list[str] = []
        chat: list[ChatMessage] = []
        for message in request_data.get("messages") or []:
            role = str(message.get("role") or "user")
            text = provider_gateway.content_text(message.get("content"))
            if role == "system":
                if text.strip():
                    system_parts.append(text.strip())
            elif role == "tool":
                if text.strip():
                    chat.append(
                        ChatMessage(role="user", content=f"Hasil tool:\n{text}"[:24000])
                    )
            elif role in ("user", "assistant"):
                if role == "assistant":
                    calls = message.get("tool_calls")
                    if isinstance(calls, list) and calls:
                        summaries = []
                        for call in calls:
                            function = call.get("function") or {}
                            name = function.get("name") or call.get("name") or "tool"
                            args = function.get("arguments") or call.get("arguments") or "{}"
                            summaries.append(f"{name}({args})")
                        text = (text + "\n[tool_calls: " + ", ".join(summaries) + "]").strip()
                if text.strip():
                    chat.append(ChatMessage(role=role, content=text[:24000]))
        if not chat:
            return None
        if chat[-1].role != "user":
            chat.append(ChatMessage(role="user", content="Lanjutkan."))
        effort = str(request_data.get("reasoning_effort") or "").strip().lower()
        if effort not in {"low", "medium", "high"}:
            effort = None
        return ChatRequest(
            model=entry["slug"],
            messages=chat[-40:],
            system=("\n\n".join(system_parts)[:8000] or None),
            max_tokens=min(MAX_CHAT_TOKENS, int(request_data.get("max_tokens") or 2048)),
            reasoning_effort=effort,
            tools=request_data.get("tools") or None,
            tool_choice=request_data.get("tool_choice"),
        )

    def _remote_events(
        self, request_data: dict[str, Any], entry: dict[str, Any]
    ) -> Iterable[dict[str, Any]]:
        payload = self._remote_payload(request_data, entry)
        if payload is None:
            yield {
                "type": "error",
                "status": 400,
                "message": "Pesan terakhir harus berupa teks dari user.",
            }
            return

        events: queue.Queue = queue.Queue()

        def status_cb(message: str) -> None:
            events.put(("status", message))

        def worker() -> None:
            try:
                result = kaggle_chat_turn(entry, payload, status_cb=status_cb)
                events.put(("result", result))
            except Exception as exc:  # noqa: BLE001
                logger.exception("Provider Kaggle fallback failed")
                events.put(("error", friendly_error(exc)))
            finally:
                events.put(None)

        threading.Thread(
            target=worker, daemon=True, name="provider-kaggle-chat"
        ).start()

        result: dict[str, Any] | None = None
        while True:
            try:
                item = events.get(timeout=15)
            except queue.Empty:
                yield {"type": "ping"}
                continue
            if item is None:
                break
            kind, data = item
            if kind == "status":
                yield {"type": "status", "message": data}
            elif kind == "error":
                yield {"type": "error", "status": 502, "message": data}
                return
            elif kind == "result":
                result = data
                break

        if result is None:
            yield {
                "type": "error",
                "status": 502,
                "message": "Run Kaggle tidak mengembalikan hasil.",
            }
            return
        tools = request_data.get("tools")
        calls = _provider_normalize_tool_calls(
            result.get("tool_calls") or [], _provider_tool_names(tools)
        )
        content = str(result.get("content") or "")
        if not calls and tools:
            content, calls = _provider_parse_tool_calls(content, tools)
        for index in range(0, len(content), 240):
            yield {"type": "text", "text": content[index : index + 240]}
        for index, call in enumerate(calls):
            yield {
                "type": "tool_call",
                "index": index,
                "id": call["id"],
                "name": call["name"],
                "arguments": call["arguments"],
            }
        yield {
            "type": "usage",
            "prompt_tokens": int(result.get("prompt_tokens") or 0),
            "completion_tokens": int(result.get("completion_tokens") or 0),
            "cost_usd": float(result.get("cost_usd") or 0),
        }
        finish_reason = str(result.get("finish_reason") or "")
        yield {
            "type": "done",
            "finish_reason": finish_reason or ("tool_calls" if calls else "stop"),
        }


def _provider_error_status(exc: Exception) -> int:
    if isinstance(exc, openai.AuthenticationError):
        return 401
    if isinstance(exc, openai.PermissionDeniedError):
        return 403
    if isinstance(exc, openai.NotFoundError):
        return 404
    if isinstance(exc, openai.RateLimitError):
        return 429
    if isinstance(exc, openai.BadRequestError):
        return 400
    if isinstance(exc, (openai.APITimeoutError, TimeoutError)):
        return 504
    return 500


def _provider_model_unavailable(exc: Exception) -> bool:
    if isinstance(exc, (openai.NotFoundError, openai.PermissionDeniedError)):
        return True
    if isinstance(exc, openai.AuthenticationError):
        return True
    if isinstance(exc, openai.BadRequestError):
        text = str(exc).lower()
        return any(
            marker in text
            for marker in (
                "model not found",
                "model_not_found",
                "does not exist",
                "not available",
                "unsupported model",
                "no access to model",
            )
        )
    return False


provider_gateway.register(
    app,
    ProviderBridge(),
    db_path=DB_PATH,
    base_url=PUBLIC_BASE_URL,
)

# The provider protocols are authenticated with API keys.  The original
# dashboard endpoints also spend Kaggle quota, so they are restricted to the
# same admin access (ADMIN_TOKEN, or a direct local/private request).  Public
# clients should use /v1/... and /v1beta/... with a generated API key.
PROTECTED_STUDIO_PATHS = {
    "/api/chat",
    "/api/chat-kaggle",
    "/api/benchmark",
    "/api/kaggle-benchmark",
    "/api/models/refresh",
    "/api/refresh",
}


@app.middleware("http")
async def protect_studio_api(request: Request, call_next):  # type: ignore[no-untyped-def]
    if (
        request.method != "OPTIONS"
        and request.url.path in PROTECTED_STUDIO_PATHS
        and not provider_gateway.admin_allowed(request)
    ):
        return JSONResponse(
            {
                "detail": (
                    "Endpoint ini memakai kuota Kaggle dan hanya tersedia untuk "
                    "admin. Set ADMIN_TOKEN lalu simpan di tab API, atau pakai "
                    "endpoint /v1/... dengan token API."
                )
            },
            status_code=401,
        )
    return await call_next(request)


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    _load_worker_states()
    start_background_tasks()


if __name__ == "__main__":
    init_db()
    _load_worker_states()
    start_background_tasks()
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
