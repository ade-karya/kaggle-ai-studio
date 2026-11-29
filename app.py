"""Kaggle AI Studio — a local web app for Kaggle's $100/month AI quota.

The app talks to the same Kaggle Model Proxy used by the official
`kaggle-benchmarks` library.  It provides:

* a streaming multi-model chat UI,
* benchmark tasks executed with the real `kaggle-benchmarks` task runner,
* live quota tracking (daily $10 / monthly $100 by default),
* automatic refresh of the short-lived Model Proxy token.

Run with:  python app.py   (listens on 0.0.0.0:8000)
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import queue
import re
import sqlite3
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import openai
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
DATA_DIR = APP_DIR / "data"
VENDOR_DIR = APP_DIR / "vendor"
DB_PATH = DATA_DIR / "studio.db"
CREDENTIALS_PATH = DATA_DIR / "credentials.json"
KAGGLE_TOKEN_PATH = DATA_DIR / "kaggle_access_token"

DATA_DIR.mkdir(parents=True, exist_ok=True)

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

APP_VERSION = "1.0.0"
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
                detail TEXT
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
            """
        )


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
) -> None:
    with _db_lock, db_connect() as conn:
        conn.execute(
            """
            INSERT INTO requests
              (ts, kind, model, prompt_tokens, completion_tokens, cost_usd,
               latency_ms, status, detail)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            ),
        )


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
                    content_parts.append(text)
                    yield sse("delta", {"text": text})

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


def _kaggle_chat_source(payload: "ChatRequest") -> str:
    """Notebook source that answers one chat turn on Kaggle infrastructure."""
    history = "\n".join(
        f"{item.role.upper()}: {item.content}" for item in payload.messages[:-1]
    )
    system = (payload.system or "") + (
        f"\n\nRiwayat percakapan sebelumnya:\n{history}" if history else ""
    )
    return f'''import json

import kaggle_benchmarks as kbench
from kaggle_benchmarks import actors

SYSTEM = {system!r}
MESSAGES = {[{"role": m.role, "content": m.content} for m in payload.messages]!r}
MAX_TOKENS = {payload.max_tokens!r}
REASONING = {payload.reasoning_effort!r}


@kbench.task(name="kas-chat", description="One chat turn executed on Kaggle.")
def kas_chat(llm):
    with kbench.chats.new("kas-chat"):
        actors.user.send(MESSAGES[-1]["content"])
        response = llm.respond(system=SYSTEM or None)

    usage = getattr(response, "usage", None)
    result = {{
        "content": response.content,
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


def _push_kaggle_task_source(api, task_id: str, source: str) -> str:
    """Push an explicit notebook source (always creates a new version)."""
    KAGGLE_TASK_DIR.mkdir(parents=True, exist_ok=True)
    path = KAGGLE_TASK_DIR / f"{task_id}.py"
    path.write_text(source, encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        api.benchmarks_tasks_push_cli(task_id, str(path), wait=900, poll_interval=10)
    return "task dikirim ke Kaggle"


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


@app.post("/api/chat-kaggle")
def chat_kaggle(payload: ChatRequest) -> StreamingResponse:
    """Chat with any catalog model by running one turn on Kaggle infrastructure."""
    entry = model_info(payload.model)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Model tidak dikenal: {payload.model}")
    if not payload.messages:
        raise HTTPException(status_code=400, detail="Pesan tidak boleh kosong.")

    version_slug = entry.get("version_slug") or _version_slug(payload.model)
    events: queue.Queue = queue.Queue()
    started = time.perf_counter()

    def worker() -> None:
        try:
            api = creds._get_api()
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
            events.put(("status", {"message": "Mengirim task ke Kaggle…"}))
            note = _push_kaggle_task_source(api, "kas-chat", _kaggle_chat_source(payload))
            events.put(("status", {"message": f"{note}; menjadwalkan run…"}))

            from kagglesdk.benchmarks.types.benchmark_tasks_api_service import (
                ApiBatchScheduleBenchmarkTaskRunsRequest,
            )

            with api.build_kaggle_client() as kaggle:
                request = ApiBatchScheduleBenchmarkTaskRunsRequest()
                request.task_slugs = [api._make_task_slug("kas-chat")]
                request.model_version_slugs = [version_slug]
                api.with_retry(
                    kaggle.benchmarks.benchmark_tasks_api_client.batch_schedule_benchmark_task_runs
                )(request)

            deadline = time.monotonic() + 900
            run = None
            while True:
                with api.build_kaggle_client() as kaggle:
                    runs = api._fetch_task_runs(kaggle, "kas-chat", models=[version_slug])
                if runs:
                    run = runs[0]
                    state_name = getattr(run.state, "name", str(run.state))
                    events.put(
                        (
                            "status",
                            {"message": f"Run Kaggle: {state_name.rsplit('_', 1)[-1].title()}"},
                        )
                    )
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
            content = str(result.get("content") or "")
            cost = float(result.get("cost_usd") or 0)
            latency = int(result.get("latency_ms") or 0)
            prompt_tokens = int(result.get("input_tokens") or 0)
            completion_tokens = int(result.get("output_tokens") or 0)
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


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    start_background_tasks()


if __name__ == "__main__":
    init_db()
    start_background_tasks()
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
