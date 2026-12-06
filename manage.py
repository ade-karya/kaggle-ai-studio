#!/usr/bin/env python3
"""Manage API keys and OpenCode integration for the Kaggle AI Studio gateway.

Examples
--------
    python3 manage.py create-key "Laptop"
    python3 manage.py create-key --name "Claude Code" --days 30
    python3 manage.py list-keys
    python3 manage.py revoke-key 3
    python3 manage.py rotate-key 3
    python3 manage.py opencode-config --create-key
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
DB_PATH = DATA_DIR / "studio.db"

try:
    from dotenv import load_dotenv

    load_dotenv(APP_DIR / ".env")
    load_dotenv(DATA_DIR / ".env")
except ImportError:  # pragma: no cover
    pass

import provider  # noqa: E402


def _store() -> provider.KeyStore:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    store = provider.KeyStore(DB_PATH)
    store.ensure_schema()
    return store


def _print_key(secret: str, item: dict) -> None:
    print("Token API berhasil dibuat. Simpan sekarang; token tidak bisa")
    print("ditampilkan lagi.\n")
    print(f"  Nama   : {item['name']}")
    print(f"  Token  : {secret}")
    print(f"  Prefix : {item['prefix']}")
    if item.get("expires_at"):
        print(f"  Expiry : {item['expires_at']}")
    else:
        print("  Expiry : tidak pernah")
    print("\nGunakan sebagai:")
    print(f"  Authorization: Bearer {secret}")
    print(f"  x-api-key: {secret}")
    print(f"  x-goog-api-key: {secret}")


OPENCODE_NATIVE_PACKAGES = {
    # org prefix -> (OpenCode runtime package, gateway URL suffix)
    "anthropic": ("@opencode/ai/providers/anthropic", "/v1"),
    "google": ("@opencode/ai/providers/google", "/v1beta"),
    "openai": ("@opencode/ai/providers/openai/chat", "/v1"),
}
OPENCODE_PROVIDER_PACKAGE = "@opencode/ai/providers/openai-compatible"


def _opencode_config_path() -> Path:
    root = Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config")
    return root / "opencode" / "opencode.json"


def _gateway_root(url: str) -> str:
    root = url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return root


def _fetch_models(url: str) -> list[dict]:
    endpoint = url.rstrip("/") + "/api/models"
    try:
        with urllib.request.urlopen(endpoint, timeout=30) as response:
            payload = json.load(response)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"Tidak bisa membaca katalog dari {endpoint}: {exc}\n"
            "Pastikan aplikasi berjalan (python3 app.py)."
        ) from exc
    models = payload.get("models") if isinstance(payload, dict) else payload
    if not isinstance(models, list) or not models:
        raise SystemExit("Katalog model kosong atau formatnya tidak dikenal.")
    return [model for model in models if isinstance(model, dict) and model.get("slug")]


def _opencode_model(model: dict, root: str) -> dict:
    slug = str(model["slug"])
    capabilities = model.get("capabilities") or {}
    inputs = ["text"]
    if capabilities.get("vision"):
        inputs.append("image")
    item: dict = {
        "name": model.get("name") or slug,
        "capabilities": {"tools": True, "input": inputs, "output": ["text"]},
        "limit": {"context": 200000, "output": 16384},
    }
    input_rate = model.get("input_rate_per_mtok")
    output_rate = model.get("output_rate_per_mtok")
    if input_rate is not None and output_rate is not None:
        item["cost"] = {
            "input": float(input_rate),
            "output": float(output_rate),
        }
    org = slug.split("/", 1)[0]
    native = OPENCODE_NATIVE_PACKAGES.get(org)
    if native:
        package, suffix = native
        item["package"] = package
        item["settings"] = {"baseURL": root + suffix}
    return item


def command_opencode(args: argparse.Namespace) -> int:
    root = _gateway_root(args.url)
    models = _fetch_models(root)

    api_key = args.api_key or os.getenv("KAGGLE_AI_STUDIO_API_KEY")
    if not api_key:
        if not args.create_key:
            print(
                "Token API belum diberikan. Gunakan --api-key, set "
                "KAGGLE_AI_STUDIO_API_KEY, atau pakai --create-key.",
                file=sys.stderr,
            )
            return 1
        secret, _ = _store().create("OpenCode", None)
        api_key = secret
        # Keep stdout machine-readable for --stdout.
        print("Token API baru untuk OpenCode dibuat.", file=sys.stderr)

    provider = {
        "name": "Kaggle AI Studio",
        "env": ["KAGGLE_AI_STUDIO_API_KEY"],
        "package": OPENCODE_PROVIDER_PACKAGE,
        "settings": {"baseURL": root + "/v1", "apiKey": api_key},
        "models": {
            str(model["slug"]): _opencode_model(model, root) for model in models
        },
    }

    path = Path(args.config).expanduser() if args.config else _opencode_config_path()
    if path.exists():
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            print(f"Config {path} bukan JSON yang valid: {exc}", file=sys.stderr)
            return 1
    else:
        config = {"$schema": "https://opencode.ai/config.json"}
    providers = config.setdefault("providers", {})
    if not isinstance(providers, dict):
        print(f"Field 'providers' di {path} bukan object.", file=sys.stderr)
        return 1
    providers[args.provider_id] = provider
    config.setdefault("$schema", "https://opencode.ai/config.json")

    if args.stdout:
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return 0

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        backup = path.with_name(path.name + ".bak")
        shutil.copy2(path, backup)
    path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    try:
        path.chmod(0o600)
    except OSError:
        pass

    counts: dict[str, int] = {}
    for model in models:
        org = str(model["slug"]).split("/", 1)[0]
        counts[org] = counts.get(org, 0) + 1
    native = sum(counts.get(org, 0) for org in OPENCODE_NATIVE_PACKAGES)
    print(f"Config OpenCode diperbarui: {path}")
    print(f"Provider '{args.provider_id}': {len(models)} model ({native} native).")
    print("Claude → Anthropic Messages, Gemini → Google GenAI, GPT → OpenAI Chat.")
    print("Config dibaca otomatis oleh OpenCode; tidak perlu restart.")
    return 0


def command_create(args: argparse.Namespace) -> int:
    name = (args.name_opt or args.name or "API key").strip() or "API key"
    days = max(0, int(args.days or 0)) or None
    secret, item = _store().create(name, days)
    if args.json:
        print(json.dumps({"key": secret, "item": item}, ensure_ascii=False, indent=2))
    else:
        _print_key(secret, item)
    return 0


def command_list(args: argparse.Namespace) -> int:
    store = _store()
    keys = store.list()
    if args.json:
        print(json.dumps(keys, ensure_ascii=False, indent=2))
        return 0
    if not keys:
        print("Belum ada token. Buat dengan: python3 manage.py create-key \"nama\"")
        return 0
    header = f"{'ID':>4}  {'NAMA':<22} {'PREFIX':<16} {'STATUS':<8} {'REQ':>6} {'TOKEN':>10} {'COST':>10}  TERAKHIR"
    print(header)
    print("-" * len(header))
    for key in keys:
        status = "aktif" if key["active"] else ("dicabut" if key["revoked_at"] else "expired")
        last = (key["last_used_at"] or "-")[:19]
        print(
            f"{key['id']:>4}  {key['name'][:22]:<22} {key['prefix']:<16} "
            f"{status:<8} {key['request_count']:>6} {key['tokens']:>10} "
            f"${key['cost_usd']:>9.4f}  {last}"
        )
    total, active = store.counts()
    print(f"\n{active} aktif / {total} total token.")
    return 0


def command_revoke(args: argparse.Namespace) -> int:
    store = _store()
    if not store.revoke(int(args.key_id)):
        print(f"Token #{args.key_id} tidak ditemukan atau sudah dicabut.", file=sys.stderr)
        return 1
    print(f"Token #{args.key_id} dicabut.")
    return 0


def command_rotate(args: argparse.Namespace) -> int:
    store = _store()
    row = store.get(int(args.key_id))
    if row is None:
        print(f"Token #{args.key_id} tidak ditemukan.", file=sys.stderr)
        return 1
    store.revoke(int(args.key_id))
    secret, item = store.create(row["name"], None)
    if args.json:
        print(json.dumps({"key": secret, "item": item}, ensure_ascii=False, indent=2))
    else:
        print(f"Token lama #{args.key_id} dicabut.")
        _print_key(secret, item)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Kelola token API untuk provider gateway Kaggle AI Studio."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    opencode = sub.add_parser(
        "opencode-config",
        help="tulis provider native Kaggle ke config OpenCode",
    )
    opencode.add_argument(
        "--url", default="http://127.0.0.1:8000", help="base URL gateway"
    )
    opencode.add_argument("--api-key", help="token API gateway (sk-rio-...)")
    opencode.add_argument(
        "--create-key",
        action="store_true",
        help="buat token API baru bila --api-key tidak diberikan",
    )
    opencode.add_argument(
        "--config", help="path config OpenCode (default ~/.config/opencode/opencode.json)"
    )
    opencode.add_argument("--provider-id", default="kaggle")
    opencode.add_argument(
        "--stdout", action="store_true", help="cetak config, jangan tulis file"
    )
    opencode.set_defaults(func=command_opencode)

    create = sub.add_parser("create-key", help="buat token API baru")
    create.add_argument("name", nargs="?", help="nama token")
    create.add_argument("--name", dest="name_opt", help="nama token")
    create.add_argument(
        "--days", type=int, default=0, help="masa berlaku dalam hari (0 = selamanya)"
    )
    create.add_argument("--json", action="store_true", help="keluaran JSON")
    create.set_defaults(func=command_create)

    listing = sub.add_parser("list-keys", help="daftar token API")
    listing.add_argument("--json", action="store_true", help="keluaran JSON")
    listing.set_defaults(func=command_list)

    revoke = sub.add_parser("revoke-key", help="cabut token API")
    revoke.add_argument("key_id", type=int)
    revoke.set_defaults(func=command_revoke)

    rotate = sub.add_parser("rotate-key", help="cabut token lama dan buat pengganti")
    rotate.add_argument("key_id", type=int)
    rotate.add_argument("--json", action="store_true", help="keluaran JSON")
    rotate.set_defaults(func=command_rotate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
