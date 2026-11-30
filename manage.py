#!/usr/bin/env python3
"""Manage API keys for the Kaggle AI Studio provider gateway.

Examples
--------
    python3 manage.py create-key "Laptop"
    python3 manage.py create-key --name "Claude Code" --days 30
    python3 manage.py list-keys
    python3 manage.py revoke-key 3
    python3 manage.py rotate-key 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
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
