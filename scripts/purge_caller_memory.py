#!/usr/bin/env python3
"""Operator wipe / retention purge for caller memory (Stage D config-driven).

Examples:
  PYTHONPATH=src .venv/bin/python scripts/purge_caller_memory.py --user-id caller:91…:ramesh
  PYTHONPATH=src .venv/bin/python scripts/purge_caller_memory.py --phone +91… --person Ramesh
  PYTHONPATH=src .venv/bin/python scripts/purge_caller_memory.py --all-expired
  PYTHONPATH=src .venv/bin/python scripts/purge_caller_memory.py --show-retention-config
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv

from voice_agent.identity import user_id_for_person
from voice_agent.memory_mem0 import purge_expired_memories, purge_user_memories, require_memory_stack
from voice_agent.memory_session import clear_session, user_id_for_phone
from voice_agent.retention import retention_config
from voice_agent.settings import ENV_PATH


def main() -> None:
    load_dotenv(ENV_PATH if ENV_PATH.exists() else None, override=True)
    parser = argparse.ArgumentParser(description="Purge Phase 5/Stage D caller memory")
    parser.add_argument("--user-id", help="Mem0 user_id (e.g. caller:91…:name)")
    parser.add_argument("--phone", help="Caller phone")
    parser.add_argument("--person", help="Person name (with --phone) for phone+person key")
    parser.add_argument(
        "--all-expired",
        action="store_true",
        help="Delete Mem0 points older than MEMORY_RETENTION_DAYS (active default)",
    )
    parser.add_argument(
        "--show-retention-config",
        action="store_true",
        help="Print configurable retention windows and exit",
    )
    args = parser.parse_args()

    if args.show_retention_config:
        print(retention_config())
        return

    if not args.user_id and not args.phone and not args.all_expired:
        parser.error("Provide --user-id, --phone, --all-expired, and/or --show-retention-config")

    require_memory_stack()

    if args.all_expired:
        n = purge_expired_memories()
        cfg = retention_config()
        print(
            f"purged_expired={n} retention_config={cfg} "
            "(tiers honored via payload.retention_tier: active/churned/never_onboarded)"
        )

    uid = args.user_id or ""
    if not uid and args.phone and args.person:
        uid = user_id_for_person(args.phone, args.person)
    elif not uid and args.phone:
        uid = user_id_for_phone(args.phone)

    if uid:
        purge_user_memories(uid)
        if args.phone:
            clear_session(args.phone)
        print(f"purged_user={uid}")


if __name__ == "__main__":
    main()
