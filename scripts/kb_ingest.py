#!/usr/bin/env python3
"""CLI: ingest / list knowledge bases for the Education & Awareness Copilot."""

from __future__ import annotations

import argparse
import json
import sys

from voice_agent.kb_manager import ingest_kb, list_kb_ids, load_manifest, search_kb


def main() -> int:
    parser = argparse.ArgumentParser(description="KB Manager ingest/search")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List kb_ids under data/kb/")
    p_list.set_defaults(fn="list")

    p_ingest = sub.add_parser("ingest", help="Ingest one kb_id")
    p_ingest.add_argument("kb_id")
    p_ingest.add_argument("--rebuild", action="store_true")
    p_ingest.set_defaults(fn="ingest")

    p_search = sub.add_parser("search", help="Hybrid search one kb_id")
    p_search.add_argument("kb_id")
    p_search.add_argument("query")
    p_search.add_argument("--lang", default="hi")
    p_search.set_defaults(fn="search")

    p_show = sub.add_parser("show", help="Print manifest")
    p_show.add_argument("kb_id")
    p_show.set_defaults(fn="show")

    args = parser.parse_args()
    if args.fn == "list":
        print(json.dumps(list_kb_ids(), indent=2))
        return 0
    if args.fn == "show":
        print(json.dumps(load_manifest(args.kb_id), indent=2, ensure_ascii=False))
        return 0
    if args.fn == "ingest":
        summary = ingest_kb(args.kb_id, rebuild=args.rebuild)
        print(json.dumps(summary, indent=2))
        return 0
    if args.fn == "search":
        result = search_kb(args.kb_id, args.query, preferred_lang=args.lang)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result.get("status") == "ok" else 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
