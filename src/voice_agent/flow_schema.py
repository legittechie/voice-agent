"""JSON conversation flow schema + loader/validator (Retell-inspired, JSON-only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from voice_agent.settings import PROJECT_ROOT

DEFAULT_FLOWS_DIR = PROJECT_ROOT / "data" / "flows"
NODE_TYPES = frozenset({"conversation", "function", "logic_split", "end"})
EDGE_WHENS = frozenset({"always", "condition", "llm_intent"})


def flows_dir() -> Path:
    return DEFAULT_FLOWS_DIR


def flow_path(flow_id: str) -> Path:
    safe = (flow_id or "").strip()
    if not safe or "/" in safe or "\\" in safe or ".." in safe:
        raise ValueError(f"invalid flow_id: {flow_id!r}")
    return flows_dir() / f"{safe}.json"


def validate_flow(data: dict[str, Any]) -> list[str]:
    """Return list of validation errors (empty = ok)."""
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["flow must be a JSON object"]
    flow_id = str(data.get("id") or "").strip()
    if not flow_id:
        errs.append("missing id")
    start = str(data.get("start") or "").strip()
    nodes = data.get("nodes")
    if not isinstance(nodes, dict) or not nodes:
        errs.append("nodes must be a non-empty object")
        return errs
    if not start or start not in nodes:
        errs.append(f"start node missing or unknown: {start!r}")
    for nid, node in nodes.items():
        if not isinstance(node, dict):
            errs.append(f"node {nid}: must be object")
            continue
        ntype = str(node.get("type") or "").strip()
        if ntype not in NODE_TYPES:
            errs.append(f"node {nid}: bad type {ntype!r}")
        if ntype == "function" and not str(node.get("function") or "").strip():
            errs.append(f"node {nid}: function nodes require function")
        if ntype == "end":
            continue
        edges = node.get("edges")
        if edges is None:
            errs.append(f"node {nid}: missing edges")
            continue
        if not isinstance(edges, list):
            errs.append(f"node {nid}: edges must be list")
            continue
        for i, edge in enumerate(edges):
            if not isinstance(edge, dict):
                errs.append(f"node {nid} edge[{i}]: must be object")
                continue
            to = str(edge.get("to") or "").strip()
            when = str(edge.get("when") or "always").strip()
            if to not in nodes:
                errs.append(f"node {nid} edge[{i}]: unknown to={to!r}")
            if when not in EDGE_WHENS:
                errs.append(f"node {nid} edge[{i}]: bad when={when!r}")
            if when == "condition" and not str(edge.get("expr") or "").strip():
                errs.append(f"node {nid} edge[{i}]: condition needs expr")
            if when == "llm_intent" and not str(edge.get("intent") or "").strip():
                errs.append(f"node {nid} edge[{i}]: llm_intent needs intent")
    return errs


def load_flow(flow_id: str, *, path: Path | None = None) -> dict[str, Any]:
    p = path or flow_path(flow_id)
    if not p.is_file():
        raise RuntimeError(f"Flow file missing: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    errs = validate_flow(data)
    if errs:
        raise RuntimeError(f"Flow invalid ({p}): " + "; ".join(errs))
    if str(data.get("id") or "").strip() != flow_id and path is None:
        raise RuntimeError(
            f"Flow id mismatch: file={data.get('id')!r} expected={flow_id!r}"
        )
    return data
