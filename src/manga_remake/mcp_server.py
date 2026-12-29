"""Zero-dependency stdio MCP control plane delegating to Manga Remake Studio HTTP API."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import httpx

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "manga-remake-studio"
SERVER_VERSION = "0.2.0"

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_project_status",
        "description": "Read active manga project summary, understanding completeness, page counts, and running job status.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "review_chapter_cast",
        "description": "List chapter characters with evidence quotes, sample story page indices, lock state, and gender conflict flags.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "chapter_id": {"type": "string", "description": "Optional chapter_id filter (e.g. 'ch1')."},
                "conflicts_only": {"type": "boolean", "description": "Return only characters with gender_status='conflict'."},
            },
        },
    },
    {
        "name": "update_character_profile",
        "description": "Save and lock a verified character profile override (gender, life_stage, appearance).",
        "inputSchema": {
            "type": "object",
            "required": ["char_id"],
            "properties": {
                "char_id": {"type": "string"},
                "gender_and_pronouns": {"type": "string"},
                "gender_status": {"type": "string", "enum": ["confirmed", "provisional", "unknown", "conflict"]},
                "life_stage": {
                    "type": "string",
                    "enum": ["child", "high_school_student", "young_adult", "adult", "middle_aged", "elderly", "unknown"],
                },
                "appearance": {"type": "string"},
                "reason": {"type": "string"},
                "locked": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "submit_conversion_job",
        "description": "Submit an async conversion ('auto') or visual QA & adaptive healing ('qa') job through the Studio server.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_type": {"type": "string", "enum": ["auto", "qa"], "default": "auto"},
                "pages": {"type": "array", "items": {"type": "integer"}, "description": "0-based page indices."},
                "force": {"type": "boolean", "default": False},
                "verify_qa": {"type": "boolean", "default": False},
                "max_reroll_candidates": {"type": "integer", "default": 3},
            },
        },
    },
    {
        "name": "get_job_status",
        "description": "Check running background job status and recent Studio logs.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_quality_report",
        "description": "Read hash-bound verification counts, defect breakdown, locked pages, and gender conflicts.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "roll_page_candidates",
        "description": "Generate N seed-distinct candidate renders for one unlocked page without clobbering existing history.",
        "inputSchema": {
            "type": "object",
            "required": ["page_index"],
            "properties": {
                "page_index": {"type": "integer"},
                "count": {"type": "integer", "default": 4},
            },
        },
    },
    {
        "name": "select_candidate",
        "description": "Select a generated candidate as active output for a page, optionally locking the page.",
        "inputSchema": {
            "type": "object",
            "required": ["page_index", "candidate_index"],
            "properties": {
                "page_index": {"type": "integer"},
                "candidate_index": {"type": "integer"},
                "lock": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "lock_page",
        "description": "Lock or unlock a page so batch conversion and QA rerolls skip locked outputs.",
        "inputSchema": {
            "type": "object",
            "required": ["page_index", "locked"],
            "properties": {
                "page_index": {"type": "integer"},
                "locked": {"type": "boolean"},
            },
        },
    },
    {
        "name": "resolve_cast_conflicts",
        "description": "Ask the local VLM agent to inspect real panel crops & dialogue evidence and auto-resolve conflicting character profiles.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "char_ids": {"type": "array", "items": {"type": "string"}, "description": "Optional list of char_ids to resolve; omit to resolve all conflicts."},
            },
        },
    },
]


def _normalize_api_url(api_url: str | None) -> str:
    raw = (api_url or os.environ.get("MANGA_REMAKE_API_URL") or "http://127.0.0.1:7868").strip()
    return raw.rstrip("/")


def call_mcp_tool(
    name: str,
    arguments: dict[str, Any] | None,
    *,
    api_url: str = "http://127.0.0.1:7868",
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Execute one MCP tool against the single-writer Studio HTTP API."""
    args = arguments or {}
    base = _normalize_api_url(api_url)
    owns_client = client is None
    http = client or httpx.Client(base_url=base, timeout=httpx.Timeout(30.0))
    try:
        def _req(method: str, path: str, **kwargs: Any) -> Any:
            resp = http.request(method, path, **kwargs)
            resp.raise_for_status()
            return resp.json()

        if name == "get_project_status":
            data = _req("GET", "/api/project")
            proj = data.get("project")
            if not proj:
                return {"project": None, "job": data.get("job")}
            pages = proj.get("pages") or []
            bm = proj.get("book_memory") or {}
            return {
                "project_id": proj.get("project_id"),
                "name": proj.get("name"),
                "total_pages": len(pages),
                "done_count": sum(1 for p in pages if p.get("status") == "done"),
                "locked_count": sum(1 for p in pages if p.get("locked")),
                "verified_count": sum(1 for p in pages if p.get("verification_status") == "verified"),
                "understanding_complete": bool(bm.get("understanding_complete")),
                "target_language": proj.get("target_language"),
                "text_mode": proj.get("text_mode"),
                "style_preset": proj.get("style_preset"),
                "job": data.get("job"),
            }

        if name == "review_chapter_cast":
            data = _req("GET", "/api/project/cast")
            chars = list(data.get("characters") or [])
            ch_id = str(args.get("chapter_id") or "").strip()
            conflicts_only = bool(args.get("conflicts_only", False))
            if ch_id:
                chars = [c for c in chars if ch_id in (c.get("chapter_ids") or [])]
            if conflicts_only:
                chars = [c for c in chars if c.get("gender_status") == "conflict"]
            return {
                "chapters": data.get("chapters") or [],
                "conflict_count": data.get("conflict_count", 0),
                "characters": chars,
            }

        if name == "update_character_profile":
            char_id = str(args["char_id"]).strip()
            fields: dict[str, Any] = {}
            for key in ("gender_and_pronouns", "gender_status", "life_stage", "appearance"):
                if key in args and args[key] is not None:
                    fields[key] = args[key]
            payload = {
                "fields": fields,
                "reason": str(args.get("reason") or "Updated via MCP control plane"),
                "locked": bool(args.get("locked", True)),
            }
            data = _req("PATCH", f"/api/project/characters/{char_id}", json=payload)
            return {"character": data.get("character"), "locked": payload["locked"]}

        if name == "submit_conversion_job":
            job_type = str(args.get("job_type") or "auto").strip().lower()
            route_map = {
                "auto": "/api/jobs/auto",
                "qa": "/api/jobs/qa",
                "understand": "/api/jobs/understand",
                "plan": "/api/jobs/plan-book",
                "plan_book": "/api/jobs/plan-book",
                "render": "/api/jobs/render",
                "resolve_cast": "/api/jobs/resolve-cast",
            }
            if job_type not in route_map:
                raise ValueError(f"Unsupported job_type '{job_type}'. Allowed: {', '.join(sorted(route_map))}")
            endpoint = route_map[job_type]
            payload: dict[str, Any] = {
                "page_indices": [int(i) for i in (args.get("pages") or [])],
                "force": bool(args.get("force", False)),
                "verify_qa": bool(args.get("verify_qa", False)),
                "max_reroll_candidates": int(args.get("max_reroll_candidates", 3)),
            }
            return _req("POST", endpoint, json=payload)

        if name == "get_job_status":
            return _req("GET", "/api/jobs/status")

        if name == "get_quality_report":
            return _req("GET", "/api/project/quality-report")

        if name == "roll_page_candidates":
            return _req(
                "POST",
                "/api/jobs/candidates",
                json={
                    "page_index": int(args["page_index"]),
                    "count": int(args.get("count", 4)),
                },
            )

        if name == "select_candidate":
            p_idx = int(args["page_index"])
            c_idx = int(args["candidate_index"])
            data = _req(
                "POST",
                f"/api/project/pages/{p_idx}/candidates/{c_idx}/select",
                json={"lock": bool(args.get("lock", False))},
            )
            pg = data.get("page") or {}
            return {
                "page_index": pg.get("index"),
                "selected_candidate": pg.get("selected_candidate"),
                "locked": pg.get("locked"),
                "verification_status": pg.get("verification_status"),
            }

        if name == "lock_page":
            p_idx = int(args["page_index"])
            data = _req(
                "POST",
                f"/api/project/pages/{p_idx}/lock",
                json={"locked": bool(args["locked"])},
            )
            pg = data.get("page") or {}
            return {"page_index": pg.get("index"), "locked": pg.get("locked")}

        if name == "resolve_cast_conflicts":
            return _req(
                "POST",
                "/api/jobs/resolve-cast",
                json={"char_ids": [str(x) for x in (args.get("char_ids") or [])]},
            )

        raise KeyError(f"Unknown MCP tool: {name}")
    finally:
        if owns_client:
            http.close()


def handle_jsonrpc_message(
    message: dict[str, Any],
    *,
    api_url: str = "http://127.0.0.1:7868",
    client: httpx.Client | None = None,
) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message; returns None for notifications."""
    msg_id = message.get("id")
    method = str(message.get("method") or "")
    params = message.get("params") or {}

    if method == "notifications/initialized" or msg_id is None and method.startswith("notifications/"):
        return None

    try:
        if method == "initialize":
            result = {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            }
            return {"jsonrpc": "2.0", "id": msg_id, "result": result}

        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            t_name = str(params.get("name") or "")
            t_args = params.get("arguments") or {}
            try:
                out = call_mcp_tool(t_name, t_args, api_url=api_url, client=client)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error calling {t_name}: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    except Exception as exc:
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32603, "message": str(exc)},
        }


def run_mcp_stdio(api_url: str | None = None) -> None:
    """Serve MCP JSON-RPC 2.0 over stdin/stdout (one JSON object per line)."""
    base = _normalize_api_url(api_url)
    with httpx.Client(base_url=base, timeout=httpx.Timeout(30.0)) as client:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                sys.stdout.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                continue
            resp = handle_jsonrpc_message(msg, api_url=base, client=client)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
