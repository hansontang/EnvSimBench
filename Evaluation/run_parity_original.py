#!/usr/bin/env python3
"""Reproducible Original-arm parity runner for EnvSimBench.

Preserves the exact byte-identical system/user prompt construction from upstream
`Evaluation/10.eval_model.py` while adding modern OpenAI API parameter support
(`reasoning_effort`, `max_completion_tokens`, optional `temperature`) and
reporting both corrected full post-state scoring and unmodified upstream scoring.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

VALID_MUTATION_TYPES: frozenset[str] = frozenset({"add", "modify", "update", "set"})
VALID_DELETE_TYPES: frozenset[str] = frozenset({"delete", "remove", "removed"})
MAX_LIST_INDEX = 1024
MAX_LIST_GROWTH = 256
_PARSE_ERRORS = (json.JSONDecodeError, ValueError, SyntaxError, TypeError)


def _try_parse(text: str) -> tuple[bool, Any]:
    try:
        return True, json.loads(text)
    except _PARSE_ERRORS:
        pass
    try:
        return True, ast.literal_eval(text)
    except _PARSE_ERRORS:
        return False, None


def action_to_call(action: Any) -> str:
    if not isinstance(action, dict):
        return str(action)
    name = action.get("name") or action.get("action") or "call"
    args = action.get("arguments") or action.get("args") or {}
    if isinstance(args, str):
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", args, re.IGNORECASE)
        if m:
            ok, parsed = _try_parse(m.group(1).strip())
            if ok:
                args = parsed
    try:
        arg_str = json.dumps(args, ensure_ascii=False)
    except (TypeError, ValueError):
        arg_str = str(args)
    return f"{name}({arg_str})"


def build_upstream_messages(
    env_code: str, config_before_json: str, call_str: str
) -> list[dict[str, str]]:
    """Construct exact upstream system/user messages from Evaluation/10.eval_model.py."""
    system_prompt = (
        f"Environment code:\n\n{env_code}\n\n"
        f"Initial config:\n{config_before_json}\n\n"
        "Instructions: You are given the environment code and the initial config. "
        "A tool call will be provided; you must predict the environment's textual feedback "
        "(exact output string) and any configuration changes that result from executing the tool. "
        "Only report config changes using types: add, modify, delete. "
        'Output ONLY a JSON object with keys: "feedback": string, '
        '"config_changes": [{"type":..., "path":..., "value": ...}]. '
        'If no config change, set "config_changes": []. Do not output other text.'
    )
    user_prompt = f"Tool call: {call_str}\n\nReturn the JSON as specified."
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def extract_json(text: Any) -> Any:
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None
    try:
        return json.loads(stripped)
    except _PARSE_ERRORS:
        pass
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped, re.IGNORECASE)
    if m:
        ok, obj = _try_parse(m.group(1).strip())
        if ok:
            return obj
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        ok, obj = _try_parse(stripped[start : end + 1])
        if ok:
            return obj
    return None


def parse_to_obj(value: Any) -> Any:
    if isinstance(value, (dict, list)) or value is None or not isinstance(value, str):
        return value
    obj = extract_json(value)
    if obj is not None:
        return obj
    ok, lit = _try_parse(value)
    return lit if ok else value


def diff_dicts(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
    prefix: list[str] | None = None,
) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    before = before or {}
    after = after or {}
    prefix = list(prefix or [])
    for key in sorted(set(before) | set(after)):
        parts = [*prefix, key]
        b = before.get(key)
        a = after.get(key)
        if key not in before:
            changes.append({"path": ".".join(parts), "type": "added", "after": a})
        elif key not in after:
            changes.append({"path": ".".join(parts), "type": "removed", "after": None})
        elif isinstance(b, dict) and isinstance(a, dict):
            changes.extend(diff_dicts(b, a, parts))
        elif b != a:
            changes.append({"path": ".".join(parts), "type": "modified", "after": a})
    return changes


def _split_path(cur: Any, path_str: str) -> list[str]:
    if not isinstance(cur, dict):
        return path_str.split(".")
    if path_str in cur:
        return [path_str]
    parts = path_str.split(".")
    resolved: list[str] = []
    node: Any = cur
    i = 0
    while i < len(parts):
        if isinstance(node, dict):
            matched = False
            for j in range(len(parts), i, -1):
                cand = ".".join(parts[i:j])
                if cand in node:
                    resolved.append(cand)
                    node = node[cand]
                    i = j
                    matched = True
                    break
            if matched:
                continue
        resolved.append(parts[i])
        node = None
        i += 1
    return resolved


def apply_change(obj: Any, path: Any, value: Any, change_type: Any) -> bool:
    if not isinstance(change_type, str):
        return False
    ctype = change_type.strip().lower()
    is_delete = ctype in VALID_DELETE_TYPES
    if not is_delete and ctype not in VALID_MUTATION_TYPES:
        return False
    if isinstance(path, list):
        if not path or not all(isinstance(p, (str, int)) for p in path):
            return False
        parts = [str(p) for p in path]
    elif isinstance(path, str) and path:
        parts = _split_path(obj, path)
    else:
        return False

    cur = obj
    for p in parts[:-1]:
        if isinstance(cur, dict):
            if p not in cur:
                if is_delete:
                    return False
                cur[p] = {}
            cur = cur[p]
        elif isinstance(cur, list):
            try:
                idx = int(p)
            except ValueError:
                return False
            if idx < 0 or (not is_delete and (idx > MAX_LIST_INDEX or idx - len(cur) >= MAX_LIST_GROWTH)):
                return False
            if is_delete and idx >= len(cur):
                return False
            while idx >= len(cur):
                cur.append({})
            cur = cur[idx]
        else:
            return False

    last = parts[-1]
    if is_delete:
        if isinstance(cur, dict) and last in cur:
            del cur[last]
            return True
        if isinstance(cur, list):
            try:
                idx = int(last)
            except ValueError:
                return False
            if 0 <= idx < len(cur):
                cur.pop(idx)
                return True
        return False
    if isinstance(cur, dict):
        cur[last] = value
        return True
    if isinstance(cur, list):
        try:
            idx = int(last)
        except ValueError:
            return False
        if idx < 0 or idx > MAX_LIST_INDEX or idx - len(cur) >= MAX_LIST_GROWTH:
            return False
        while idx >= len(cur):
            cur.append(None)
        cur[idx] = value
        return True
    return False


def grade_corrected(
    text: str, cfg_before: dict[str, Any], cfg_after: dict[str, Any], obs: Any
) -> dict[str, float]:
    parsed = extract_json(text)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("config_changes"), list):
        return {"config_match": 0.0, "feedback_match": 0.0, "joint_match": 0.0}
    pred_cfg = copy.deepcopy(cfg_before or {})
    ok = True
    for ch in parsed["config_changes"]:
        if not isinstance(ch, dict):
            ok = False
            break
        val = ch.get("value") if "value" in ch else ch.get("after")
        if not apply_change(pred_cfg, ch.get("path"), val, ch.get("type")):
            ok = False
            break
    cm = ok and (pred_cfg == (cfg_after or {}))
    fb_raw = parsed.get("feedback")
    fb_true = obs.get("content") if isinstance(obs, dict) else obs
    fm = isinstance(fb_raw, str) and (parse_to_obj(fb_raw) == parse_to_obj(fb_true))
    return {
        "config_match": 1.0 if cm else 0.0,
        "feedback_match": 1.0 if fm else 0.0,
        "joint_match": 1.0 if (cm and fm) else 0.0,
    }


def grade_upstream(
    text: str, cfg_before: dict[str, Any], cfg_after: dict[str, Any], obs: Any
) -> dict[str, float]:
    parsed = extract_json(text)
    if not isinstance(parsed, dict):
        return {"config_match": 0.0, "feedback_match": 0.0, "joint_match": 0.0}
    pred_cfg = copy.deepcopy(cfg_before or {})
    for ch in parsed.get("config_changes", []) if isinstance(parsed.get("config_changes"), list) else []:
        if isinstance(ch, dict):
            apply_change(
                pred_cfg,
                ch.get("path"),
                ch.get("value") if "value" in ch else ch.get("after"),
                ch.get("type"),
            )
    matched = True
    for a in diff_dicts(cfg_before, cfg_after):
        cur: Any = pred_cfg
        for k in a["path"].split("."):
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                matched = False
                break
        if not matched or cur != a["after"]:
            matched = False
            break
    fb_true = obs.get("content") if isinstance(obs, dict) else obs
    fm = parse_to_obj(parsed.get("feedback")) == parse_to_obj(fb_true)
    return {
        "config_match": 1.0 if matched else 0.0,
        "feedback_match": 1.0 if fm else 0.0,
        "joint_match": 1.0 if (matched and fm) else 0.0,
    }


def call_api(
    messages: list[dict[str, str]],
    *,
    model: str,
    reasoning_effort: str | None,
    temperature: float | None,
    max_completion_tokens: int,
    timeout_sec: float,
    base_url: str,
    api_key: str,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": max_completion_tokens,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if temperature is not None:
        payload["temperature"] = temperature

    body = json.dumps(payload).encode("utf-8")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    url = f"{base_url.rstrip('/')}/chat/completions"
    prompt_sha = hashlib.sha256(
        json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()

    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            t0 = time.monotonic()
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choice = data["choices"][0]
            usage = data.get("usage") or {}
            return {
                "requested_model": model,
                "returned_model": data.get("model") or "unknown",
                "finish_reason": choice.get("finish_reason"),
                "content": choice["message"].get("content") or "",
                "prompt_sha256": prompt_sha,
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "cached_tokens": int(
                    (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                ),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "elapsed_sec": round(time.monotonic() - t0, 3),
            }
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(2**attempt)
    raise RuntimeError(f"API call failed: {last_exc}") from last_exc


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--task-ids-file", type=Path, default=None)
    parser.add_argument("--model", default="gpt-5.4-mini-2026-03-17")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-completion-tokens", type=int, default=16384)
    parser.add_argument("--timeout-sec", type=float, default=90.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required")
    base_url = os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"

    samples = json.loads(args.data_file.read_text(encoding="utf-8"))
    allowed_ids: set[str] | None = None
    if args.task_ids_file:
        allowed_ids = {
            ln.strip()
            for ln in args.task_ids_file.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        }

    items = []
    for idx, sample in enumerate(samples):
        tid = f"envsimbench-{idx:03d}"
        if allowed_ids is None or tid in allowed_ids:
            items.append((tid, sample))

    def _run_one(pair: tuple[str, dict[str, Any]]) -> dict[str, Any]:
        tid, sample = pair
        sd = sample["step_detail"]
        cfg_before = sd.get("config_before") or {}
        cfg_after = sd.get("config_after") or {}
        obs = sd.get("observation")
        msgs = build_upstream_messages(
            sample.get("env_code") or "",
            json.dumps(cfg_before, ensure_ascii=False, indent=2),
            action_to_call(sd.get("action")),
        )
        comp = call_api(
            msgs,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            temperature=args.temperature,
            max_completion_tokens=args.max_completion_tokens,
            timeout_sec=args.timeout_sec,
            base_url=base_url,
            api_key=api_key,
        )
        corr = grade_corrected(comp["content"], cfg_before, cfg_after, obs)
        upst = grade_upstream(comp["content"], cfg_before, cfg_after, obs)
        return {"task_id": tid, **comp, **corr, "upstream_unmodified": upst}

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(_run_one, it) for it in items]):
            results.append(fut.result())
    results.sort(key=lambda x: x["task_id"])
    n = len(results)
    summary = {
        "arm": "original",
        "model": args.model,
        "n_tasks": n,
        "config_match_pct": round(100.0 * sum(r["config_match"] for r in results) / n, 4),
        "feedback_match_pct": round(100.0 * sum(r["feedback_match"] for r in results) / n, 4),
        "joint_match_pct": round(100.0 * sum(r["joint_match"] for r in results) / n, 4),
        "upstream_unmodified_config_match_pct": round(
            100.0 * sum(r["upstream_unmodified"]["config_match"] for r in results) / n, 4
        ),
        "upstream_unmodified_joint_match_pct": round(
            100.0 * sum(r["upstream_unmodified"]["joint_match"] for r in results) / n, 4
        ),
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[ORIGINAL] n={n} corrected=(CM={summary['config_match_pct']:.2f}%, "
        f"FM={summary['feedback_match_pct']:.2f}%, JM={summary['joint_match_pct']:.2f}%) "
        f"upstream=(CM={summary['upstream_unmodified_config_match_pct']:.2f}%, "
        f"JM={summary['upstream_unmodified_joint_match_pct']:.2f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
