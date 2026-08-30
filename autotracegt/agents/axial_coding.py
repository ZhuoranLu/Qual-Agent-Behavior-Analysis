"""
axial_coding.py — Axial coding agent for trajectory analysis.

Takes open coding results and produces categories, relationships, and an
axial memo across a batch of trajectories using the axial_coding_system /
axial_coding_user prompts.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI, AsyncOpenAI

from utils.utils import load_prompt, RESULTS_DIR, DEFAULT_MODEL, MAX_JSON_RETRIES, _PARSE_REPAIR_MSG

load_dotenv()


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class AxialCoding:
    batch_size: int
    categories: list[dict]        # parsed from ===CATEGORIES===
    relationships: list[dict]     # parsed from ===RELATIONSHIPS===
    underdeveloped: list[dict]    # parsed from ===UNDERDEVELOPED===
    axial_memo: str               # parsed from ===AXIAL_MEMO===
    raw: str                      # full LLM output
    batch_id: str = ""            # identifies the open-coding batch used as input

    def to_dict(self) -> dict:
        return {
            "batch_id": self.batch_id,
            "batch_size": self.batch_size,
            "categories": self.categories,
            "relationships": self.relationships,
            "underdeveloped": self.underdeveloped,
            "axial_memo": self.axial_memo,
            "raw": self.raw,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_open_coding_results(
    batch_id: str = "",
    subdir: str = "open_coding",
    results_dir: Path = RESULTS_DIR,
    path: Path | None = None,
) -> list[dict]:
    """Load open coding results.

    If *path* is supplied it is used directly.
    Otherwise the most recently modified file matching
    open_coding_{batch_id}_*.json in <results_dir>/<subdir> is loaded.
    """
    if path is None:
        candidates = list((results_dir / subdir).glob(f"open_coding_{batch_id}_*.json"))
        if not candidates:
            # fall back to legacy name (no uid)
            path = results_dir / subdir / f"open_coding_{batch_id}.json"
        else:
            path = max(candidates, key=lambda p: p.stat().st_mtime)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def format_open_codings(records: list[dict]) -> str:
    """Render open coding records into a readable text block for the prompt."""
    parts = []
    for rec in records:
        header = (
            f"=== Trajectory: {rec['instance_id']} | status: {rec['status']} ==="
        )
        codes_lines = []
        for cc in rec["chunk_codings"]:
            for c in cc["codes"]:
                codes_lines.append(
                    f"  [steps {c.get('steps', '?')}] CODE: {c.get('code', '')}\n"
                    f"    QUOTE: {c.get('quote', '')}\n"
                    f"    MEMO:  {c.get('memo', '')}"
                )
            if cc["segment_memo"]:
                codes_lines.append(f"  SEGMENT MEMO: {cc['segment_memo']}")
        parts.append(header + "\n" + "\n".join(codes_lines))
    return "\n\n".join(parts)


def parse_axial_response(raw: str) -> tuple[list[dict], list[dict], list[dict], str]:
    """Parse LLM output into (categories, relationships, underdeveloped, axial_memo)."""
    def _section(tag: str) -> str:
        pattern = rf"==={tag}===(.*?)(?:===\w|$)"
        m = re.search(pattern, raw, re.DOTALL)
        return m.group(1).strip() if m else ""

    def _parse_json(text: str) -> list:
        try:
            result = json.loads(text)
            return result if isinstance(result, list) else []
        except (json.JSONDecodeError, ValueError):
            return []

    return (
        _parse_json(_section("CATEGORIES")),
        _parse_json(_section("RELATIONSHIPS")),
        _parse_json(_section("UNDERDEVELOPED")),
        _section("AXIAL_MEMO"),
    )


# ---------------------------------------------------------------------------
# Core agent
# ---------------------------------------------------------------------------

class AxialCodingAgent:
    def __init__(self, model: str = DEFAULT_MODEL, endpoint: str = "openai", max_tokens: int | None = None, temperature: float | None = None, extra_body: dict | None = None, stream: bool = False):
        from llm.endpoints import build_async_client, build_sync_client
        self.model = model
        self.endpoint = endpoint
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.extra_body = extra_body
        self.stream = stream
        self.client = build_sync_client(endpoint, model=model, timeout=600.0)
        self.async_client = build_async_client(endpoint, model=model, timeout=600.0)
        self._system_prompt = load_prompt("axial_coding_system")

    def _build_kwargs(self, messages: list[dict]) -> dict:
        kw: dict = {"model": self.model, "messages": messages}
        if self.temperature is not None: kw["temperature"] = self.temperature
        if self.max_tokens is not None: kw["max_tokens"] = self.max_tokens
        if self.extra_body is not None: kw["extra_body"] = self.extra_body
        return kw

    def _call_llm(self, messages: list[dict]) -> str:
        response = self.client.chat.completions.create(**self._build_kwargs(messages))  # type: ignore[arg-type]
        return response.choices[0].message.content or ""

    async def _call_llm_async(self, messages: list[dict]) -> str:
        from llm.endpoints import chat_with_retry, chat_streaming_to_text_with_retry
        kwargs = self._build_kwargs(messages)
        if self.stream:
            return await chat_streaming_to_text_with_retry(self.async_client, **kwargs)  # type: ignore[arg-type]
        response = await chat_with_retry(self.async_client, **kwargs)  # type: ignore[arg-type]
        return response.choices[0].message.content or ""

    def _build_user_prompt(self, records: list[dict]) -> str:
        return load_prompt(
            "axial_coding_user",
            batch_size=len(records),
            all_chunk_codings=format_open_codings(records),
        )

    def code_batch(self, records: list[dict]) -> AxialCoding:
        """Run axial coding on a batch of open-coded trajectories (sync)."""
        messages: list[dict] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user",   "content": self._build_user_prompt(records)},
        ]
        raw = ""
        categories: list[dict] = []
        relationships: list[dict] = []
        underdeveloped: list[dict] = []
        axial_memo = ""
        for attempt in range(MAX_JSON_RETRIES):
            raw = self._call_llm(messages)
            categories, relationships, underdeveloped, axial_memo = parse_axial_response(raw)
            if categories:
                break
            if attempt < MAX_JSON_RETRIES - 1:
                print(f"  [AxialCodingAgent] JSON parse failed (attempt {attempt + 1}/{MAX_JSON_RETRIES}), retrying...")
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user",      "content": _PARSE_REPAIR_MSG})
        return AxialCoding(
            batch_size=len(records),
            categories=categories,
            relationships=relationships,
            underdeveloped=underdeveloped,
            axial_memo=axial_memo,
            raw=raw,
        )

    async def code_batch_async(self, records: list[dict]) -> AxialCoding:
        """Run axial coding on a batch of open-coded trajectories (async)."""
        messages: list[dict] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user",   "content": self._build_user_prompt(records)},
        ]
        raw = ""
        categories: list[dict] = []
        relationships: list[dict] = []
        underdeveloped: list[dict] = []
        axial_memo = ""
        for attempt in range(MAX_JSON_RETRIES):
            raw = await self._call_llm_async(messages)
            categories, relationships, underdeveloped, axial_memo = parse_axial_response(raw)
            if categories:
                break
            if attempt < MAX_JSON_RETRIES - 1:
                print(f"  [AxialCodingAgent] JSON parse failed (attempt {attempt + 1}/{MAX_JSON_RETRIES}), retrying...")
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user",      "content": _PARSE_REPAIR_MSG})
        return AxialCoding(
            batch_size=len(records),
            categories=categories,
            relationships=relationships,
            underdeveloped=underdeveloped,
            axial_memo=axial_memo,
            raw=raw,
        )


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_axial_coding(
    coding: AxialCoding,
    batch_id: str,
    subdir: str = "axial_coding",
    results_dir: Path = RESULTS_DIR,
) -> Path:
    """Save an AxialCoding result to axial_coding_<batch_id>.json."""
    out_dir = results_dir / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"axial_coding_{batch_id}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(coding.to_dict(), f, indent=2, ensure_ascii=False)
    return out_path


# ---------------------------------------------------------------------------
# example usage 
# ---------------------------------------------------------------------------

# async def main() -> None:
#     batch_id = "swe_gym_s30"
#     records = load_open_coding_results(batch_id)
#     print(f"Loaded {len(records)} open-coded trajectories.")

#     agent = AxialCodingAgent(model="gpt-5.4-mini")
#     coding = await agent.code_batch_async(records)
#     coding.batch_id = batch_id

#     print(f"Categories   : {len(coding.categories)}")
#     print(f"Relationships: {len(coding.relationships)}")
#     print(f"Underdeveloped: {len(coding.underdeveloped)}")
#     print(f"\nAxial memo:\n{coding.axial_memo}\n")
#     print("--- Full LLM output ---")
#     print(coding.raw)

#     path = save_axial_coding(coding, batch_id=batch_id)
#     print(f"\nSaved → {path}")


# if __name__ == "__main__":
#     asyncio.run(main())
