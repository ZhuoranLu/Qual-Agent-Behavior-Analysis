"""
open_coding.py — Coding agent for trajectory analysis.

Splits a cleaned trajectory into chunks and runs open coding on each chunk
using the open_coding_system / open_coding_user prompt pair.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI, AsyncOpenAI, BadRequestError

from utils.trajectory_processing import (
    load_all,
    annotate_status,
    clean_dataset,
    chunk_trajectory,
)
from utils.utils import load_prompt, RESULTS_DIR, DEFAULT_CONCURRENCY, DEFAULT_MODEL, OFFLINE_CODING_DIR, MAX_JSON_RETRIES, _PARSE_REPAIR_MSG

load_dotenv()


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ChunkCoding:
    chunk_index: int          # 0-based index of the chunk
    step_offset: int          # step number where this chunk starts (1-based)
    num_steps: int            # number of messages in this chunk
    codes: list[dict]         # list of {steps, quote, code, memo}
    skipped: str              # raw skipped-steps string
    segment_memo: str         # overall segment memo
    raw: str                  # raw LLM output (for debugging)

    @property
    def step_end(self) -> int:
        return self.step_offset + self.num_steps - 1


@dataclass
class TrajectoryCoding:
    instance_id: str
    run_id: str
    status: str
    batch_id: str = ""
    chunk_codings: list[ChunkCoding] = field(default_factory=list)

    @property
    def all_codes(self) -> list[dict]:
        return [code for cc in self.chunk_codings for code in cc.codes]

    def to_dict(self) -> dict:
        return {
            "instance_id": self.instance_id,
            "run_id": self.run_id,
            "status": self.status,
            "batch_id": self.batch_id,
            "chunk_codings": [
                {
                    "chunk_index": cc.chunk_index,
                    "step_offset": cc.step_offset,
                    "step_end": cc.step_end,
                    "num_steps": cc.num_steps,
                    "codes": cc.codes,
                    "skipped": cc.skipped,
                    "segment_memo": cc.segment_memo,
                    "raw": cc.raw,
                }
                for cc in self.chunk_codings
            ],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TrajectoryCoding":
        tc = cls(
            instance_id=d["instance_id"],
            run_id=d["run_id"],
            status=d["status"],
            batch_id=d.get("batch_id", ""),
        )
        for cc_d in d.get("chunk_codings", []):
            tc.chunk_codings.append(ChunkCoding(
                chunk_index=cc_d["chunk_index"],
                step_offset=cc_d["step_offset"],
                num_steps=cc_d["num_steps"],
                codes=cc_d.get("codes", []),
                skipped=cc_d.get("skipped", ""),
                segment_memo=cc_d.get("segment_memo", ""),
                raw=cc_d.get("raw", ""),
            ))
        return tc


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_all_codings(
    codings: list[TrajectoryCoding],
    batch_id: str,
    subdir: str = "open_coding",
    results_dir: Path = RESULTS_DIR,
) -> Path:
    """Save all TrajectoryCoding objects to a single JSON array file.

    File is written to <results_dir>/<subdir>/open_coding_<batch_id>_<uid>.json
    where <uid> is an 8-character UUID fragment for uniqueness.
    The directory is created if it does not exist.

    Returns the path of the written file.
    """
    uid = uuid.uuid4().hex[:8]
    out_dir = results_dir / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"open_coding_{batch_id}_{uid}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump([c.to_dict() for c in codings], f, indent=2, ensure_ascii=False)
    return out_path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def format_chunk(messages: list[dict], step_offset: int = 1) -> str:
    """Render a list of messages as a numbered step log."""
    lines = []
    for i, msg in enumerate(messages, start=step_offset):
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = " ".join(
                c.get("text", "") for c in content if isinstance(c, dict)
            )
        # Tool-calling assistant messages (e.g. tau_bench) carry the action in
        # `tool_calls`, not `content`. Render them so the agent action is visible.
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            parts = [str(content).strip()] if content else []
            for tc in tool_calls:
                fn = (tc.get("function") or {})
                name = fn.get("name", "")
                args = fn.get("arguments", "")
                parts.append(f"<tool_call name={name}>{args}</tool_call>")
            content = "\n".join(p for p in parts if p)
        # tau_bench-style tool responses include the function name on the message.
        tool_name = msg.get("name")
        if msg.get("role") == "tool" and tool_name:
            content = f"<tool_result name={tool_name}>\n{str(content).strip()}\n</tool_result>"
        # Strip control characters (except \n \r \t) that break JSON serialization
        content = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', str(content))
        lines.append(f"[Step {i}] ({msg.get('role', 'unknown')})\n{content.strip()}")
    return "\n\n".join(lines)


def _repair_json_overescape(s: str) -> str:
    r"""Fix two common LLM JSON-formatting mistakes seen in CODES blocks:

    1. Python triple-quote literals at value position:
         "quote": \"\"\"...\"\"\"   →   "quote": "..."
       (the body may contain literal newlines, which we re-encode as \n)
    2. Single backslash-escape-wrapping at value position:
         "quote": \"...\"           →   "quote": "..."
       (the body already uses \n / \" as JSON escapes; we re-decode then
       re-encode through json.dumps to normalize.)
    """
    def fix_triple(m):
        return json.dumps(m.group(1))
    # Match `\"\"\"...\"\"\"` and tolerate an optional extra `"` at the close
    # (the LLM sometimes writes `\"\"\""` — 3 escape-quotes plus a stray plain
    # quote when it forgets to close the outer JSON string).
    s = re.sub(r'\\"\\"\\"(.*?)\\"\\"\\""?', fix_triple, s, flags=re.DOTALL)

    def fix_single(m):
        body = m.group(1)
        try:
            decoded = json.loads('"' + body + '"')
        except (json.JSONDecodeError, ValueError):
            decoded = body
        return ': ' + json.dumps(decoded)
    s = re.sub(r':\s*\\"((?:[^\\]|\\.)*?)\\"(?=\s*[,\}\]])',
               fix_single, s, flags=re.DOTALL)
    return s


def parse_response(raw: str) -> tuple[list[dict], str, str]:
    """Parse LLM output into (codes, skipped, segment_memo).

    Expected delimiters: ===CODES=== ... ===SKIPPED=== ... ===SEGMENT_MEMO=== ... ===END===
    """
    def _section(tag: str) -> str:
        pattern = rf"==={tag}===(.*?)(?:===\w|$)"
        m = re.search(pattern, raw, re.DOTALL)
        return m.group(1).strip() if m else ""

    codes_raw = _section("CODES")
    skipped = _section("SKIPPED")
    segment_memo = _section("SEGMENT_MEMO")

    def _try_load(s: str) -> list:
        try:
            v = json.loads(s)
            return v if isinstance(v, list) else []
        except (json.JSONDecodeError, ValueError):
            return []

    codes = _try_load(codes_raw)
    if not codes and codes_raw:
        # Tier 1: fix over-escaped / triple-quote values
        codes = _try_load(_repair_json_overescape(codes_raw))
    if not codes and codes_raw:
        # Tier 2: strip literal control chars (tab/etc.) that the LLM sometimes
        # echoes back inside `quote` values from bash output.
        stripped = re.sub(r'[\t\x00-\x08\x0b\x0c\x0e-\x1f]', ' ', codes_raw)
        codes = _try_load(stripped)
        if not codes:
            codes = _try_load(_repair_json_overescape(stripped))

    return codes, skipped, segment_memo


# ---------------------------------------------------------------------------
# Offline cache helpers
# ---------------------------------------------------------------------------

def _normalized_model(model: str) -> str:
    """Match the filename convention used by preprocess.py when it saved caches."""
    return model.replace("/", "_").replace("-", "_").replace(".", "_")


def load_offline_index(
    offline_dir: Path,
    model_filter: str | None = None,
) -> dict[tuple[str, str], TrajectoryCoding]:
    """Scan offline_dir for open-coding JSON files and build a lookup dict.

    Each JSON file should contain a list of TrajectoryCoding dicts (the same
    format written by save_all_codings). Keys are (instance_id, run_id).
    Files that cannot be parsed are silently skipped.

    If *model_filter* is given, only files whose name contains the normalized
    model token (e.g. "gpt-4.1-mini" -> "gpt_4_1_mini") are loaded. This lets
    the pipeline use open codings produced by the same model it is running.
    """
    index: dict[tuple[str, str], TrajectoryCoding] = {}
    token = _normalized_model(model_filter) if model_filter else None
    # Filenames are written as: open_coding_all_{dataset_opt}_{model}_{YYYYMMDD}_{HHMMSS}.json
    # Match the model between a leading "_" and the trailing timestamp so that
    # e.g. "gpt_5" does not falsely hit "gpt_5_4_mini_...".
    name_rx = re.compile(rf"_{re.escape(token)}_\d{{8}}_\d{{6}}\.json$") if token else None
    for path in sorted(offline_dir.glob("*.json")):
        if name_rx is not None and not name_rx.search(path.name):
            continue
        try:
            records = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(records, list):
                records = [records]
            for d in records:
                tc = TrajectoryCoding.from_dict(d)
                index[(tc.instance_id, tc.run_id)] = tc
        except Exception:
            pass
    return index


# ---------------------------------------------------------------------------
# Core agent
# ---------------------------------------------------------------------------

class OpenCodingAgent:
    def __init__(self, model: str = DEFAULT_MODEL, chunk_size: int = 6, concurrency: int = DEFAULT_CONCURRENCY, offline_dir: Path | None = OFFLINE_CODING_DIR, endpoint: str = "openai", max_tokens: int | None = None, temperature: float | None = None, extra_body: dict | None = None, stream: bool = False):
        from llm.endpoints import build_async_client, build_sync_client
        self.model = model
        self.chunk_size = chunk_size
        self.concurrency = concurrency
        self.endpoint = endpoint
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.extra_body = extra_body
        self.stream = stream
        self.client = build_sync_client(endpoint, model=model, timeout=600.0)
        self.async_client = build_async_client(endpoint, model=model, timeout=600.0)
        self._system_prompt = load_prompt("open_coding_system")
        self._offline_index: dict[tuple[str, str], TrajectoryCoding] = {}
        if offline_dir is not None:
            self._offline_index = load_offline_index(offline_dir, model_filter=model)
            print(f"[OpenCodingAgent] Loaded {len(self._offline_index)} offline codings "
                  f"from {offline_dir} (filter: model={model!r})")

    def _build_kwargs(self, messages: list[dict]) -> dict:
        kw: dict = {"model": self.model, "messages": messages}
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        if self.max_tokens is not None:
            kw["max_tokens"] = self.max_tokens
        if self.extra_body is not None:
            kw["extra_body"] = self.extra_body
        return kw

    def _call_llm(self, messages: list[dict], *, _max_retries: int = 3) -> str:
        for attempt in range(_max_retries):
            try:
                response = self.client.chat.completions.create(**self._build_kwargs(messages))  # type: ignore[arg-type]
                return response.choices[0].message.content or ""
            except BadRequestError:
                if attempt < _max_retries - 1:
                    import time
                    time.sleep(2 ** attempt)
                    continue
                raise
        return ""

    async def _call_llm_async(self, messages: list[dict], *, _max_retries: int = 3) -> str:
        from llm.endpoints import chat_with_retry
        for attempt in range(_max_retries):
            try:
                response = await chat_with_retry(self.async_client, **self._build_kwargs(messages))  # type: ignore[arg-type]
                return response.choices[0].message.content or ""
            except BadRequestError:
                if attempt < _max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise
        return ""

    def code_chunk(
        self,
        chunk: list[dict],
        *,
        step_offset: int,
        task: str,
        tools: str,
        status: str,
        preceding_memo: str = "",
    ) -> ChunkCoding:
        chunk_index = (step_offset - 1) // self.chunk_size
        trajectory_text = format_chunk(chunk, step_offset=step_offset)
        user_prompt = load_prompt(
            "open_coding_user",
            task=task, tools=tools, status=status,
            preceding_memo=preceding_memo or "", trajectory=trajectory_text,
        )
        messages: list[dict] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user",   "content": user_prompt},
        ]
        raw = ""
        codes: list[dict] = []
        skipped = segment_memo = ""
        for attempt in range(MAX_JSON_RETRIES):
            raw = self._call_llm(messages)
            codes, skipped, segment_memo = parse_response(raw)
            if codes:
                break
            if attempt < MAX_JSON_RETRIES - 1:
                print(f"  [OpenCodingAgent] JSON parse failed (attempt {attempt + 1}/{MAX_JSON_RETRIES}), retrying...")
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user",      "content": _PARSE_REPAIR_MSG})
        return ChunkCoding(
            chunk_index=chunk_index,
            step_offset=step_offset,
            num_steps=len(chunk),
            codes=codes,
            skipped=skipped,
            segment_memo=segment_memo,
            raw=raw,
        )

    async def _code_chunk_async(
        self,
        chunk: list[dict],
        *,
        step_offset: int,
        task: str,
        tools: str,
        status: str,
        preceding_memo: str = "",
    ) -> ChunkCoding:
        chunk_index = (step_offset - 1) // self.chunk_size
        trajectory_text = format_chunk(chunk, step_offset=step_offset)
        user_prompt = load_prompt(
            "open_coding_user",
            task=task, tools=tools, status=status,
            preceding_memo=preceding_memo or "", trajectory=trajectory_text,
        )
        messages: list[dict] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user",   "content": user_prompt},
        ]
        raw = ""
        codes: list[dict] = []
        skipped = segment_memo = ""
        for attempt in range(MAX_JSON_RETRIES):
            raw = await self._call_llm_async(messages)
            codes, skipped, segment_memo = parse_response(raw)
            if codes:
                break
            if attempt < MAX_JSON_RETRIES - 1:
                print(f"  [OpenCodingAgent] JSON parse failed (attempt {attempt + 1}/{MAX_JSON_RETRIES}), retrying...")
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user",      "content": _PARSE_REPAIR_MSG})
        return ChunkCoding(
            chunk_index=chunk_index,
            step_offset=step_offset,
            num_steps=len(chunk),
            codes=codes,
            skipped=skipped,
            segment_memo=segment_memo,
            raw=raw,
        )

    def code_record(self, record: dict) -> TrajectoryCoding:
        """Run open coding over all chunks of a single cleaned record (sync)."""
        task = record["context"]["task_description"]
        tools = json.dumps(
            [t["function"]["name"] for t in record["context"]["tools"]], indent=2
        )
        status = record["status"]
        trajectory = record["trajectory"]
        chunks = chunk_trajectory(trajectory, self.chunk_size)

        result = TrajectoryCoding(
            instance_id=record["instance_id"],
            run_id=record["run_id"],
            status=status,
        )

        preceding_memo = ""
        step_offset = 1
        for chunk in chunks:
            cc = self.code_chunk(
                chunk,
                step_offset=step_offset,
                task=task,
                tools=tools,
                status=status,
                preceding_memo=preceding_memo,
            )
            result.chunk_codings.append(cc)
            preceding_memo = cc.segment_memo
            step_offset += len(chunk)

        return result

    async def code_record_async(self, record: dict) -> TrajectoryCoding:
        """Run open coding over all chunks of a single record (async).

        Chunks within a record are sequential (each needs the prior segment_memo).
        """
        task = record["context"]["task_description"]
        tools = json.dumps(
            [t["function"]["name"] for t in record["context"]["tools"]], indent=2
        )
        status = record["status"]
        chunks = chunk_trajectory(record["trajectory"], self.chunk_size)

        result = TrajectoryCoding(
            instance_id=record["instance_id"],
            run_id=record["run_id"],
            status=status,
        )

        preceding_memo = ""
        step_offset = 1
        for chunk in chunks:
            cc = await self._code_chunk_async(
                chunk,
                step_offset=step_offset,
                task=task,
                tools=tools,
                status=status,
                preceding_memo=preceding_memo,
            )
            result.chunk_codings.append(cc)
            preceding_memo = cc.segment_memo
            step_offset += len(chunk)

        return result

    async def code_all_async(
        self,
        records: list[dict],
    ) -> list[TrajectoryCoding]:
        """Code all records concurrently, bounded by self.concurrency.

        Records found in the offline index are returned directly; only the
        remaining records are sent to the LLM.
        """
        live_records = [
            r for r in records
            if (r["instance_id"], r["run_id"]) not in self._offline_index
        ]
        offline_hits = len(records) - len(live_records)
        if offline_hits:
            print(f"[OpenCodingAgent] {offline_hits}/{len(records)} records served from offline cache"
                  f" ({len(live_records)} will be coded live)")

        sem = asyncio.Semaphore(self.concurrency)

        async def _bounded(record: dict) -> TrajectoryCoding:
            async with sem:
                return await self.code_record_async(record)

        live_results = await asyncio.gather(*[_bounded(r) for r in live_records])
        live_iter = iter(live_results)

        return [
            self._offline_index[(r["instance_id"], r["run_id"])]
            if (r["instance_id"], r["run_id"]) in self._offline_index
            else next(live_iter)
            for r in records
        ]


# ---------------------------------------------------------------------------
# example usage
# ---------------------------------------------------------------------------

# async def main() -> None:
#     datasets = load_all(sample_size=30, seed=42)
#     for name, records in datasets.items():
#         annotate_status(records, dataset=name)

#     cleaned = clean_dataset(datasets["swe_gym"], dataset="swe_gym")

#     agent = OpenCodingAgent(model="gpt-5.4-mini", chunk_size=50, concurrency=8)
#     print(f"Coding {len(cleaned)} records with concurrency={agent.concurrency}...")

#     batch_id = "swe_gym_s30"
#     codings = await agent.code_all_async(cleaned)
#     for coding in codings:
#         coding.batch_id = batch_id

#     for coding in codings:
#         print(f"Instance : {coding.instance_id}  status={coding.status}  "
#               f"chunks={len(coding.chunk_codings)}  codes={len(coding.all_codes)}")
#         for cc in coding.chunk_codings:
#             print(f"  Chunk {cc.chunk_index} (steps {cc.step_offset}–{cc.step_end})")
#             print(cc.raw)

#     paths = save_all_codings(codings, batch_id=batch_id)
#     print(f"\nSaved {len(codings)} codings → {paths}")


# if __name__ == "__main__":
#     asyncio.run(main())
