"""
post_axial_eval.py — Post-axial evaluation agent for codebook self-reflection.

After axial coding produces new categories and relationships, this agent
evaluates the existing codebook for structural problems that the new batch
has made visible — before the codebook is actually updated.

Flags three types of issues:
  - REDUNDANCY: categories that can't be reliably distinguished
  - BOUNDARY EROSION: definitions that no longer fit the new data
  - SUPPRESSED DIFFERENTIATION: status differences newly visible

Uses prompts: post_axial_eval_system.md, post_axial_eval_user.md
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

from utils.utils import load_prompt, RESULTS_DIR, DEFAULT_MODEL

load_dotenv()


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class PostAxialEval:
    """Result of evaluating the codebook against new axial coding results."""
    batch_id: str = ""
    redundancy_flags: list[dict] = field(default_factory=list)
    erosion_flags: list[dict] = field(default_factory=list)
    differentiation_flags: list[dict] = field(default_factory=list)
    eval_memo: str = ""
    raw: str = ""

    def to_dict(self) -> dict:
        return {
            "batch_id": self.batch_id,
            "redundancy_flags": self.redundancy_flags,
            "erosion_flags": self.erosion_flags,
            "differentiation_flags": self.differentiation_flags,
            "eval_memo": self.eval_memo,
        }

    @property
    def total_flags(self) -> int:
        return (len(self.redundancy_flags)
                + len(self.erosion_flags)
                + len(self.differentiation_flags))


# ---------------------------------------------------------------------------
# Response parser
# ---------------------------------------------------------------------------

def parse_eval_response(raw: str) -> PostAxialEval:
    """Parse the LLM's structured evaluation output."""

    def _section(tag: str) -> str:
        pattern = rf"==={tag}===(.*?)(?:===\w|$)"
        m = re.search(pattern, raw, re.DOTALL)
        return m.group(1).strip() if m else ""

    def _parse_json_list(text: str) -> list[dict]:
        if not text:
            return []
        # Fix trailing commas
        text = re.sub(r",\s*([}\]])", r"\1", text)
        try:
            result = json.loads(text)
            return result if isinstance(result, list) else []
        except (json.JSONDecodeError, ValueError):
            return []

    return PostAxialEval(
        redundancy_flags=_parse_json_list(_section("REDUNDANCY_FLAGS")),
        erosion_flags=_parse_json_list(_section("EROSION_FLAGS")),
        differentiation_flags=_parse_json_list(_section("DIFFERENTIATION_FLAGS")),
        eval_memo=_section("EVAL_MEMO"),
        raw=raw,
    )


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------

def save_post_axial_eval(
    evaluation: PostAxialEval,
    batch_id: str,
    subdir: str = "post_axial_eval",
    results_dir: Path = RESULTS_DIR,
) -> Path:
    """Save post-axial evaluation results to JSON."""
    out_dir = results_dir / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"post_axial_eval_{batch_id}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(evaluation.to_dict(), f, indent=2, ensure_ascii=False)
    return path


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class PostAxialEvalAgent:
    """Evaluates the existing codebook for structural issues revealed by new axial coding."""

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
        self._system_prompt = load_prompt("post_axial_eval_system")

    def _build_kwargs(self, messages: list[dict]) -> dict:
        kw: dict = {"model": self.model, "messages": messages}
        if self.temperature is not None: kw["temperature"] = self.temperature
        if self.max_tokens is not None: kw["max_tokens"] = self.max_tokens
        if self.extra_body is not None: kw["extra_body"] = self.extra_body
        return kw

    def evaluate(
        self,
        codebook: dict,
        axial_coding: dict,
        batch_id: str,
    ) -> PostAxialEval:
        """Run self-reflection on the codebook given new axial results (sync)."""
        user_prompt = self._build_user_prompt(codebook, axial_coding, batch_id)
        msgs = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        response = self.client.chat.completions.create(**self._build_kwargs(msgs))  # type: ignore[arg-type]
        raw = response.choices[0].message.content or ""
        result = parse_eval_response(raw)
        result.batch_id = batch_id
        return result

    async def evaluate_async(
        self,
        codebook: dict,
        axial_coding: dict,
        batch_id: str,
    ) -> PostAxialEval:
        """Run self-reflection on the codebook given new axial results (async)."""
        from llm.endpoints import chat_with_retry, chat_streaming_to_text_with_retry
        user_prompt = self._build_user_prompt(codebook, axial_coding, batch_id)
        msgs = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        kwargs = self._build_kwargs(msgs)
        if self.stream:
            raw = await chat_streaming_to_text_with_retry(self.async_client, **kwargs)  # type: ignore[arg-type]
        else:
            response = await chat_with_retry(self.async_client, **kwargs)  # type: ignore[arg-type]
            raw = response.choices[0].message.content or ""
        result = parse_eval_response(raw)
        result.batch_id = batch_id
        return result

    def _build_user_prompt(
        self,
        codebook: dict,
        axial_coding: dict,
        batch_id: str,
    ) -> str:
        # Extract batch number from batch_id (e.g. "swe_gym_b003" -> "4")
        m = re.search(r"b(\d+)", batch_id)
        batch_number = str(int(m.group(1)) + 1) if m else batch_id

        return load_prompt(
            "post_axial_eval_user",
            batch_number=batch_number,
            current_codebook=json.dumps(codebook, indent=2, ensure_ascii=False),
            new_axial_coding_output=json.dumps(axial_coding, indent=2, ensure_ascii=False),
        )
