"""
selective_coding.py — Selective coding agent for trajectory analysis.

Takes the final (stable) codebook and its update log, then produces:
  - a core category
  - category integration map
  - a theoretical narrative
  - unresolved tensions

Uses the selective_coding_system / selective_coding_user prompt pair.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI, AsyncOpenAI

from utils.utils import load_prompt, RESULTS_DIR, DEFAULT_MODEL, MAX_JSON_RETRIES, _PARSE_REPAIR_MSG

load_dotenv()


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SelectiveCoding:
    core_category: dict               # parsed from ===CORE_CATEGORY===
    category_integration: list[dict]  # parsed from ===CATEGORY_INTEGRATION===
    theoretical_narrative: str        # parsed from ===THEORETICAL_NARRATIVE===
    unresolved_tensions: list[str]    # parsed from ===UNRESOLVED_TENSIONS===
    raw: str                          # full LLM output
    artifact: str = ""                # OPTIONAL parsed from ===ARTIFACT===
                                       # (used by artifact-form variants to ship
                                       # a non-narrative artifact directly to
                                       # downstream — skill, questionnaire,
                                       # typology, exemplars). Empty for the
                                       # canonical narrative-style output.

    def to_dict(self) -> dict:
        return {
            "core_category": self.core_category,
            "category_integration": self.category_integration,
            "theoretical_narrative": self.theoretical_narrative,
            "unresolved_tensions": self.unresolved_tensions,
            "artifact": self.artifact,
            "raw": self.raw,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_best_codebook_path(
    subdir: str = "codebook",
    results_dir: Path | None = None,
) -> Path | None:
    """Return the path of the codebook file with the highest version number.

    If *results_dir* is None, searches across all run directories under
    RESULTS_DIR and returns the globally highest-versioned codebook.
    """
    if results_dir is not None:
        search_dirs = [results_dir]
    else:
        if not RESULTS_DIR.exists():
            return None
        search_dirs = sorted(
            [d for d in RESULTS_DIR.iterdir() if d.is_dir()],
            key=lambda d: d.name,
        )

    best_path: Path | None = None
    best_version = -1
    for base in search_dirs:
        codebook_dir = base / subdir
        if not codebook_dir.exists():
            continue
        for p in codebook_dir.glob("codebook_*.json"):
            with open(p, encoding="utf-8") as f:
                cb = json.load(f)
            try:
                v = int(cb.get("version", 0))
            except (TypeError, ValueError):
                v = 0
            if v > best_version:
                best_version = v
                best_path = p
    return best_path


def _sanitize_llm_json(raw: str) -> str:
    """Strip trailing commas and non-printable control characters from LLM JSON.

    LLMs occasionally emit raw control bytes inside quoted strings, which the
    strict json parser rejects. Drop trailing commas, then nuke any control
    char below 0x20 that is not a common whitespace.
    """
    raw = re.sub(r",\s*([}\]])", r"\1", raw)
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", raw)


def _loads_lenient(raw: str):
    """json.loads with sanitization + strict=False (tolerates raw \\n/\\t in strings)."""
    return json.loads(_sanitize_llm_json(raw), strict=False)


def load_all_update_logs(
    subdir: str = "codebook",
    results_dir: Path | None = None,
) -> list:
    """Load and concatenate all update_log_*.json files in the codebook directory.

    Entries are sorted by the version number embedded in the filename so the
    log reflects the chronological evolution of the codebook.

    If *results_dir* is None, uses the run directory of the latest codebook.
    """
    if results_dir is None:
        best = _find_best_codebook_path(subdir=subdir)
        if best is None:
            return []
        results_dir = best.parent.parent
    codebook_dir = results_dir / subdir
    if not codebook_dir.exists():
        return []
    log_files = sorted(
        codebook_dir.glob("update_log_*.json"),
        key=lambda p: int(re.search(r"_v(\d+)\.json$", p.name).group(1))
        if re.search(r"_v(\d+)\.json$", p.name) else 0,
    )
    combined: list = []
    for p in log_files:
        with open(p, encoding="utf-8") as f:
            raw = f.read()
        try:
            entries = _loads_lenient(raw)
        except json.JSONDecodeError as exc:
            print(f"  [load_all_update_logs] SKIPPING {p.name}: {exc}")
            continue
        if isinstance(entries, list):
            combined.extend(entries)
        else:
            combined.append(entries)
    return combined


def load_codebook_and_update_log(
    subdir: str = "codebook",
    results_dir: Path | None = None,
) -> tuple[dict, list | None]:
    """Return (codebook_dict, update_log) for the highest-version codebook.

    If *results_dir* is None, searches across all run directories under
    RESULTS_DIR and returns the globally latest codebook.

    The update log is loaded from the sibling update_log_* file that matches
    the same batch_id and version.  Returns None for the update log if the
    file does not exist.
    """
    path = _find_best_codebook_path(subdir=subdir, results_dir=results_dir)
    if path is None:
        search_loc = results_dir / subdir if results_dir else RESULTS_DIR
        raise FileNotFoundError(f"No codebook files found in {search_loc}")

    with open(path, encoding="utf-8") as f:
        raw_cb = f.read()
    codebook = _loads_lenient(raw_cb)

    # Derive update-log path: codebook_{batch_id}_v{n}.json → update_log_{batch_id}_v{n}.json
    log_name = path.name.replace("codebook_", "update_log_", 1)
    log_path = path.parent / log_name
    update_log: list | None = None
    if log_path.exists():
        with open(log_path, encoding="utf-8") as f:
            raw_log = f.read()
        update_log = _loads_lenient(raw_log)

    return codebook, update_log


def parse_selective_response(raw: str) -> tuple[dict, list[dict], str, list[str], str]:
    """Parse LLM output into (core_category, category_integration, narrative, tensions, artifact).

    The ``artifact`` field is OPTIONAL: it is the verbatim free-text body of an
    ``===ARTIFACT===`` section if present, otherwise an empty string. Variant
    selective_coding prompts use it to ship a non-narrative artifact (a skill,
    a questionnaire, a typology, exemplars) directly to downstream consumers
    that prefer artifact-form input over narrative theory.
    """
    def _section(tag: str) -> str:
        # Accept either: another ===SECTION_NAME=== marker (greedy match up to it),
        # ===END===, OR end of string (so a missing trailing ===END=== doesn't
        # silently drop the final section).
        m = re.search(rf"==={tag}===(.*?)(?:===[A-Z_]+=|===END===|\Z)", raw, re.DOTALL)
        return m.group(1).strip() if m else ""

    def _parse_json_obj(text: str) -> dict:
        try:
            result = json.loads(text)
            return result if isinstance(result, dict) else {}
        except (json.JSONDecodeError, ValueError):
            return {}

    def _parse_json_list(text: str) -> list:
        try:
            result = json.loads(text)
            return result if isinstance(result, list) else []
        except (json.JSONDecodeError, ValueError):
            return []

    return (
        _parse_json_obj(_section("CORE_CATEGORY")),
        _parse_json_list(_section("CATEGORY_INTEGRATION")),
        _section("THEORETICAL_NARRATIVE"),
        _parse_json_list(_section("UNRESOLVED_TENSIONS")),
        _section("ARTIFACT"),
    )


# ---------------------------------------------------------------------------
# Core agent
# ---------------------------------------------------------------------------

class SelectiveCodingAgent:
    def __init__(self, model: str = DEFAULT_MODEL, endpoint: str = "openai", max_tokens: int | None = None, temperature: float | None = None, extra_body: dict | None = None, stream: bool = False, system_prompt_name: str = "selective_coding_system", user_prompt_name: str = "selective_coding_user"):
        from llm.endpoints import build_async_client, build_sync_client
        self.model = model
        self.endpoint = endpoint
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.extra_body = extra_body
        self.stream = stream
        self._system_prompt_name = system_prompt_name
        self._user_prompt_name = user_prompt_name
        self.client = build_sync_client(endpoint, model=model, timeout=600.0)
        self.async_client = build_async_client(endpoint, model=model, timeout=600.0)
        self._system_prompt = load_prompt(system_prompt_name)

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

    def _build_user_prompt(self, codebook: dict, update_log: list | None) -> str:
        return load_prompt(
            self._user_prompt_name,
            codebook=json.dumps(codebook, indent=2, ensure_ascii=False),
            update_log=json.dumps(update_log or [], indent=2, ensure_ascii=False),
        )

    def code(self, codebook: dict, update_log: list | None = None) -> SelectiveCoding:
        """Run selective coding synchronously."""
        messages: list[dict] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user",   "content": self._build_user_prompt(codebook, update_log)},
        ]
        raw = ""
        core: dict = {}
        integration: list[dict] = []
        narrative = ""
        tensions: list[str] = []
        artifact = ""
        for attempt in range(MAX_JSON_RETRIES):
            raw = self._call_llm(messages)
            core, integration, narrative, tensions, artifact = parse_selective_response(raw)
            # Variant prompts may emit ARTIFACT in place of CORE_CATEGORY — accept
            # either as a valid result to break out of the retry loop.
            if core or artifact:
                break
            if attempt < MAX_JSON_RETRIES - 1:
                print(f"  [SelectiveCodingAgent] JSON parse failed (attempt {attempt + 1}/{MAX_JSON_RETRIES}), retrying...")
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user",      "content": _PARSE_REPAIR_MSG})
        return SelectiveCoding(
            core_category=core,
            category_integration=integration,
            theoretical_narrative=narrative,
            unresolved_tensions=tensions,
            raw=raw,
            artifact=artifact,
        )

    async def code_async(self, codebook: dict, update_log: list | None = None) -> SelectiveCoding:
        """Run selective coding asynchronously."""
        messages: list[dict] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user",   "content": self._build_user_prompt(codebook, update_log)},
        ]
        raw = ""
        core: dict = {}
        integration: list[dict] = []
        narrative = ""
        tensions: list[str] = []
        artifact = ""
        for attempt in range(MAX_JSON_RETRIES):
            raw = await self._call_llm_async(messages)
            core, integration, narrative, tensions, artifact = parse_selective_response(raw)
            if core or artifact:
                break
            if attempt < MAX_JSON_RETRIES - 1:
                print(f"  [SelectiveCodingAgent] JSON parse failed (attempt {attempt + 1}/{MAX_JSON_RETRIES}), retrying...")
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user",      "content": _PARSE_REPAIR_MSG})
        return SelectiveCoding(
            core_category=core,
            category_integration=integration,
            theoretical_narrative=narrative,
            unresolved_tensions=tensions,
            raw=raw,
            artifact=artifact,
        )


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_selective_coding(
    coding: SelectiveCoding,
    filename: str = "selective_coding.json",
    subdir: str = "selective_coding",
    results_dir: Path = RESULTS_DIR,
) -> Path:
    """Save a SelectiveCoding result to <results_dir>/<subdir>/<filename>."""
    out_dir = results_dir / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(coding.to_dict(), f, indent=2, ensure_ascii=False)
    return out_path


# ---------------------------------------------------------------------------
# example usage
# ---------------------------------------------------------------------------

# async def main() -> None:
#     codebook, update_log = load_codebook_and_update_log()
#     print(f"Loaded codebook v{codebook.get('version', '?')} "
#           f"({len(codebook.get('categories', []))} categories)")
#     print(f"Update log entries: {len(update_log) if update_log else 0}")

#     agent = SelectiveCodingAgent(model="gpt-4o-mini")
#     coding = await agent.code_async(codebook, update_log)

#     print(f"\nCore category: {coding.core_category.get('name', '?')}")
#     print(f"Category integration entries: {len(coding.category_integration)}")
#     print(f"Unresolved tensions: {len(coding.unresolved_tensions)}")
#     print(f"\nTheoretical narrative:\n{coding.theoretical_narrative}\n")
#     print("--- Full LLM output ---")
#     print(coding.raw)

#     path = save_selective_coding(coding)
#     print(f"\nSaved → {path}")


# if __name__ == "__main__":
#     asyncio.run(main())
