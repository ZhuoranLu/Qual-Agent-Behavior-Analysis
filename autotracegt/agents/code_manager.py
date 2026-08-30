"""
code_manager.py — Codebook manager agent for grounded theory analysis.

Maintains a cumulative codebook across batches of axial coding:
  - If no codebook exists: initialises from the first axial coding batch.
  - If a codebook exists: updates it with new axial coding results.

Prompts: init_code_manager_system/user, code_manager_system/user
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

from utils.utils import (
    load_prompt,
    RESULTS_DIR,
    DEFAULT_MODEL,
    MAX_JSON_RETRIES,
    _PARSE_REPAIR_MSG,
)

load_dotenv()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_axial_coding(
    batch_id: str,
    subdir: str = "axial_coding",
    results_dir: Path = RESULTS_DIR,
) -> dict:
    """Load axial coding results for the given batch_id."""
    path = results_dir / subdir / f"axial_coding_{batch_id}.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_codebook(
    subdir: str = "codebook",
    results_dir: Path = RESULTS_DIR,
) -> dict | None:
    """Return the codebook with the highest version number, or None if none exist."""
    codebook_dir = results_dir / subdir
    if not codebook_dir.exists():
        return None
    candidates = list(codebook_dir.glob("codebook_*.json"))
    if not candidates:
        return None
    best: dict | None = None
    best_version = -1
    for p in candidates:
        with open(p, encoding="utf-8") as f:
            cb = json.load(f)
        try:
            v = int(cb.get("version", 0))
        except (TypeError, ValueError):
            v = 0
        if v > best_version:
            best_version = v
            best = cb
    return best


def save_codebook(
    codebook: dict,
    batch_id: str,
    subdir: str = "codebook",
    results_dir: Path = RESULTS_DIR,
) -> Path:
    """Write codebook to codebook_<batch_id>_v<version>.json and update log to a sibling file."""
    version = codebook.get("version", "0")
    out_dir = results_dir / subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Separate update log before writing the codebook
    update_log = codebook.pop("update_log", None)
    update_log_raw = codebook.pop("update_log_raw", None)

    codebook_path = out_dir / f"codebook_{batch_id}_v{version}.json"
    with open(codebook_path, "w", encoding="utf-8") as f:
        json.dump(codebook, f, indent=2, ensure_ascii=False)

    if update_log is not None:
        log_path = out_dir / f"update_log_{batch_id}_v{version}.json"
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(update_log, f, indent=2, ensure_ascii=False)
    elif update_log_raw is not None:
        log_path = out_dir / f"update_log_{batch_id}_v{version}.json"
        log_path.write_text(update_log_raw, encoding="utf-8")

    return codebook_path


def format_axial_coding(axial: dict) -> str:
    """Render an axial coding result dict as a readable text block."""
    parts = []

    categories = axial.get("categories") or []
    if categories:
        parts.append("## CATEGORIES")
        for cat in categories:
            members = ", ".join(
                f"{m.get('trajectory_id', '?')}: \"{m.get('code', '')}\""
                for m in (cat.get("member_codes") or [])
                if isinstance(m, dict)
            )
            parts.append(
                f"- {cat['category_name']}\n"
                f"  Definition: {cat.get('definition', '')}\n"
                f"  Status: {cat.get('status_distribution', '')}\n"
                f"  Thin: {cat.get('thin', False)}\n"
                f"  Members: {members}\n"
                f"  Memo: {cat.get('category_memo', '')}"
            )

    relationships = axial.get("relationships") or []
    if relationships:
        parts.append("## RELATIONSHIPS")
        for rel in relationships:
            parts.append(
                f"- {' <-> '.join(rel.get('categories', []))}\n"
                f"  {rel.get('relationship', '')}\n"
                f"  Evidence: {rel.get('evidence', '')}"
            )

    underdeveloped = axial.get("underdeveloped") or []
    if underdeveloped:
        parts.append("## UNDERDEVELOPED CODES")
        for u in underdeveloped:
            parts.append(f"- [{u.get('trajectory_id', '?')}] {u.get('code', '')}: {u.get('note', '')}")

    axial_memo = axial.get("axial_memo", "")
    if axial_memo:
        parts.append(f"## AXIAL MEMO\n{axial_memo}")

    return "\n\n".join(parts)


def parse_codebook_response(raw: str) -> dict | None:
    """Extract the JSON codebook from between ===CODEBOOK=== and the next === delimiter.

    The LLM may emit additional sections (e.g. ===UPDATE_LOG===) after the JSON block,
    so we stop at the first === boundary that follows ===CODEBOOK===.
    """
    m = re.search(r"===CODEBOOK===(.*?)(?:===[A-Z_]+=|===END===)", raw, re.DOTALL)
    if not m:
        return None
    try:
        codebook = json.loads(m.group(1).strip())
    except (json.JSONDecodeError, ValueError):
        return None

    # Optionally attach the update log if present
    log_m = re.search(r"===UPDATE_LOG===(.*?)===END===", raw, re.DOTALL)
    if log_m:
        try:
            codebook["update_log"] = json.loads(log_m.group(1).strip())
        except (json.JSONDecodeError, ValueError):
            codebook["update_log_raw"] = log_m.group(1).strip()

    return codebook


# ---------------------------------------------------------------------------
# Core agent
# ---------------------------------------------------------------------------

class CodeManagerAgent:
    def __init__(self, model: str = DEFAULT_MODEL, endpoint: str = "openai", max_tokens: int | None = None, temperature: float | None = None, extra_body: dict | None = None, stream: bool = False, system_prompt_name: str = "code_manager_system"):
        from llm.endpoints import build_sync_client
        self.model = model
        self.endpoint = endpoint
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.extra_body = extra_body
        self.stream = stream
        self.system_prompt_name = system_prompt_name
        self.client = build_sync_client(endpoint, model=model, timeout=600.0)

    def _build_kwargs(self, messages: list[dict]) -> dict:
        kw: dict = {"model": self.model, "messages": messages}
        if self.temperature is not None: kw["temperature"] = self.temperature
        if self.max_tokens is not None: kw["max_tokens"] = self.max_tokens
        if self.extra_body is not None: kw["extra_body"] = self.extra_body
        return kw

    def _call_llm(self, messages: list[dict]) -> str:
        kwargs = self._build_kwargs(messages)
        if self.stream:
            from llm.endpoints import chat_streaming_to_text_sync
            return chat_streaming_to_text_sync(self.client, **kwargs)  # type: ignore[arg-type]
        response = self.client.chat.completions.create(**kwargs)  # type: ignore[arg-type]
        return response.choices[0].message.content or ""

    def init_codebook(self, axial: dict) -> tuple[dict | None, str]:
        """Initialise a new codebook from first-batch axial coding results.

        Returns (codebook_dict, raw_llm_output).
        """
        trajectory_count = axial.get("batch_size", 0)
        messages: list[dict] = [
            {"role": "system", "content": load_prompt("init_code_manager_system",
                                                      trajectory_count=trajectory_count)},
            {"role": "user",   "content": load_prompt("init_code_manager_user",
                                                      axial_coding=format_axial_coding(axial))},
        ]
        raw = ""
        codebook: dict | None = None
        for attempt in range(MAX_JSON_RETRIES):
            raw = self._call_llm(messages)
            codebook = parse_codebook_response(raw)
            if codebook is not None:
                break
            if attempt < MAX_JSON_RETRIES - 1:
                print(f"  [CodeManagerAgent] JSON parse failed (attempt {attempt + 1}/{MAX_JSON_RETRIES}), retrying...")
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user",      "content": _PARSE_REPAIR_MSG})
        return codebook, raw

    def update_codebook(self, codebook: dict, axial: dict) -> tuple[dict | None, str]:
        """Update an existing codebook with new axial coding results.

        Returns (updated_codebook_dict, raw_llm_output).
        """
        messages: list[dict] = [
            {"role": "system", "content": load_prompt(self.system_prompt_name)},
            {"role": "user",   "content": load_prompt(
                "code_manager_user",
                codebook=json.dumps(codebook, indent=2, ensure_ascii=False),
                new_axial_coding=format_axial_coding(axial),
            )},
        ]
        raw = ""
        updated: dict | None = None
        for attempt in range(MAX_JSON_RETRIES):
            raw = self._call_llm(messages)
            updated = parse_codebook_response(raw)
            if updated is not None:
                break
            if attempt < MAX_JSON_RETRIES - 1:
                print(f"  [CodeManagerAgent] JSON parse failed (attempt {attempt + 1}/{MAX_JSON_RETRIES}), retrying...")
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user",      "content": _PARSE_REPAIR_MSG})
        return updated, raw

    def run(
        self,
        batch_id: str,
        subdir_axial: str = "axial_coding",
        subdir_codebook: str = "codebook",
        results_dir: Path = RESULTS_DIR,
    ) -> tuple[dict, list | None]:
        """Load axial coding for batch_id, init or update the codebook, save and return it.

        Returns (codebook_dict, update_log_list).  The update log is the parsed
        list of action entries produced by the LLM for this batch, or None if
        the response contained no update log (e.g. on first initialisation).
        """
        axial = load_axial_coding(batch_id, subdir=subdir_axial, results_dir=results_dir)
        codebook = load_codebook(subdir=subdir_codebook, results_dir=results_dir)

        if codebook is None:
            print("No codebook found — initialising from first batch.")
            new_codebook, raw = self.init_codebook(axial)
            action = "initialised"
        else:
            version = codebook.get("version", "?")
            print(f"Codebook v{version} found — updating with new axial coding.")
            new_codebook, raw = self.update_codebook(codebook, axial)
            action = "updated"

        if new_codebook is None:
            print("WARNING: could not parse codebook from LLM output. Raw output saved.")
            new_codebook = {"raw": raw}

        # Extract the update log before save_codebook pops it
        update_log = new_codebook.get("update_log") or None

        path = save_codebook(new_codebook, batch_id, subdir=subdir_codebook, results_dir=results_dir)
        print(f"Codebook {action} → {path}  "
              f"(v{new_codebook.get('version', '?')}, "
              f"{len(new_codebook.get('categories', []))} categories)")
        return new_codebook, update_log


# ---------------------------------------------------------------------------
# example usage
# ---------------------------------------------------------------------------

# if __name__ == "__main__":
#     batch_id = "swe_gym_s30"
#     agent = CodeManagerAgent(model="gpt-5.4-mini")
#     codebook, raw = agent.run(batch_id=batch_id)
#     print("\n--- Full LLM output ---")
#     print(raw)
