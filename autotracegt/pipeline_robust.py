"""
pipeline_robust.py — hang-resilient grounded-theory pipeline.

Wraps the same agent stack as pipeline.py but adds:
  · Hard per-LLM-call wall-time cap via asyncio.wait_for (kills hangs)
  · Per-substep skip on resume (reads progress.json, not all-or-nothing)
  · Progress-state JSON file as source of truth for resume
  · Auto-resume detection by config fingerprint
  · Per-batch error budget — failed batches are skipped after N retries

Design:
  · No edits to existing files. Imports agents and helpers from the
    existing modules.
  · For the sync CodeManager.run, we route through asyncio.to_thread
    AND swap the agent's sync client for a shorter-timeout one so the
    underlying HTTP socket also fires.

Usage:
  python pipeline_robust.py \\
      --dataset swe_gym --model gpt-5-mini --endpoint openai \\
      --max-tokens 16000 --max-call-seconds 1800 \\
      --max-batch-failures 3 --auto-resume \\
      --sample-sizes 90 180 270 360 450 --n-runs 1
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import sys
import tempfile
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable

from dotenv import load_dotenv

import openai

from agents.axial_coding import AxialCodingAgent, load_open_coding_results, save_axial_coding
from agents.code_manager import CodeManagerAgent, load_codebook
from agents.open_coding import OpenCodingAgent, TrajectoryCoding, save_all_codings
from agents.post_axial_eval import PostAxialEvalAgent, save_post_axial_eval
from agents.selective_coding import (
    SelectiveCodingAgent,
    load_codebook_and_update_log,
    load_all_update_logs,
    save_selective_coding,
)
from llm.endpoints import ENDPOINTS, build_async_client, build_sync_client
from pipeline import (
    DATASETS,
    _ADD_RATE_MAX,  # noqa: F401  (re-used implicitly via _batch_stable)
    _STABLE_STREAK,
    _batch_stable,
    _load_dataset,
)
from sampling_policy import POLICIES, SIDECAR_FREE_POLICIES, attach_clusters_from_sidecar, build_batches, extract_gap_signals, load_cluster_representatives_from_sidecar, sample_one_batch_codebook_directed, sample_one_batch_theoretical, update_cluster_attribution, is_gt_saturated
from utils.codebook_retrieval import (
    compute_or_load_fingerprint_embeddings,
    embed_queries,
    format_gap_queries_with_llm,
)
from utils.utils import (
    DEFAULT_CONCURRENCY,
    DEFAULT_MODEL,
    OFFLINE_CODING_DIR,
    RESULTS_DIR,
)

load_dotenv()


# ---------------------------------------------------------------------------
# Hard per-call wall-time cap
# ---------------------------------------------------------------------------

class CallTimeout(RuntimeError):
    """Raised when an LLM call exceeds the configured wall-time."""


async def call_with_walltime(
    coro_factory: Callable[[], Awaitable[Any]],
    *,
    seconds: float,
    label: str,
) -> Any:
    """Wrap an awaitable in asyncio.wait_for with a hard wall-clock timeout.

    `coro_factory` is a callable returning a fresh coroutine — needed because
    asyncio.wait_for cancels the inner task on timeout, so a retry must
    rebuild the coroutine.
    """
    try:
        return await asyncio.wait_for(coro_factory(), timeout=seconds)
    except asyncio.TimeoutError as exc:
        raise CallTimeout(f"{label} exceeded {seconds}s wall-time") from exc


# ---------------------------------------------------------------------------
# Progress state file
# ---------------------------------------------------------------------------

@dataclass
class BatchProgress:
    batch_id: str
    open_coded: bool = False
    axial_coded: bool = False
    post_axial_evaled: bool = False
    codebook_updated: bool = False
    failure_count: int = 0
    last_error: str | None = None
    last_attempt_at: str | None = None
    skipped: bool = False  # set True after exceeding max_batch_failures


@dataclass
class ProgressState:
    schema_version: int = 1
    run_id: str = ""
    config_fingerprint: str = ""
    started_at: str = ""
    updated_at: str = ""
    batches: list[BatchProgress] = field(default_factory=list)
    selective_done: bool = False

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "config_fingerprint": self.config_fingerprint,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "selective_done": self.selective_done,
            "batches": [asdict(b) for b in self.batches],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ProgressState":
        s = cls(
            schema_version=d.get("schema_version", 1),
            run_id=d.get("run_id", ""),
            config_fingerprint=d.get("config_fingerprint", ""),
            started_at=d.get("started_at", ""),
            updated_at=d.get("updated_at", ""),
            selective_done=d.get("selective_done", False),
        )
        for b in d.get("batches", []):
            s.batches.append(BatchProgress(**b))
        return s


class ProgressLog:
    """Atomic JSON-backed progress file for a run dir."""

    FILENAME = "_progress.json"

    def __init__(self, run_dir: Path, state: ProgressState):
        self.path = run_dir / self.FILENAME
        self.state = state

    @classmethod
    def load_or_create(
        cls, run_dir: Path, run_id: str, config_fingerprint: str, batch_ids: list[str]
    ) -> "ProgressLog":
        path = run_dir / cls.FILENAME
        if path.exists():
            try:
                state = ProgressState.from_dict(json.loads(path.read_text(encoding="utf-8")))
                # ensure all expected batches exist (extend if a previous run had fewer)
                existing_ids = {b.batch_id for b in state.batches}
                for bid in batch_ids:
                    if bid not in existing_ids:
                        state.batches.append(BatchProgress(batch_id=bid))
                return cls(run_dir, state)
            except (json.JSONDecodeError, TypeError, KeyError) as exc:
                print(f"[progress] WARNING: could not parse {path}: {exc!r}; starting fresh.")
        # fresh
        now = datetime.now().isoformat(timespec="seconds")
        state = ProgressState(
            run_id=run_id,
            config_fingerprint=config_fingerprint,
            started_at=now,
            updated_at=now,
            batches=[BatchProgress(batch_id=bid) for bid in batch_ids],
        )
        return cls(run_dir, state)

    def get(self, batch_id: str) -> BatchProgress:
        for b in self.state.batches:
            if b.batch_id == batch_id:
                return b
        # shouldn't happen — if it does, append
        bp = BatchProgress(batch_id=batch_id)
        self.state.batches.append(bp)
        return bp

    def mark(self, batch_id: str, **flags) -> None:
        bp = self.get(batch_id)
        for k, v in flags.items():
            setattr(bp, k, v)
        bp.last_attempt_at = datetime.now().isoformat(timespec="seconds")
        self._flush()

    def record_failure(self, batch_id: str, err: str) -> int:
        bp = self.get(batch_id)
        bp.failure_count += 1
        bp.last_error = err
        bp.last_attempt_at = datetime.now().isoformat(timespec="seconds")
        self._flush()
        return bp.failure_count

    def mark_selective_done(self) -> None:
        self.state.selective_done = True
        self._flush()

    def _flush(self) -> None:
        self.state.updated_at = datetime.now().isoformat(timespec="seconds")
        # Atomic write: temp file in same dir + os.replace
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", delete=False, dir=str(self.path.parent),
            prefix="_progress.", suffix=".tmp",
        ) as tmp:
            json.dump(self.state.to_dict(), tmp, indent=2, ensure_ascii=False)
            tmp_path = Path(tmp.name)
        os.replace(tmp_path, self.path)


# ---------------------------------------------------------------------------
# Auto-resume
# ---------------------------------------------------------------------------

def _compute_fingerprint(
    *,
    dataset: str,
    model: str,
    sample_size: int,
    seed: int | None,
    batch_size: int,
    chunk_size: int,
    endpoint: str,
    max_tokens: int | None,
    temperature: float | None,
    extra_body: dict | None,
    sampling_policy: str = "random",
    code_manager_prompt: str = "code_manager_system",
    saturation_criterion: str = "add_rate_streak",
) -> str:
    payload = json.dumps(
        {
            "dataset": dataset,
            "model": model,
            "sample_size": sample_size,
            "seed": seed,
            "batch_size": batch_size,
            "chunk_size": chunk_size,
            "endpoint": endpoint,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "extra_body": extra_body,
            "sampling_policy": sampling_policy,
            "code_manager_prompt": code_manager_prompt,
            "saturation_criterion": saturation_criterion,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def find_resumable_run(
    dataset: str,
    fingerprint: str,
    results_dir: Path = RESULTS_DIR,
) -> Path | None:
    """Return the newest run dir whose progress file matches fingerprint
    and whose batches/selective are not all complete. None if no match.
    """
    if not results_dir.exists():
        return None
    candidates = sorted(
        (d for d in results_dir.glob(f"{dataset}_*") if d.is_dir()),
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    for d in candidates:
        prog_path = d / ProgressLog.FILENAME
        if not prog_path.exists():
            continue
        try:
            state = ProgressState.from_dict(json.loads(prog_path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, TypeError, KeyError):
            continue
        if state.config_fingerprint != fingerprint:
            continue
        unfinished_batches = any(
            (not b.skipped) and (not b.codebook_updated) for b in state.batches
        )
        if unfinished_batches or not state.selective_done:
            return d
    return None


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

async def run_pipeline_robust(
    *,
    data: list | None = None,
    dataset: str = "swe_gym",
    batch_size: int = 30,
    model: str = DEFAULT_MODEL,
    concurrency: int = DEFAULT_CONCURRENCY,
    chunk_size: int = 50,
    seed: int | None = None,
    resume_run_id: str | None = None,
    auto_resume: bool = True,
    offline_coding_dir: Path | None = OFFLINE_CODING_DIR,
    endpoint: str = "openai",
    max_tokens: int | None = None,
    temperature: float | None = None,
    extra_body: dict | None = None,
    max_call_seconds: float = 1800.0,
    max_batch_failures: int = 3,
    stream: bool = False,
    prebuilt_batches: list[list] | None = None,
    results_root: Path = RESULTS_DIR,
    sampling_policy: str = "random",
    code_manager_prompt: str = "code_manager_system",
    adaptive_sampler=None,
    n_batches_planned_for_adaptive: int | None = None,
    saturation_criterion: str = "add_rate_streak",
) -> None:
    """Robust grounded-theory pipeline. See module docstring for behaviour."""

    if prebuilt_batches is not None and data is not None:
        raise ValueError("prebuilt_batches cannot be combined with data.")
    if adaptive_sampler is not None and (data is not None or prebuilt_batches is not None):
        raise ValueError("adaptive_sampler cannot be combined with data or prebuilt_batches.")
    if saturation_criterion not in {"add_rate_streak", "gt_theoretical"}:
        raise ValueError(f"Unknown saturation_criterion: {saturation_criterion!r}")

    # ---- 1. Batch the dataset (raw records or pre-computed codings) -----
    offline_only = not data and prebuilt_batches is None and adaptive_sampler is None and offline_coding_dir is not None

    if adaptive_sampler is not None:
        n_planned = n_batches_planned_for_adaptive or 1
        batches: list = [None] * n_planned
        sample_size = n_planned * batch_size
        print(f"Adaptive sampling enabled (n_batches_planned={n_planned}, batch_size={batch_size})")
    elif prebuilt_batches is not None:
        batches = list(prebuilt_batches)
        sample_size = sum(len(b) for b in batches)
    elif offline_only:
        from agents.open_coding import load_offline_index
        assert offline_coding_dir is not None
        print(f"[run_pipeline_robust] Pure offline mode — loading codings from {offline_coding_dir}")
        all_offline: list[TrajectoryCoding] = list(
            load_offline_index(offline_coding_dir, model_filter=model).values()
        )
        if not all_offline:
            raise ValueError(f"No valid open-coding files found in {offline_coding_dir}")
        n_batches = max(1, len(all_offline) // batch_size)
        batches = [all_offline[i * batch_size:(i + 1) * batch_size] for i in range(n_batches)]
        remainder_c = all_offline[n_batches * batch_size:]
        if remainder_c:
            batches[-1].extend(remainder_c)
        sample_size = len(all_offline)
    else:
        assert data is not None
        cleaned = data
        n_batches = max(1, len(cleaned) // batch_size)
        batches = [cleaned[i * batch_size:(i + 1) * batch_size] for i in range(n_batches)]
        remainder_r = cleaned[n_batches * batch_size:]
        if remainder_r:
            batches[-1].extend(remainder_r)
        sample_size = len(cleaned)

    print(f"Sample size: {sample_size}  |  Batch size: {batch_size}  |  Batches: {len(batches)}")

    # ---- 1b. Resolve run dir (auto-resume / explicit / fresh) ----------
    fingerprint = _compute_fingerprint(
        dataset=dataset, model=model, sample_size=sample_size, seed=seed,
        batch_size=batch_size, chunk_size=chunk_size, endpoint=endpoint,
        max_tokens=max_tokens, temperature=temperature, extra_body=extra_body,
        sampling_policy=sampling_policy,
        code_manager_prompt=code_manager_prompt,
        saturation_criterion=saturation_criterion,
    )

    if resume_run_id:
        folder_name = (resume_run_id if resume_run_id.startswith(dataset)
                       else f"{dataset}_{resume_run_id}")
        run_dir = results_root / folder_name
        if not run_dir.exists():
            raise FileNotFoundError(f"Resume run directory not found: {run_dir}")
        run_id = resume_run_id
        print(f"[resume] explicit resume → {run_dir}")
    elif auto_resume:
        existing = find_resumable_run(dataset, fingerprint, results_dir=results_root)
        if existing is not None:
            run_dir = existing
            run_id = run_dir.name.removeprefix(f"{dataset}_")
            print(f"[resume] auto-resuming → {run_dir}")
        else:
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_{os.getpid()}"
            run_dir = results_root / f"{dataset}_{run_id}"
            run_dir.mkdir(parents=True, exist_ok=False)
            print(f"[run] no resumable run found → fresh dir {run_dir}")
    else:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_{os.getpid()}"
        run_dir = results_root / f"{dataset}_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=False)
        print(f"[run] fresh dir {run_dir}")

    # ---- 1c. run_meta.json + progress log ------------------------------
    meta = {
        "run_id": run_id, "dataset": dataset, "sample_size": sample_size,
        "batch_size": batch_size, "n_batches": len(batches), "seed": seed,
        "model": model, "concurrency": concurrency, "chunk_size": chunk_size,
        "endpoint": endpoint, "max_tokens": max_tokens, "temperature": temperature,
        "extra_body": extra_body, "max_call_seconds": max_call_seconds,
        "offline_coding_dir": str(offline_coding_dir) if offline_coding_dir else None,
        "sampling_policy": sampling_policy,
        "code_manager_prompt": code_manager_prompt,
        "saturation_criterion": saturation_criterion,
    }
    with open(run_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    batch_ids = [f"{dataset}_b{i:03d}" for i in range(len(batches))]
    progress = ProgressLog.load_or_create(run_dir, run_id, fingerprint, batch_ids)

    # ---- 2. Initialise agents ------------------------------------------
    _llm_kw: dict = dict(endpoint=endpoint, max_tokens=max_tokens,
                          temperature=temperature, extra_body=extra_body,
                          stream=stream)
    open_agent = (
        None if offline_only
        else OpenCodingAgent(model=model, chunk_size=chunk_size, concurrency=concurrency,
                             offline_dir=offline_coding_dir, **_llm_kw)
    )
    axial_agent = AxialCodingAgent(model=model, **_llm_kw)
    eval_agent = PostAxialEvalAgent(model=model, **_llm_kw)
    code_manager = CodeManagerAgent(model=model, **_llm_kw,
                                     system_prompt_name=code_manager_prompt)

    # Replace each agent's clients with shorter-timeout ones so socket-level
    # timeouts kick in even if asyncio.wait_for can't cancel sync HTTP calls.
    short_timeout = float(max_call_seconds)
    if open_agent is not None:
        open_agent.client = build_sync_client(endpoint, model=model, timeout=short_timeout)
        open_agent.async_client = build_async_client(endpoint, model=model, timeout=short_timeout)
    axial_agent.client = build_sync_client(endpoint, model=model, timeout=short_timeout)
    axial_agent.async_client = build_async_client(endpoint, model=model, timeout=short_timeout)
    eval_agent.client = build_sync_client(endpoint, model=model, timeout=short_timeout)
    eval_agent.async_client = build_async_client(endpoint, model=model, timeout=short_timeout)
    code_manager.client = build_sync_client(endpoint, model=model, timeout=short_timeout)

    stable_streak: int = 0
    adaptive_codebook: dict | None = None
    adaptive_attribution: dict = {}

    # ---- 3. Batch loop with per-batch error budget ---------------------
    idx = 0
    while idx < len(batches):
        # Adaptive: produce next batch from sampler before processing it.
        if adaptive_sampler is not None and batches[idx] is None:
            next_batch = adaptive_sampler(adaptive_codebook, adaptive_attribution)
            if not next_batch:
                print(f"\nAdaptive sampler exhausted at batch {idx + 1}.")
                break
            batches[idx] = next_batch

        batch = batches[idx]
        batch_id = batch_ids[idx]
        bp = progress.get(batch_id)

        print(f"\n{'='*60}")
        print(f"Batch {idx + 1}/{len(batches)}  id={batch_id}  size={len(batch)}  "
              f"failures={bp.failure_count}  skipped={bp.skipped}")

        if bp.skipped:
            print(f"  [skip] previously exceeded {max_batch_failures} failures — skipping.")
            stable_streak = 0
            idx += 1
            continue

        try:
            # ---- 3a. Open coding ----------------------------------------
            existing_open = list((run_dir / "open_coding").glob(f"open_coding_{batch_id}_*.json"))
            if bp.open_coded and existing_open:
                open_path = max(existing_open, key=lambda p: p.stat().st_mtime)
                print(f"  [1/4] Open coding (cached) → {open_path.name}")
            else:
                print("  [1/4] Open coding...")
                if offline_only:
                    codings: list[TrajectoryCoding] = batch
                    for c in codings:
                        c.batch_id = batch_id
                    open_path = save_all_codings(codings, batch_id=batch_id, results_dir=run_dir)
                    print(f"        → {open_path.name} (offline)")
                else:
                    assert open_agent is not None
                    # scale walltime by batch size for the only "many calls" step
                    seconds = max_call_seconds * max(1, len(batch))
                    codings = await call_with_walltime(
                        lambda: open_agent.code_all_async(batch),
                        seconds=seconds, label=f"open_coding/{batch_id}",
                    )
                    for c in codings:
                        c.batch_id = batch_id
                    open_path = save_all_codings(codings, batch_id=batch_id, results_dir=run_dir)
                    print(f"        → {open_path.name}")
                progress.mark(batch_id, open_coded=True)

            # ---- 3b. Axial coding ---------------------------------------
            axial_path = run_dir / "axial_coding" / f"axial_coding_{batch_id}.json"
            if bp.axial_coded and axial_path.exists():
                print(f"  [2/4] Axial coding (cached) → {axial_path.name}")
            else:
                print("  [2/4] Axial coding...")
                open_records = load_open_coding_results(batch_id, results_dir=run_dir, path=open_path)
                axial_coding = await call_with_walltime(
                    lambda: axial_agent.code_batch_async(open_records),
                    seconds=max_call_seconds, label=f"axial_coding/{batch_id}",
                )
                axial_coding.batch_id = batch_id
                axial_path = save_axial_coding(axial_coding, batch_id=batch_id, results_dir=run_dir)
                print(f"        → {axial_path.name}")
                progress.mark(batch_id, axial_coded=True)

            # ---- 3c. Post-axial eval (conditional) ----------------------
            existing_codebook = load_codebook(results_dir=run_dir)
            if existing_codebook is not None:
                eval_path_expected = run_dir / "post_axial_eval" / f"post_axial_eval_{batch_id}.json"
                if bp.post_axial_evaled and eval_path_expected.exists():
                    print(f"  [3/4] Post-axial eval (cached) → {eval_path_expected.name}")
                else:
                    print("  [3/4] Post-axial codebook evaluation...")
                    axial_dict = json.loads(axial_path.read_text())
                    evaluation = await call_with_walltime(
                        lambda: eval_agent.evaluate_async(existing_codebook, axial_dict, batch_id),
                        seconds=max_call_seconds, label=f"post_axial_eval/{batch_id}",
                    )
                    eval_path = save_post_axial_eval(evaluation, batch_id=batch_id, results_dir=run_dir)
                    print(f"        → {eval_path.name}  ({evaluation.total_flags} flags)")
                    progress.mark(batch_id, post_axial_evaled=True)
            else:
                print("  [3/4] Post-axial eval skipped (no existing codebook)")

            # ---- 3d. Codebook update (sync, in thread) -------------------
            existing_cb_files = list((run_dir / "codebook").glob(f"codebook_{batch_id}_v*.json"))
            new_log: list | None = None
            if bp.codebook_updated and existing_cb_files:
                # load update log for stability check
                log_files = list((run_dir / "codebook").glob(f"update_log_{batch_id}_v*.json"))
                if log_files:
                    best = max(log_files,
                               key=lambda p: int(re.search(r"_v(\d+)\.json$", p.name).group(1)))
                    raw = re.sub(r",\s*([}\]])", r"\1", best.read_text(encoding="utf-8"))
                    parsed = json.loads(raw)
                    new_log = parsed if isinstance(parsed, list) else [parsed]
                print(f"  [4/4] Codebook update (cached)")
            else:
                print("  [4/4] Updating codebook...")
                _new_codebook, new_log = await call_with_walltime(
                    lambda: asyncio.to_thread(code_manager.run, batch_id=batch_id, results_dir=run_dir),
                    seconds=max_call_seconds, label=f"codebook_update/{batch_id}",
                )
                progress.mark(batch_id, codebook_updated=True)

            # ---- 3d-bis. Feed back state to adaptive sampler ----------
            if adaptive_sampler is not None:
                _cb = load_codebook(results_dir=run_dir)
                if _cb is not None:
                    adaptive_codebook = _cb
                    # First-batch init step produces no update_log;
                    # synthesize ADD entries so attribution gets seeded.
                    log_for_attr = new_log
                    if (not log_for_attr):
                        log_for_attr = [
                            {"action": "ADD", "target": c.get("category_name")}
                            for c in (_cb.get("categories") or [])
                            if isinstance(c, dict) and c.get("category_name")
                        ]
                    adaptive_attribution = update_cluster_attribution(
                        adaptive_attribution, batch, log_for_attr,
                        cluster_key="cluster_id",
                    )

            # ---- 3e. Stability check -----------------------------------
            batch_ok, rate_summary = _batch_stable(new_log or [])
            if batch_ok:
                stable_streak += 1
                print(f"  Stability ✓  {rate_summary}  (streak={stable_streak}/{_STABLE_STREAK})")
            else:
                stable_streak = 0
                print(f"  Stability ✗  {rate_summary}")

            if saturation_criterion == "add_rate_streak":
                if stable_streak >= _STABLE_STREAK:
                    print(f"\nPipeline converged after batch {idx + 1} "
                          f"({_STABLE_STREAK} consecutive stable batches). Stopping.")
                    break
            elif saturation_criterion == "gt_theoretical":
                _cb_for_check = adaptive_codebook if adaptive_sampler is not None \
                    else load_codebook(results_dir=run_dir)
                if is_gt_saturated(_cb_for_check):
                    n_cats = len(_cb_for_check.get("categories", [])) if _cb_for_check else 0
                    print(f"\nPipeline GT-theoretical saturated after batch {idx + 1} "
                          f"(no thin, no flagged, {n_cats} categories). Stopping.")
                    break

            idx += 1  # advance only on success

        except (CallTimeout, openai.OpenAIError, json.JSONDecodeError) as exc:
            err = f"{type(exc).__name__}: {str(exc)[:300]}"
            n = progress.record_failure(batch_id, err)
            stable_streak = 0
            print(f"  [error] batch {batch_id}: {err}")
            if n >= max_batch_failures:
                progress.mark(batch_id, skipped=True)
                print(f"  [skip] batch {batch_id} exceeded {max_batch_failures} failures — skipping.")
                idx += 1
            else:
                print(f"  [retry] batch {batch_id} attempt {n}/{max_batch_failures}; "
                      f"will re-enter on next iteration.")
            # do NOT advance idx unless we marked skipped above

    else:
        print(f"\nAll {len(batches)} batches processed.")

    # ---- 4. Selective coding (post-loop) -------------------------------
    if not progress.state.selective_done:
        print(f"\n{'='*60}")
        print("[Selective coding] Loading final codebook and all update logs...")
        try:
            final_codebook, _ = load_codebook_and_update_log(results_dir=run_dir)
            all_update_logs = load_all_update_logs(results_dir=run_dir)
            print(f"  Codebook v{final_codebook.get('version', '?')}  "
                  f"({len(final_codebook.get('categories', []))} categories)")
            print(f"  Update log entries across all batches: {len(all_update_logs)}")

            selective_agent = SelectiveCodingAgent(model=model, **_llm_kw)
            selective_agent.client = build_sync_client(endpoint, model=model, timeout=short_timeout)
            selective_agent.async_client = build_async_client(endpoint, model=model, timeout=short_timeout)

            selective_result = await call_with_walltime(
                lambda: selective_agent.code_async(final_codebook, all_update_logs),
                seconds=max_call_seconds, label="selective_coding",
            )
            selective_path = save_selective_coding(selective_result, results_dir=run_dir)
            print(f"  Core category: {selective_result.core_category.get('name', '?')}")
            print(f"  Saved → {selective_path}")
            progress.mark_selective_done()
        except (FileNotFoundError, CallTimeout, openai.OpenAIError, json.JSONDecodeError) as exc:
            print(f"  WARNING: selective coding skipped — {type(exc).__name__}: {exc}")
    else:
        print("[Selective coding] already done (from progress log) — skipping.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="swe_gym", choices=sorted(DATASETS))
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-runs", type=int, default=1)
    p.add_argument("--sample-sizes", type=int, nargs="+",
                   default=[90, 180, 270, 360, 450])
    p.add_argument("--batch-size", type=int, default=30)
    p.add_argument("--chunk-size", type=int, default=50)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--endpoint", default="openai", choices=sorted(ENDPOINTS))
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--extra-body-json", default=None,
                   help="JSON dict merged into every chat completion as extra_body")
    p.add_argument("--max-call-seconds", type=float, default=1800.0,
                   help="Hard wall-time per LLM step (per-trajectory scaling for open coding).")
    p.add_argument("--max-batch-failures", type=int, default=3,
                   help="Skip a batch after N consecutive failures.")
    p.add_argument("--stream", action="store_true",
                   help="Use streaming chat completions for axial/eval/codebook/selective. "
                        "Bypasses Azure-style gateway timeouts on long inferences.")
    p.add_argument("--auto-resume", dest="auto_resume", action="store_true", default=True)
    p.add_argument("--no-auto-resume", dest="auto_resume", action="store_false")
    p.add_argument("--resume-run-id", default=None,
                   help="Force resume of a specific run dir (overrides auto-resume).")
    p.add_argument("--sampling-policy", default="random", choices=list(POLICIES),
                   help="How to draw items into batches. Non-random policies "
                        "require --cluster-sidecar.")
    p.add_argument("--cluster-sidecar", default=None,
                   help="Path to *_annotated.json from utils/cluster_embeddings.py "
                        "(required for non-random sampling policies).")
    p.add_argument("--cluster-key", default="cluster_id",
                   help="Field name carrying the cluster label on each item.")
    p.add_argument("--cap-alpha", type=float, default=1.5,
                   help="Per-cluster cap multiplier for representative_seeded_balanced "
                        "(cap = ceil(cap_alpha * batch_size / n_active_clusters)).")
    p.add_argument("--results-root", default=None,
                   help="Root directory for run outputs. Relative paths resolve "
                        f"under the project root. Default: {RESULTS_DIR}")
    p.add_argument("--code-manager-prompt", default="code_manager_system",
                   help="System-prompt filename (under prompts/) for the code-manager "
                        "update step. Point it at your own variant to change how the "
                        "codebook is updated without touching the code.")
    p.add_argument("--saturation-criterion", default="add_rate_streak",
                   choices=["add_rate_streak", "gt_theoretical"],
                   help="Pipeline early-stop rule. 'add_rate_streak': ADD-rate < threshold "
                        "for 2 consecutive batches (default). 'gt_theoretical': stop when "
                        "the codebook has no thin AND no flagged categories (Glaser-Strauss).")
    p.add_argument("--add-rate-threshold", type=float, default=_ADD_RATE_MAX,
                   help=f"ADD-rate threshold for the 'add_rate_streak' saturation criterion. "
                        f"Lower values make the rule stricter (longer runs). Default: {_ADD_RATE_MAX}.")
    p.add_argument("--explore-ratio", type=float, default=0.0,
                   help="codebook_directed only: fraction of each batch reserved for "
                        "uniform random exploration (rest goes to query-directed retrieval). "
                        "0.0 = pure directed (default), 0.3-0.5 = Glaser/Charmaz hybrid "
                        "(preserves open-coding discovery alongside focused gap-filling).")
    args = p.parse_args()

    # Rebind the threshold in the pipeline module so the shared _batch_stable()
    # function picks up the override at call time.
    import pipeline as _qa
    _qa._ADD_RATE_MAX = args.add_rate_threshold
    print(f"[saturation] ADD-rate threshold = {_qa._ADD_RATE_MAX}")

    extra_body = json.loads(args.extra_body_json) if args.extra_body_json else None

    if args.sampling_policy not in SIDECAR_FREE_POLICIES and not args.cluster_sidecar:
        p.error(f"--sampling-policy={args.sampling_policy} requires --cluster-sidecar")

    project_root = Path(__file__).resolve().parent
    if args.results_root is None:
        results_root = RESULTS_DIR
    else:
        rr = Path(args.results_root)
        results_root = rr if rr.is_absolute() else project_root / rr

    DATASET = args.dataset
    SEED = args.seed

    for i in range(args.n_runs):
        print(f"Loading dataset '{DATASET}' (seed={SEED+i})...")
        _cleaned = _load_dataset(DATASET)
        rng = random.Random(SEED + i)
        rng.shuffle(_cleaned)
        print(f"Full cleaned dataset: {len(_cleaned)} trajectories")

        cluster_reps = None
        if args.sampling_policy not in SIDECAR_FREE_POLICIES:
            _cleaned = attach_clusters_from_sidecar(
                _cleaned, args.cluster_sidecar, cluster_key_out=args.cluster_key
            )
            if args.sampling_policy == "representative_seeded_balanced":
                cluster_reps = load_cluster_representatives_from_sidecar(args.cluster_sidecar)

        async def _run_all() -> None:
            for sample_size in args.sample_sizes:
                if args.sampling_policy == "random":
                    sample = rng.sample(_cleaned, min(sample_size, len(_cleaned)))
                    await run_pipeline_robust(
                        data=sample,
                        dataset=DATASET,
                        batch_size=args.batch_size,
                        seed=SEED + i,
                        model=args.model,
                        concurrency=args.concurrency,
                        chunk_size=args.chunk_size,
                        endpoint=args.endpoint,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        extra_body=extra_body,
                        max_call_seconds=args.max_call_seconds,
                        max_batch_failures=args.max_batch_failures,
                        auto_resume=args.auto_resume,
                        resume_run_id=args.resume_run_id,
                        stream=args.stream,
                        results_root=results_root,
                        sampling_policy=args.sampling_policy,
                        code_manager_prompt=args.code_manager_prompt,
                        saturation_criterion=args.saturation_criterion,
                    )
                elif args.sampling_policy == "theoretical_sampling":
                    n_total = min(sample_size, len(_cleaned))
                    bs = args.batch_size
                    n_planned = (n_total + bs - 1) // bs
                    pool_state = {
                        "remaining": list(_cleaned),
                        "drawn": 0,
                        "batch_index": 0,
                    }

                    def _sampler(codebook, attribution, _bs=bs, _seed=SEED + i,
                                 _n_total=n_total, _ck=args.cluster_key,
                                 _state=pool_state):
                        if _state["drawn"] >= _n_total or not _state["remaining"]:
                            return []
                        take = min(_bs, _n_total - _state["drawn"], len(_state["remaining"]))
                        batch = sample_one_batch_theoretical(
                            _state["remaining"], take,
                            cluster_key=_ck,
                            codebook=codebook,
                            cluster_attribution=attribution,
                            seed=_seed + _state["batch_index"],
                        )
                        chosen_ids = {id(x) for x in batch}
                        _state["remaining"] = [
                            x for x in _state["remaining"] if id(x) not in chosen_ids
                        ]
                        _state["drawn"] += len(batch)
                        _state["batch_index"] += 1
                        return batch

                    await run_pipeline_robust(
                        adaptive_sampler=_sampler,
                        n_batches_planned_for_adaptive=n_planned,
                        dataset=DATASET,
                        batch_size=args.batch_size,
                        seed=SEED + i,
                        model=args.model,
                        concurrency=args.concurrency,
                        chunk_size=args.chunk_size,
                        endpoint=args.endpoint,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        extra_body=extra_body,
                        max_call_seconds=args.max_call_seconds,
                        max_batch_failures=args.max_batch_failures,
                        auto_resume=args.auto_resume,
                        resume_run_id=args.resume_run_id,
                        stream=args.stream,
                        results_root=results_root,
                        sampling_policy=args.sampling_policy,
                        code_manager_prompt=args.code_manager_prompt,
                        saturation_criterion=args.saturation_criterion,
                    )
                elif args.sampling_policy == "codebook_directed":
                    n_total = min(sample_size, len(_cleaned))
                    bs = args.batch_size
                    n_planned = (n_total + bs - 1) // bs
                    _oai_client = openai.OpenAI()
                    fp_matrix, fp_ids = compute_or_load_fingerprint_embeddings(
                        DATASET, oc_model=args.model, client=_oai_client
                    )
                    fp_id_to_idx = {iid: idx for idx, iid in enumerate(fp_ids)}

                    pool_state = {
                        "remaining": list(_cleaned),
                        "drawn": 0,
                        "batch_index": 0,
                    }

                    def _cb_sampler(codebook, _attribution, _bs=bs, _seed=SEED + i,
                                    _n_total=n_total, _state=pool_state,
                                    _client=_oai_client, _model=args.model,
                                    _fp_matrix=fp_matrix, _fp_id_to_idx=fp_id_to_idx,
                                    _explore_ratio=args.explore_ratio):
                        if _state["drawn"] >= _n_total or not _state["remaining"]:
                            return []
                        take = min(_bs, _n_total - _state["drawn"], len(_state["remaining"]))
                        gap_signals = extract_gap_signals(codebook)
                        queries: list[tuple[str, float]] = []
                        if gap_signals:
                            queries = format_gap_queries_with_llm(
                                gap_signals, client=_client, model=_model
                            )
                        if queries:
                            query_emb = embed_queries(
                                [q[0] for q in queries], client=_client
                            )
                            batch = sample_one_batch_codebook_directed(
                                _state["remaining"], take,
                                queries=queries,
                                query_embeddings=query_emb,
                                fingerprint_embeddings=_fp_matrix,
                                fingerprint_id_to_idx=_fp_id_to_idx,
                                explore_ratio=_explore_ratio,
                                seed=_seed + _state["batch_index"],
                            )
                            print(f"[codebook_directed] batch {_state['batch_index']+1}: "
                                  f"{len(gap_signals)} gaps → {len(queries)} queries → "
                                  f"{len(batch)} samples (explore_ratio={_explore_ratio})")
                        else:
                            rng = random.Random(_seed + _state["batch_index"])
                            batch = rng.sample(_state["remaining"], take)
                            print(f"[codebook_directed] batch {_state['batch_index']+1}: "
                                  f"no gaps → random fallback ({len(batch)} samples)")
                        chosen_ids = {id(x) for x in batch}
                        _state["remaining"] = [
                            x for x in _state["remaining"] if id(x) not in chosen_ids
                        ]
                        _state["drawn"] += len(batch)
                        _state["batch_index"] += 1
                        return batch

                    await run_pipeline_robust(
                        adaptive_sampler=_cb_sampler,
                        n_batches_planned_for_adaptive=n_planned,
                        dataset=DATASET,
                        batch_size=args.batch_size,
                        seed=SEED + i,
                        model=args.model,
                        concurrency=args.concurrency,
                        chunk_size=args.chunk_size,
                        endpoint=args.endpoint,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        extra_body=extra_body,
                        max_call_seconds=args.max_call_seconds,
                        max_batch_failures=args.max_batch_failures,
                        auto_resume=args.auto_resume,
                        resume_run_id=args.resume_run_id,
                        stream=args.stream,
                        results_root=results_root,
                        sampling_policy=args.sampling_policy,
                        code_manager_prompt=args.code_manager_prompt,
                        saturation_criterion=args.saturation_criterion,
                    )
                else:
                    batches = build_batches(
                        _cleaned,
                        n_total=min(sample_size, len(_cleaned)),
                        batch_size=args.batch_size,
                        policy=args.sampling_policy,
                        cluster_key=args.cluster_key,
                        seed=SEED + i,
                        cluster_representatives=cluster_reps,
                        cap_alpha=args.cap_alpha,
                    )
                    await run_pipeline_robust(
                        prebuilt_batches=batches,
                        dataset=DATASET,
                        batch_size=args.batch_size,
                        seed=SEED + i,
                        model=args.model,
                        concurrency=args.concurrency,
                        chunk_size=args.chunk_size,
                        endpoint=args.endpoint,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        extra_body=extra_body,
                        max_call_seconds=args.max_call_seconds,
                        max_batch_failures=args.max_batch_failures,
                        auto_resume=args.auto_resume,
                        resume_run_id=args.resume_run_id,
                        stream=args.stream,
                        results_root=results_root,
                        sampling_policy=args.sampling_policy,
                        code_manager_prompt=args.code_manager_prompt,
                        saturation_criterion=args.saturation_criterion,
                    )

        asyncio.run(_run_all())


if __name__ == "__main__":
    main()
