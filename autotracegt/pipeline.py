"""
pipeline.py — AutoTraceGT end-to-end grounded-theory coding pipeline.

Multi-agent loop, one iteration per batch of trajectories:
  1. Open coding      → <run_dir>/open_coding/open_coding_{batch_id}_*.json
  2. Axial coding     → <run_dir>/axial_coding/axial_coding_{batch_id}.json
  3. Post-axial eval  → <run_dir>/post_axial_eval/post_axial_eval_{batch_id}.json
  4. Codebook update  → <run_dir>/codebook/codebook_{batch_id}_v{n}.json
                        + update_log_{batch_id}_v{n}.json
After the loop:
  5. Selective coding → <run_dir>/selective_coding/selective_coding.json

Each pipeline run writes to its own timestamped folder:
  coding_results/<dataset>_<YYYYMMDD_HHMMSS_ffffff>_<pid>/

The loop stops early once the codebook is saturated — either the ADD-rate
stays below threshold for two consecutive batches (`add_rate_streak`,
default) or the codebook has no thin and no flagged categories
(`gt_theoretical`).
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from utils.trajectory_processing import annotate_status, clean_dataset
from utils.utils import RESULTS_DIR, DEFAULT_CONCURRENCY, DEFAULT_MODEL, OFFLINE_CODING_DIR
from agents.open_coding import OpenCodingAgent, TrajectoryCoding, save_all_codings, load_offline_index
from agents.axial_coding import AxialCodingAgent, load_open_coding_results, save_axial_coding
from agents.code_manager import CodeManagerAgent, load_codebook
from agents.post_axial_eval import PostAxialEvalAgent, save_post_axial_eval
from agents.selective_coding import SelectiveCodingAgent, load_codebook_and_update_log, load_all_update_logs, save_selective_coding
from sampling_policy import POLICIES, attach_clusters_from_sidecar, build_batches, load_cluster_representatives_from_sidecar, sample_one_batch_theoretical, update_cluster_attribution, is_gt_saturated

load_dotenv()

# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).resolve().parent / "data"

DATASETS: dict[str, str] = {
    "swe_gym": "swe_gym_train_1000.jsonl",
    "go_browse_wa": "go_browse_wa_train_1000.jsonl",
    "nebius_swe_agent": "nebius_swe_agent_train_1000.jsonl",
    "tau_bench": "tau_bench_train_1000.jsonl",
}


def _load_dataset(name: str) -> list[dict]:
    """Load, annotate, and clean a dataset by name using the DATASETS registry."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {list(DATASETS)}")
    path = DATA_DIR / DATASETS[name]
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    annotate_status(records, dataset=name)
    return clean_dataset(records, dataset=name)


# ---------------------------------------------------------------------------
# Stability check
# ---------------------------------------------------------------------------

# Thresholds
_ADD_RATE_MAX    = 0.1   # new categories < 10 % of all actions
_CONSOLIDATE_MIN = 0.70   # MERGE + CONFIRM > 70 % of all actions
_FLAG_RATE_MAX   = 0.05   # FLAG < 5 % of all actions
_STABLE_STREAK   = 2      # consecutive batches that must all pass


def _batch_stable(update_log: list[dict]) -> tuple[bool, str]:
    """Check one batch's update log against the three stability thresholds.

    Returns (is_stable, summary_string).
    """
    if not update_log:
        return False, "empty update log"
    entries = [e for e in update_log if isinstance(e, dict)]
    total = len(entries)
    if total == 0:
        return False, "no valid log entries"
    actions = [e.get("action", "").upper() for e in entries]
    print(f"  Actions distribution: {json.dumps({a: actions.count(a) for a in set(actions)}, indent=2)}")
    add_rate    = actions.count("ADD")     / total
    consol_rate = (actions.count("MERGE") + actions.count("CONFIRM")) / total
    flag_rate   = actions.count("FLAG")    / total
    summary = (
        f"ADD={add_rate:.0%}  MERGE+CONFIRM={consol_rate:.0%}  FLAG={flag_rate:.0%}"
        f"  (n={total})"
    )
    stable = (
        add_rate    < _ADD_RATE_MAX
    )
    print(f"  Stability check: {summary}  {'✓' if stable else '✗'}")
    return stable, summary


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

async def run_pipeline(
    data: list | None = None,
    dataset: str = "swe_gym",
    batch_size: int = 30,
    model: str = DEFAULT_MODEL,
    concurrency: int = DEFAULT_CONCURRENCY,
    chunk_size: int = 50,
    seed: int | None = None,
    resume_run_id: str | None = None,
    offline_coding_dir: Path | None = OFFLINE_CODING_DIR,
    endpoint: str = "openai",
    max_tokens: int | None = None,
    temperature: float | None = None,
    extra_body: dict | None = None,
    prebuilt_batches: list[list] | None = None,
    results_root: Path = RESULTS_DIR,
    sampling_policy: str = "random",
    code_manager_prompt: str = "code_manager_system",
    adaptive_sampler=None,
    n_batches_planned_for_adaptive: int | None = None,
    saturation_criterion: str = "add_rate_streak",
) -> None:
    """Run the full grounded-theory pipeline over batched trajectory data.

    Args:
        data:               Pre-built list of trajectory records to analyse.
                            Can be omitted when offline_coding_dir covers all
                            records (pure offline mode).
        dataset:            Dataset key used for naming output files.
        batch_size:         Number of trajectories per batch.
        model:              OpenAI model name used by all three agents.
        concurrency:        Max parallel LLM calls in open coding.
        chunk_size:         Trajectory steps per open-coding chunk.
        seed:               Optional seed recorded in run metadata only.
        resume_run_id:      If given (e.g. "swe_gym_20260406_033653"), resume
                            an existing run rather than starting fresh.
        offline_coding_dir: Directory of pre-computed open-coding JSON files.
                            Defaults to OFFLINE_CODING_DIR env var.

                            - Pure offline mode: set this and leave data=None.
                              The pipeline batches codings from the dir directly
                              and skips the LLM open-coding step entirely.
                            - Hybrid mode: set this together with data.
                              The open-coding agent serves cache hits from the
                              dir and only calls the LLM for misses.
    """
    if data is None and offline_coding_dir is None and prebuilt_batches is None and adaptive_sampler is None:
        raise ValueError("Provide either data, offline_coding_dir, prebuilt_batches, or adaptive_sampler.")
    if prebuilt_batches is not None and (data is not None or (not offline_coding_dir is None and offline_coding_dir != OFFLINE_CODING_DIR)):
        raise ValueError("prebuilt_batches cannot be combined with data or a non-default offline_coding_dir.")
    if adaptive_sampler is not None and (data is not None or prebuilt_batches is not None):
        raise ValueError("adaptive_sampler cannot be combined with data or prebuilt_batches.")
    if saturation_criterion not in {"add_rate_streak", "gt_theoretical"}:
        raise ValueError(f"Unknown saturation_criterion: {saturation_criterion!r}")

    # ---- 1. Batch the dataset (raw records or pre-computed codings) -----
    offline_only = not data and prebuilt_batches is None and adaptive_sampler is None and offline_coding_dir is not None

    if adaptive_sampler is not None:
        # Adaptive sampling: batches[k] is filled by the sampler at the top of
        # each loop iteration (see below). Pre-allocate placeholders.
        n_planned = n_batches_planned_for_adaptive or 1
        batches: list = [None] * n_planned
        print(f"Adaptive sampling enabled (n_batches_planned={n_planned}, batch_size={batch_size})")
    elif prebuilt_batches is not None:
        batches = list(prebuilt_batches)
        flat_size = sum(len(b) for b in batches)
        print(f"Prebuilt batches: {len(batches)} batches, {flat_size} items total  |  Batch size: {batch_size}")
    elif offline_only:
        assert offline_coding_dir is not None  # guaranteed by offline_only definition
        print(f"[run_pipeline] Pure offline mode — loading codings from {offline_coding_dir}")
        all_offline: list[TrajectoryCoding] = list(
            load_offline_index(offline_coding_dir, model_filter=model).values()
        )
        if not all_offline:
            raise ValueError(f"No valid open-coding files found in {offline_coding_dir}")
        n_batches = max(1, len(all_offline) // batch_size)
        batches = [all_offline[i * batch_size: (i + 1) * batch_size] for i in range(n_batches)]
        remainder_c = all_offline[n_batches * batch_size:]
        if remainder_c:
            batches[-1].extend(remainder_c)
        print(f"Offline codings: {len(all_offline)}  |  Batch size: {batch_size}  |  Batches: {len(batches)}")
    else:
        assert data is not None  # guaranteed: either data or offline_coding_dir must be set
        cleaned = data
        n_batches = max(1, len(cleaned) // batch_size)
        batches = [cleaned[i * batch_size: (i + 1) * batch_size] for i in range(n_batches)]
        remainder_r = cleaned[n_batches * batch_size:]
        if remainder_r:
            batches[-1].extend(remainder_r)
        print(f"Dataset size: {len(cleaned)}  |  Batch size: {batch_size}  |  Batches: {len(batches)}")

    # ---- 1b. Create (or reuse) per-run output folder -------------------
    if resume_run_id:
        # Strip optional dataset prefix so bare timestamps also work
        folder_name = (resume_run_id if resume_run_id.startswith(dataset)
                       else f"{dataset}_{resume_run_id}")
        run_dir = results_root / folder_name
        if not run_dir.exists():
            raise FileNotFoundError(f"Resume run directory not found: {run_dir}")
        run_id = resume_run_id
        print(f"Resuming run: {run_dir}")
    else:
        # Include microseconds + PID to prevent parallel-launch collisions.
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_{os.getpid()}"
        run_dir = results_root / f"{dataset}_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=False)  # fail fast if somehow collides
        print(f"Run output folder: {run_dir}")

    if adaptive_sampler is not None:
        sample_size = (n_batches_planned_for_adaptive or 0) * batch_size
    elif prebuilt_batches is not None:
        sample_size = sum(len(b) for b in batches)
    elif offline_only:
        sample_size = len(all_offline)  # type: ignore[possibly-undefined]
    else:
        sample_size = len(data or [])
    meta = {
        "run_id": run_id,
        "dataset": dataset,
        "sample_size": sample_size,
        "batch_size": batch_size,
        "n_batches": len(batches),
        "seed": seed,
        "model": model,
        "concurrency": concurrency,
        "chunk_size": chunk_size,
        "offline_coding_dir": str(offline_coding_dir) if offline_coding_dir else None,
        "sampling_policy": sampling_policy,
        "code_manager_prompt": code_manager_prompt,
        "saturation_criterion": saturation_criterion,
    }
    with open(run_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Metadata saved → {run_dir / 'run_meta.json'}")

    # ---- 2. Initialise agents ------------------------------------------
    _llm_kw = dict(endpoint=endpoint, max_tokens=max_tokens,
                   temperature=temperature, extra_body=extra_body)
    open_agent = (
        None if offline_only
        else OpenCodingAgent(model=model, chunk_size=chunk_size, concurrency=concurrency,
                             offline_dir=offline_coding_dir, **_llm_kw)
    )
    axial_agent = AxialCodingAgent(model=model, **_llm_kw)
    eval_agent = PostAxialEvalAgent(model=model, **_llm_kw)
    code_manager = CodeManagerAgent(model=model, **_llm_kw,
                                     system_prompt_name=code_manager_prompt)

    stable_streak: int = 0
    adaptive_codebook: dict | None = None
    adaptive_attribution: dict = {}

    for batch_num in range(len(batches)):
        # Adaptive sampling: produce this batch right before processing it,
        # so the sampler can see the just-updated codebook + attribution.
        if adaptive_sampler is not None:
            next_batch = adaptive_sampler(adaptive_codebook, adaptive_attribution)
            if not next_batch:
                print(f"\nAdaptive sampler exhausted at batch {batch_num + 1}.")
                break
            batches[batch_num] = next_batch
        batch = batches[batch_num]

        batch_id = f"{dataset}_b{batch_num:03d}"
        print(f"\n{'='*60}")
        print(f"Batch {batch_num + 1}/{len(batches)}  id={batch_id}  size={len(batch)}")

        # ---- Resume: skip batches already fully processed --------------
        existing_open = list((run_dir / "open_coding").glob(f"open_coding_{batch_id}_*.json"))
        existing_axial = (run_dir / "axial_coding" / f"axial_coding_{batch_id}.json").exists()
        existing_cb = list((run_dir / "codebook").glob(f"codebook_{batch_id}_v*.json"))
        if existing_open and existing_axial and existing_cb:
            print(f"  Skipping (already done) — loading existing codebook for stability check.")
            open_path = max(existing_open, key=lambda p: p.stat().st_mtime)
            existing_log = list((run_dir / "codebook").glob(f"update_log_{batch_id}_v*.json"))
            new_log = None
            if existing_log:
                best_log = max(existing_log,
                               key=lambda p: int(re.search(r"_v(\d+)\.json$", p.name).group(1)))
                raw_log = best_log.read_text(encoding="utf-8")
                raw_log = re.sub(r",\s*([}\]])", r"\1", raw_log)
                new_log = json.loads(raw_log)
                if not isinstance(new_log, list):
                    new_log = [new_log]
            batch_ok, rate_summary = _batch_stable(new_log or [])
            if batch_ok:
                stable_streak += 1
                print(f"  Stability ✓  {rate_summary}  (streak={stable_streak}/{_STABLE_STREAK})")
            else:
                stable_streak = 0
                print(f"  Stability ✗  {rate_summary}")
            if stable_streak >= _STABLE_STREAK:
                print(f"\nPipeline converged after batch {batch_num + 1} "
                      f"({_STABLE_STREAK} consecutive stable batches). Stopping.")
                break
            continue

        # ---- 3. Open coding --------------------------------------------
        print("  [1/4] Open coding...")
        if offline_only:
            # batch already contains TrajectoryCoding objects loaded from disk
            codings: list[TrajectoryCoding] = batch
            for c in codings:
                c.batch_id = batch_id
            open_path = save_all_codings(codings, batch_id=batch_id, results_dir=run_dir)
            print(f"        → {open_path} (offline)")
        else:
            assert open_agent is not None
            codings = await open_agent.code_all_async(batch)
            for c in codings:
                c.batch_id = batch_id
            open_path = save_all_codings(codings, batch_id=batch_id, results_dir=run_dir)
            print(f"        → {open_path}")

        # ---- 4. Axial coding -------------------------------------------
        print("  [2/4] Axial coding...")
        open_records = load_open_coding_results(batch_id, results_dir=run_dir, path=open_path)
        axial_coding = await axial_agent.code_batch_async(open_records)
        axial_coding.batch_id = batch_id
        axial_path = save_axial_coding(axial_coding, batch_id=batch_id, results_dir=run_dir)
        print(f"        → {axial_path}")

        # ---- 5. Post-axial self-reflection on codebook ----------------
        existing_codebook = load_codebook(results_dir=run_dir)
        if existing_codebook is not None:
            print("  [3/4] Post-axial codebook evaluation...")
            axial_dict = json.loads((run_dir / "axial_coding" / f"axial_coding_{batch_id}.json").read_text())
            evaluation = await eval_agent.evaluate_async(existing_codebook, axial_dict, batch_id)
            eval_path = save_post_axial_eval(evaluation, batch_id=batch_id, results_dir=run_dir)
            print(f"        → {eval_path}  ({evaluation.total_flags} flags)")
            if evaluation.eval_memo:
                print(f"        Memo: {evaluation.eval_memo[:200]}")
        else:
            print("  [3/4] Post-axial eval skipped (no existing codebook)")

        # ---- 6. Codebook init / update ---------------------------------
        print("  [4/4] Updating codebook...")
        new_codebook, new_log = code_manager.run(batch_id=batch_id, results_dir=run_dir)
        if new_codebook is None:
            print("  WARNING: codebook parse failed, stopping pipeline.")
            break

        # ---- 6b. Feed back state to adaptive sampler -------------------
        if adaptive_sampler is not None:
            adaptive_codebook = new_codebook
            # First batch builds the codebook from scratch (init phase) and does
            # not write an update_log. Synthesize ADD entries for each category
            # so attribution gets seeded — without this, batch 1 would lack any
            # priority signal and silently fall through to stratified.
            log_for_attr = new_log
            if (not log_for_attr) and new_codebook is not None:
                log_for_attr = [
                    {"action": "ADD", "target": c.get("category_name")}
                    for c in (new_codebook.get("categories") or [])
                    if isinstance(c, dict) and c.get("category_name")
                ]
            adaptive_attribution = update_cluster_attribution(
                adaptive_attribution, batch, log_for_attr,
                cluster_key="cluster_id",
            )

        # ---- 7. Stability check ----------------------------------------
        batch_ok, rate_summary = _batch_stable(new_log or [])
        if batch_ok:
            stable_streak += 1
            print(f"  Stability ✓  {rate_summary}  (streak={stable_streak}/{_STABLE_STREAK})")
        else:
            stable_streak = 0
            print(f"  Stability ✗  {rate_summary}")

        if saturation_criterion == "add_rate_streak":
            if stable_streak >= _STABLE_STREAK:
                print(f"\nPipeline converged after batch {batch_num + 1} "
                      f"({_STABLE_STREAK} consecutive stable batches). Stopping.")
                break
        elif saturation_criterion == "gt_theoretical":
            if is_gt_saturated(new_codebook):
                n_cats = len(new_codebook.get("categories", []))
                print(f"\nPipeline GT-theoretical saturated after batch {batch_num + 1} "
                      f"(no thin, no flagged, {n_cats} categories). Stopping.")
                break

    else:
        print(f"\nAll {len(batches)} batches processed.")

    # ---- 7. Selective coding (post-loop) -------------------------------
    print(f"\n{'='*60}")
    print("[Selective coding] Loading final codebook and all update logs...")
    try:
        final_codebook, _ = load_codebook_and_update_log(results_dir=run_dir)
        all_update_logs = load_all_update_logs(results_dir=run_dir)
        print(f"  Codebook v{final_codebook.get('version', '?')}  "
              f"({len(final_codebook.get('categories', []))} categories)")
        print(f"  Update log entries across all batches: {len(all_update_logs)}")

        selective_agent = SelectiveCodingAgent(model=model, **_llm_kw)
        selective_result = await selective_agent.code_async(final_codebook, all_update_logs)
        selective_path = save_selective_coding(selective_result, results_dir=run_dir)
        print(f"  Core category: {selective_result.core_category.get('name', '?')}")
        print(f"  Saved → {selective_path}")
    except FileNotFoundError as exc:
        print(f"  WARNING: selective coding skipped — {exc}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="swe_gym", choices=sorted(DATASETS))
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-runs", type=int, default=5)
    p.add_argument("--sample-sizes", type=int, nargs="+",
                   default=[90, 180, 270, 360, 450])
    p.add_argument("--batch-size", type=int, default=30)
    p.add_argument("--chunk-size", type=int, default=50)
    p.add_argument("--concurrency", type=int, default=8)
    from llm.endpoints import ENDPOINTS
    p.add_argument("--endpoint", default="openai", choices=sorted(ENDPOINTS),
                   help="Named endpoint from llm/endpoints.py")
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--extra-body-json", default=None,
                   help="JSON dict merged into every chat completion as extra_body")
    # codebook_directed is adaptive and cluster-free: it is driven by
    # pipeline_robust.py (which owns the retrieval loop), not by this CLI.
    p.add_argument("--sampling-policy", default="random",
                   choices=[pol for pol in POLICIES if pol != "codebook_directed"],
                   help="How to draw items into batches. Non-random policies "
                        "require --cluster-sidecar. For codebook_directed, use "
                        "pipeline_robust.py.")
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
    args = p.parse_args()

    # Rebind module global so _batch_stable() (which reads it on each call) picks up the override.
    globals()["_ADD_RATE_MAX"] = args.add_rate_threshold
    print(f"[saturation] ADD-rate threshold = {_ADD_RATE_MAX}")
    extra_body = json.loads(args.extra_body_json) if args.extra_body_json else None

    if args.sampling_policy != "random" and not args.cluster_sidecar:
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
        # Load & clean the full train split once per outer iteration
        print(f"Loading dataset '{DATASET}' (seed={SEED+i})...")
        _cleaned = _load_dataset(DATASET)
        rng = random.Random(SEED + i)
        rng.shuffle(_cleaned)
        print(f"Full cleaned dataset: {len(_cleaned)} trajectories")

        cluster_reps = None
        if args.sampling_policy != "random":
            _cleaned = attach_clusters_from_sidecar(
                _cleaned, args.cluster_sidecar, cluster_key_out=args.cluster_key
            )
            if args.sampling_policy == "representative_seeded_balanced":
                cluster_reps = load_cluster_representatives_from_sidecar(args.cluster_sidecar)

        async def _run_all() -> None:
            for sample_size in args.sample_sizes:
                if args.sampling_policy == "random":
                    sample = rng.sample(_cleaned, min(sample_size, len(_cleaned)))
                    await run_pipeline(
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
                        results_root=results_root,
                        sampling_policy=args.sampling_policy,
                        code_manager_prompt=args.code_manager_prompt,
                        saturation_criterion=args.saturation_criterion,
                    )
                elif args.sampling_policy == "theoretical_sampling":
                    # Adaptive: build a closure that samples one batch at a
                    # time given the latest codebook + attribution state.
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

                    await run_pipeline(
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
                    await run_pipeline(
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
                        results_root=results_root,
                        sampling_policy=args.sampling_policy,
                        code_manager_prompt=args.code_manager_prompt,
                        saturation_criterion=args.saturation_criterion,
                    )

        asyncio.run(_run_all())


