import json
import random
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "neulab/agent-data-collection"
# DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR = Path("./data")
print(f"Data directory: {DATA_DIR.resolve()}")

DATASETS = {
    "swe_gym": "swe-gym_openhands_sampled_trajectories/full_raw.jsonl",
    "go_browse_wa": "go-browse-wa-raw/data",
    "nebius_swe_agent": "nebius_SWE-agent-trajectories/full_raw.jsonl",
    # tau_bench is a local merge of four rollout files (see
    # data/build_tau_bench_splits.py). Records carry a top-level `resolved`
    # bool just like nebius_swe_agent, so they use _annotate_tau.
    "tau_bench": "<local: data/tau_bench/*.json (merged)>",
    # Annotated failure sets — loaded from local jsonl, not HF.
    # They share the go_browse_wa record shape (system+user at msgs[0:2],
    # traj_data.success), so annotate_status / clean_record fall through to
    # the browser annotator via the else-branch.
    "alfworld": "<local: data/alfworld_failure_100.jsonl>",
    "gaia":     "<local: data/gaia_failure_50.jsonl>",
    "webshop":  "<local: data/webshop_failure_50.jsonl>",
    # OpenHands user-feedback set: 275 trajectories with positive/negative
    # human labels (mapped to traj_data.success). 138/137 train/test split.
    "openhands_feedback": "<local: data/openhands_feedback_train_138.jsonl>",
}

# Status strings that mean "the agent succeeded at the task".
# Used by pipeline / evaluate to flip success/failure uniformly across datasets.
SUCCESS_STATUSES = frozenset({"resolved", "success"})


def is_success(record: dict) -> bool:
    """Return True iff the record's status indicates task success."""
    return record.get("status") in SUCCESS_STATUSES


def _reservoir_sample(path: str, n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    reservoir: list[dict] = []
    total = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            total += 1
            rec = json.loads(line)
            if len(reservoir) < n:
                reservoir.append(rec)
            else:
                j = rng.randint(0, total - 1)
                if j < n:
                    reservoir[j] = rec
    return reservoir


def load_dataset(name: str, sample_size: int = 1000, seed: int = 42) -> list[dict]:
    """Load a dataset from the pre-sampled train split and return a subset.

    Args:
        name: One of "swe_gym".
        sample_size: Number of records to return. If >= the train file size,
                     returns all records.
        seed: Random seed for reproducible subsetting.

    Returns:
        List of records as dicts.
    """
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {list(DATASETS)}")

    train_path = DATA_DIR / f"{name}_train_1000.jsonl"
    if not train_path.exists():
        # Fall back to any *_train_*.jsonl with the same prefix (e.g.
        # openhands_feedback_train_138.jsonl). Picks the largest split if
        # multiple match, since the canonical pattern is *_train_<N>.jsonl.
        matches = sorted(DATA_DIR.glob(f"{name}_train_*.jsonl"))
        if not matches:
            raise FileNotFoundError(
                f"Train file not found: {train_path}. "
                "Run data/data_preparation.ipynb first."
            )
        train_path = matches[-1]

    print(f"[{name}] Loading from train split: {train_path}")
    with open(train_path, encoding="utf-8") as f:
        all_records = [json.loads(line) for line in f]

    if sample_size >= len(all_records):
        return all_records

    rng = random.Random(seed)
    return rng.sample(all_records, sample_size)


def load_all(sample_size: int = 1000, seed: int = 42) -> dict[str, list[dict]]:
    """Load all datasets, returning a dict keyed by dataset name."""
    return {name: load_dataset(name, sample_size=sample_size, seed=seed) for name in DATASETS}


def _annotate_swe(record: dict) -> str:
    """Return status string from swe_gym test_result.

    Priority: resolved > empty_generation > failed_apply_patch > test_timeout > error_eval > failed
    """
    report = (record.get("test_result") or {}).get("report") or {}
    if report.get("resolved"):
        return "resolved"
    if report.get("empty_generation"):
        return "empty_generation"
    if report.get("failed_apply_patch"):
        return "failed_apply_patch"
    if report.get("test_timeout"):
        return "test_timeout"
    if report.get("error_eval"):
        return "error_eval"
    return "failed"


def _annotate_nebius(record: dict) -> str:
    """Return status string for nebius_SWE-agent-trajectories records.

    The build script stores the source `target` boolean as `resolved`.
    """
    return "resolved" if record.get("resolved") else "failed"


def _annotate_tau(record: dict) -> str:
    """Return status string for tau_bench records (top-level `resolved` bool)."""
    return "resolved" if record.get("resolved") else "failed"


def _annotate_browser(record: dict) -> str:
    """Return status string from go_browse_wa traj_data."""
    traj = record.get("traj_data") or {}
    # direct success flag
    if "success" in traj:
        return "success" if traj["success"] else "failed"
    # nested under output
    output = traj.get("output") or {}
    if "success" in output:
        return "success" if output["success"] else "failed"
    return "unknown"


def clean_record(record: dict, dataset: str) -> dict:
    """Return a cleaned record with standardised keys.

    Output keys
    -----------
    instance_id : str
    run_id      : str
    context     : dict
        system_prompt    : str   – general agent instructions (system message)
        task_description : str   – the concrete task/PR description (first user message)
        tools            : list  – tool definitions available to the agent
    trajectory  : list[dict]  – messages after the initial task message
    status      : str         – outcome label (see annotate_status)
    """
    msgs = record.get("messages") or []
    system_prompt = msgs[0].get("content", "") if len(msgs) > 0 else ""
    task_description = msgs[1].get("content", "") if len(msgs) > 1 else ""
    trajectory = msgs[2:] if len(msgs) > 2 else []

    if dataset == "swe_gym":
        annotate_fn = _annotate_swe
    elif dataset == "nebius_swe_agent":
        annotate_fn = _annotate_nebius
    elif dataset == "tau_bench":
        annotate_fn = _annotate_tau
    else:
        annotate_fn = _annotate_browser

    return {
        "instance_id": record.get("instance_id"),
        "run_id": record.get("run_id"),
        "context": {
            "system_prompt": system_prompt,
            "task_description": task_description,
            "tools": record.get("tools") or [],
        },
        "trajectory": trajectory,
        "status": record.get("status") or annotate_fn(record),
    }


def clean_dataset(records: list[dict], dataset: str) -> list[dict]:
    """Apply clean_record to every record in a dataset."""
    return [clean_record(r, dataset) for r in records]


def chunk_trajectory(trajectory: list[dict], step: int) -> list[list[dict]]:
    """Split a trajectory into chunks of `step` messages.

    Args:
        trajectory: List of message dicts (e.g. from a cleaned record's 'trajectory' field).
        step: Number of messages per chunk.

    Returns:
        List of chunks; the last chunk may be smaller than `step`.
    """
    if step <= 0:
        raise ValueError(f"step must be a positive integer, got {step}")
    return [trajectory[i : i + step] for i in range(0, len(trajectory), step)]


def annotate_status(records: list[dict], dataset: str) -> list[dict]:
    """Annotate each record in-place with a 'status' field.

    Args:
        records: List of records from load_dataset().
        dataset: Either "swe_gym" or "go_browse_wa".

    Returns:
        The same list with a 'status' key added to each record.

    SWE statuses   : resolved | failed | empty_generation | failed_apply_patch | test_timeout | error_eval
    Browser statuses: success | failed | unknown
    """
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from: {list(DATASETS)}")

    if dataset == "swe_gym":
        annotate_fn = _annotate_swe
    elif dataset == "nebius_swe_agent":
        annotate_fn = _annotate_nebius
    elif dataset == "tau_bench":
        annotate_fn = _annotate_tau
    else:
        annotate_fn = _annotate_browser
    for record in records:
        record["status"] = annotate_fn(record)
    return records

