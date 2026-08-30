"""codebook_retrieval.py — fingerprint embeddings + LLM query reformatting
for the `codebook_directed` sampling policy.

The policy reads the latest codebook between batches, extracts gap signals
(thin/flagged/underdeveloped/open_questions), turns them into retrieval
queries via a small gpt-4.1-mini call, embeds queries with text-embedding-3-small,
and cosine-ranks remaining trajectories' fingerprint embeddings.

Fingerprints are concatenations of `code + memo` pairs from each trajectory's
cached offline open-coding. Embeddings are computed once per (dataset,
oc_source, embedding_model) and cached to disk.
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path
from typing import Callable

import numpy as np
from openai import OpenAI

from utils.utils import RESULTS_DIR

OFFLINE_DIR = RESULTS_DIR / "offline_coding_results"
CACHE_DIR = RESULTS_DIR / "fingerprint_embeddings"

EMBEDDING_MODEL_DEFAULT = "text-embedding-3-large"
EMBEDDING_BATCH = 100
FINGERPRINT_MAX_CHARS = 4000   # ~1000 tokens, well under text-embedding-3-large's 8191


# ---------------------------------------------------------------------------
# Fingerprint loading
# ---------------------------------------------------------------------------

def _normalize_model_name(model: str) -> str:
    """Match semantic_compression.py / offline-coding cache convention: replace
    '/', '-', '.' with '_' so 'gpt-4.1-mini' → 'gpt_4_1_mini'."""
    return model.replace("/", "_").replace("-", "_").replace(".", "_")


def _find_open_coding_file(dataset: str, oc_model: str) -> Path:
    """Locate the most recent open_coding_all_<dataset>_<oc_model>_*.json.

    Tries both the raw model name and the normalized form (hyphens/dots → '_')
    so callers can pass either ``gpt-4.1-mini`` or ``gpt_4_1_mini``.
    """
    tried: list[str] = []
    for variant in {oc_model, _normalize_model_name(oc_model)}:
        pattern = str(OFFLINE_DIR / f"open_coding_all_{dataset}_{variant}_*.json")
        tried.append(pattern)
        matches = sorted(glob.glob(pattern))
        if matches:
            return Path(matches[-1])
    raise FileNotFoundError(
        f"No offline open-coding file matched any of:\n  - "
        + "\n  - ".join(tried)
        + "\nRequired for codebook_directed sampling. Run the offline open-coding "
        f"cache build for dataset={dataset!r} model={oc_model!r} first."
    )


def _format_fingerprint(record: dict) -> str:
    """Build a single fingerprint string from one offline-coding record.

    Schema reminder: record has `instance_id`, `status`, `chunk_codings[*].codes[*]`
    where each code has {code, memo, steps, quote}. We concatenate
    `<status> | <code1> :: <memo1> | <code2> :: <memo2> | ...` and truncate.
    """
    status = record.get("status", "unknown")
    pieces: list[str] = [f"status={status}"]
    for chunk in record.get("chunk_codings", []) or []:
        if not isinstance(chunk, dict):
            continue
        for code_entry in chunk.get("codes", []) or []:
            if not isinstance(code_entry, dict):
                continue
            code = (code_entry.get("code") or "").strip()
            memo = (code_entry.get("memo") or "").strip()
            if not code and not memo:
                continue
            pieces.append(f"{code} :: {memo}" if memo else code)
    fp = " | ".join(pieces)
    if len(fp) > FINGERPRINT_MAX_CHARS:
        fp = fp[:FINGERPRINT_MAX_CHARS]
    return fp


def load_open_coding_fingerprints(dataset: str, oc_model: str = "gpt-4.1-mini"
                                  ) -> tuple[dict[str, str], str]:
    """Return ({instance_id: fingerprint_text}, source_file_stem).

    Picks the most recent matching file under
    coding_results/offline_coding_results/.
    """
    src = _find_open_coding_file(dataset, oc_model)
    records = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"{src} is not a JSON list")
    fingerprints: dict[str, str] = {}
    for r in records:
        if not isinstance(r, dict):
            continue
        iid = r.get("instance_id")
        if not iid:
            continue
        fp = _format_fingerprint(r)
        if fp:
            fingerprints[iid] = fp
    return fingerprints, src.stem


# ---------------------------------------------------------------------------
# Embedding cache (fingerprints)
# ---------------------------------------------------------------------------

def _cache_paths(dataset: str, oc_stem: str, embedding_model: str
                 ) -> tuple[Path, Path]:
    emb_tag = _normalize_model_name(embedding_model)
    base = CACHE_DIR / f"{dataset}_{oc_stem}_{emb_tag}"
    return base.with_suffix(".npy"), Path(str(base) + ".ids.json")


def compute_or_load_fingerprint_embeddings(
    dataset: str,
    *,
    oc_model: str = "gpt-4.1-mini",
    embedding_model: str = EMBEDDING_MODEL_DEFAULT,
    client: OpenAI | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Return (matrix, instance_ids_in_row_order). Caches to disk after first compute.

    Cache location: coding_results/fingerprint_embeddings/<dataset>_<oc_stem>_<model>.npy
    plus a sibling .ids.json with the row-order instance_ids.
    """
    fingerprints, oc_stem = load_open_coding_fingerprints(dataset, oc_model=oc_model)
    npy_path, ids_path = _cache_paths(dataset, oc_stem, embedding_model)

    if npy_path.exists() and ids_path.exists():
        matrix = np.load(npy_path)
        ids = json.loads(ids_path.read_text(encoding="utf-8"))
        if matrix.shape[0] == len(ids) == len(fingerprints):
            print(f"[codebook_retrieval] loaded cached embeddings: {npy_path.name} "
                  f"({matrix.shape[0]} records, dim={matrix.shape[1]})")
            return matrix, ids
        print(f"[codebook_retrieval] cache size mismatch, recomputing "
              f"(matrix={matrix.shape[0]}, ids={len(ids)}, fps={len(fingerprints)})")

    ids = sorted(fingerprints.keys())
    texts = [fingerprints[iid] for iid in ids]

    if client is None:
        client = OpenAI()

    print(f"[codebook_retrieval] embedding {len(texts)} fingerprints "
          f"with {embedding_model} (batch={EMBEDDING_BATCH})...")
    vecs: list[list[float]] = []
    for i in range(0, len(texts), EMBEDDING_BATCH):
        chunk = texts[i:i + EMBEDDING_BATCH]
        resp = client.embeddings.create(model=embedding_model, input=chunk)
        for d in resp.data:
            vecs.append(d.embedding)
    matrix = np.asarray(vecs, dtype=np.float32)
    # Normalize for cosine-via-dot-product
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix = matrix / norms

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(npy_path, matrix)
    ids_path.write_text(json.dumps(ids), encoding="utf-8")
    print(f"[codebook_retrieval] cached → {npy_path.name}")
    return matrix, ids


# ---------------------------------------------------------------------------
# Query embedding
# ---------------------------------------------------------------------------

def embed_queries(
    queries: list[str],
    *,
    client: OpenAI | None = None,
    embedding_model: str = EMBEDDING_MODEL_DEFAULT,
) -> np.ndarray:
    """Embed a small list of queries in a single batched call. L2-normalized."""
    if not queries:
        return np.zeros((0, 1536), dtype=np.float32)
    if client is None:
        client = OpenAI()
    resp = client.embeddings.create(model=embedding_model, input=queries)
    vecs = np.asarray([d.embedding for d in resp.data], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


# ---------------------------------------------------------------------------
# LLM query reformatting
# ---------------------------------------------------------------------------

_QUERY_GEN_SYSTEM = (
    "You reformulate gaps in a grounded-theory codebook into concise retrieval "
    "queries. The queries will be matched (via embedding cosine similarity) "
    "against per-trajectory open-coding fingerprints — short strings of the form "
    "'status=<resolved|failed> | <code> :: <memo> | <code> :: <memo> | ...' "
    "where each code is a behavioral label and the memo is 1-3 sentences of "
    "interpretation. Phrase each query in the same behavioral, mechanism-focused "
    "vocabulary (e.g. 'agent gives up after first failing test', 'repeated "
    "redundant tool calls without progress'). Never echo the codebook's "
    "structural metadata (no 'thin', 'flagged', 'member_count' words). "
    "Return STRICT JSON of the form: "
    '{"queries":[{"query":"...","weight":<number>}, ...]} '
    "and nothing else."
)


def format_gap_queries_with_llm(
    gap_signals: list[dict],
    *,
    client: OpenAI | None = None,
    model: str = "gpt-4.1-mini",
    max_queries: int = 10,
) -> list[tuple[str, float]]:
    """Turn gap signals into retrieval queries. Falls back to raw text on LLM failure.

    Each gap_signal is {"text": str, "weight": float, "kind": str}. Weights are
    preserved from the source signal — the LLM may merge or split signals but
    should not invent new weight values.
    """
    if not gap_signals:
        return []
    if client is None:
        client = OpenAI()

    user_payload = {
        "gaps": gap_signals[:30],   # cap input
        "max_queries": max_queries,
    }
    user_msg = (
        f"Codebook gaps to address:\n{json.dumps(user_payload, ensure_ascii=False)}\n\n"
        f"Produce at most {max_queries} retrieval queries. Group similar gaps; "
        f"preserve the source gap's weight when assigning a query weight (sum the "
        f"weights of gaps that merge into one query). Return strict JSON."
    )

    # GPT-5 family only supports default temperature (=1). Pass temperature only
    # for older models where setting 0.0 is meaningful for reproducibility.
    create_kwargs: dict = {
        "model": model,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": _QUERY_GEN_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
    }
    if not model.startswith("gpt-5"):
        create_kwargs["temperature"] = 0.0

    try:
        resp = client.chat.completions.create(**create_kwargs)
        raw = resp.choices[0].message.content or ""
        parsed = json.loads(raw)
        queries_raw = parsed.get("queries") or []
        out: list[tuple[str, float]] = []
        for q in queries_raw:
            if not isinstance(q, dict):
                continue
            text = (q.get("query") or "").strip()
            try:
                weight = float(q.get("weight", 1.0))
            except (TypeError, ValueError):
                weight = 1.0
            if text and weight > 0:
                out.append((text, weight))
        if out:
            return out[:max_queries]
    except Exception as e:
        print(f"[codebook_retrieval] LLM query gen failed ({type(e).__name__}: {e}); "
              f"falling back to raw gap text")

    # Fallback: use raw gap text
    return [(s["text"], float(s.get("weight", 1.0))) for s in gap_signals[:max_queries]]


# ---------------------------------------------------------------------------
# Codebook lookup (mid-run)
# ---------------------------------------------------------------------------

_CB_RE = re.compile(r"^codebook_.+_b(\d+)_v(\d+)\.json$")


def find_latest_codebook(run_dir: Path) -> dict | None:
    """Return the highest (batch, version) codebook dict under run_dir/codebook/, or None."""
    cb_dir = Path(run_dir) / "codebook"
    if not cb_dir.exists():
        return None
    best: tuple[int, int, Path] | None = None
    for p in cb_dir.glob("codebook_*_v*.json"):
        m = _CB_RE.match(p.name)
        if not m:
            continue
        bi, v = int(m.group(1)), int(m.group(2))
        if best is None or (bi, v) > (best[0], best[1]):
            best = (bi, v, p)
    if best is None:
        return None
    try:
        return json.loads(best[2].read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


# ---------------------------------------------------------------------------
# Thunk builder — convenience for the pipeline dispatch closure
# ---------------------------------------------------------------------------

def make_query_embedder(client: OpenAI | None = None,
                        embedding_model: str = EMBEDDING_MODEL_DEFAULT
                        ) -> Callable[[list[str]], np.ndarray]:
    """Return a closure that embeds queries on demand using a shared client."""
    _client = client or OpenAI()
    def _embed(queries: list[str]) -> np.ndarray:
        return embed_queries(queries, client=_client, embedding_model=embedding_model)
    return _embed
