"""
sampling_policy.py — batch-level sampling policies for the AutoTraceGT pipeline.

Six policies are supported. Four are non-adaptive and accessible via
:func:`sample_batch` + :func:`build_batches`; the other two are *adaptive*
(they read codebook state after each batch) and have dedicated entry points —
:func:`sample_one_batch_theoretical` and
:func:`sample_one_batch_codebook_directed` — called by the pipeline between
batches.

Non-adaptive (sample_batch / build_batches):
  * ``random``                          — uniform random from remaining pool.
  * ``stratified_by_cluster``           — even per-cluster distribution; redistribute
                                          when a cluster is short of its share.
  * ``dynamic_cluster_balancing``       — for batch k+1, weight clusters by
                                          ``1 - empirical_percent_in_batch_k``.
  * ``representative_seeded_balanced``  — batch 0 anchored on cluster centroids
                                          (from sidecar) + stratified fill; later
                                          batches use capped stratified.

Adaptive (sample_one_batch_theoretical):
  * ``theoretical_sampling``            — the grounded-theory sampling primitive
                                          (Glaser & Strauss 1967; Charmaz 2014).
                                          Batch 0 uses stratified-by-cluster.
                                          Batches 1+: read codebook state, target
                                          **thin** (member_count<3) and **flagged**
                                          categories by oversampling clusters that
                                          previously produced those categories. The
                                          caller maintains a running ``cluster_attribution``
                                          dict via :func:`update_cluster_attribution`.

Adaptive, cluster-free (sample_one_batch_codebook_directed):
  * ``codebook_directed``               — GT-faithful theoretical sampling without
                                          any pre-clustering or sidecar. Batch 0
                                          uses random; batches 1+ read the codebook,
                                          extract gap signals (thin/flagged/
                                          underdeveloped/open_questions) via
                                          :func:`extract_gap_signals`, and the
                                          caller turns them into retrieval queries
                                          via an LLM + embedding lookup against
                                          per-trajectory open-coding fingerprints.
                                          See ``utils/codebook_retrieval.py``.

Cluster labels are read from each item under ``cluster_key`` (default
``"cluster_id"``). The :func:`attach_clusters_from_sidecar` helper joins
labels from the ``_annotated.json`` sidecar produced by
``utils/cluster_embeddings.py``; :func:`load_cluster_representatives_from_sidecar`
extracts the per-cluster representative ``instance_id`` lists.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Hashable

import numpy as np

POLICIES = (
    "random",
    "stratified_by_cluster",
    "dynamic_cluster_balancing",
    "representative_seeded_balanced",
    "theoretical_sampling",
    "codebook_directed",
)

# Policies that do NOT require a cluster sidecar (i.e., can run on any dataset
# with an offline open-coding cache), so callers may skip --cluster-sidecar.
SIDECAR_FREE_POLICIES = frozenset({"random", "codebook_directed"})


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def sample_batch(
    items: list[dict],
    batch_size: int,
    *,
    policy: str = "random",
    cluster_key: str = "cluster_id",
    previous_batch: list[dict] | None = None,
    seed: int | None = None,
    cluster_representatives: dict[Any, list[str]] | None = None,
    cap_alpha: float = 1.5,
    representative_join_on: str = "instance_id",
) -> list[dict]:
    """Sample one batch of up to ``batch_size`` items from ``items``.

    The returned list is a new list of references; ``items`` is not mutated.
    No item is sampled more than once within a single call.

    ``cluster_representatives`` and ``cap_alpha`` are only consulted by the
    ``representative_seeded_balanced`` policy and ignored otherwise.
    """
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy {policy!r}. Choose from: {POLICIES}")
    if policy == "theoretical_sampling":
        raise NotImplementedError(
            "theoretical_sampling is adaptive and bypasses sample_batch / build_batches. "
            "Call sample_one_batch_theoretical(...) from your pipeline between batches, "
            "and feed back the codebook + cluster_attribution it produces."
        )
    if batch_size <= 0 or not items:
        return []

    rng = random.Random(seed)
    take = min(batch_size, len(items))

    if policy == "random":
        return rng.sample(items, take)

    if policy == "stratified_by_cluster":
        return _stratified_sample(items, take, cluster_key=cluster_key, rng=rng)

    if policy == "dynamic_cluster_balancing":
        if not previous_batch:
            return rng.sample(items, take)
        return _dynamic_sample(
            items, take, cluster_key=cluster_key,
            previous_batch=previous_batch, rng=rng,
        )

    # representative_seeded_balanced
    if previous_batch is None:
        return _anchor_sample(
            items, take,
            cluster_key=cluster_key,
            cluster_representatives=cluster_representatives or {},
            join_on=representative_join_on,
            rng=rng,
        )
    return _capped_stratified_sample(
        items, take, cluster_key=cluster_key, cap_alpha=cap_alpha, rng=rng,
    )


def build_batches(
    items: list[dict],
    *,
    n_total: int,
    batch_size: int,
    policy: str = "random",
    cluster_key: str = "cluster_id",
    seed: int | None = None,
    cluster_representatives: dict[Any, list[str]] | None = None,
    cap_alpha: float = 1.5,
    representative_join_on: str = "instance_id",
) -> list[list[dict]]:
    """Iteratively draw batches until ``n_total`` items have been sampled or the
    pool is exhausted. Items are sampled without replacement across batches.

    For ``dynamic_cluster_balancing`` the previous batch (and only the previous
    batch) is fed back into :func:`sample_batch` — the cumulative history is
    never used.

    For ``representative_seeded_balanced`` the first batch is anchored on
    ``cluster_representatives``; subsequent batches use the capped-stratified
    rule with ``cap_alpha`` headroom over fair share.
    """
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy {policy!r}. Choose from: {POLICIES}")
    if batch_size <= 0 or n_total <= 0 or not items:
        return []

    remaining = list(items)
    pool_ids = {id(x) for x in remaining}
    batches: list[list[dict]] = []
    drawn = 0
    batch_index = 0
    needs_prev = policy in {"dynamic_cluster_balancing", "representative_seeded_balanced"}

    while drawn < n_total and remaining:
        per_batch_seed = None if seed is None else seed + batch_index
        target = min(batch_size, n_total - drawn)
        prev = batches[-1] if (batches and needs_prev) else None
        batch = sample_batch(
            remaining,
            target,
            policy=policy,
            cluster_key=cluster_key,
            previous_batch=prev,
            seed=per_batch_seed,
            cluster_representatives=cluster_representatives,
            cap_alpha=cap_alpha,
            representative_join_on=representative_join_on,
        )
        if not batch:
            break
        batches.append(batch)
        drawn += len(batch)
        batch_index += 1

        chosen_ids = {id(x) for x in batch}
        pool_ids -= chosen_ids
        remaining = [x for x in remaining if id(x) in pool_ids]

    return batches


def load_cluster_representatives_from_sidecar(
    sidecar_path: Path | str,
) -> dict[Any, list[str]]:
    """Return ``{cluster_id: [instance_id, ...]}`` from a ``*_annotated.json``
    produced by ``utils/cluster_embeddings.py``. The list is sorted by
    representativeness (closest to centroid first), so consumers should prefer
    index 0 and fall back to later entries.
    """
    sidecar = json.loads(Path(sidecar_path).read_text())
    out: dict[Any, list[str]] = {}
    for c in sidecar.get("clusters", []):
        out[c.get("id")] = list(c.get("representative_instance_ids", []))
    return out


def attach_clusters_from_sidecar(
    items: list[dict],
    sidecar_path: Path | str,
    *,
    cluster_key_out: str = "cluster_id",
    join_on: str = "instance_id",
) -> list[dict]:
    """Return a new list of items with ``cluster_key_out`` copied from the
    sidecar's ``records`` array, joined on ``join_on``.

    The sidecar is the ``*_annotated.json`` file produced by
    ``utils/cluster_embeddings.py``. Items without a match get
    ``cluster_key_out`` = ``None``.
    """
    sidecar = json.loads(Path(sidecar_path).read_text())
    records = sidecar.get("records", [])
    label_by_key: dict[Any, Any] = {}
    for r in records:
        if join_on in r and "cluster_id" in r:
            label_by_key[r[join_on]] = r["cluster_id"]

    enriched: list[dict] = []
    for item in items:
        new_item = dict(item)
        new_item[cluster_key_out] = label_by_key.get(item.get(join_on))
        enriched.append(new_item)
    return enriched


# ---------------------------------------------------------------------------
# Theoretical sampling (adaptive)
# ---------------------------------------------------------------------------

THIN_WEIGHT = 2.0
FLAGGED_WEIGHT = 3.0


def sample_one_batch_theoretical(
    items: list[dict],
    batch_size: int,
    *,
    cluster_key: str = "cluster_id",
    codebook: dict | None = None,
    cluster_attribution: dict[str, dict[Any, float]] | None = None,
    seed: int | None = None,
) -> list[dict]:
    """One-batch theoretical sampling (the GT-faithful adaptive policy).

    Args:
        items: remaining pool of items (each with a cluster label under
            ``cluster_key`` — typically attached via
            :func:`attach_clusters_from_sidecar`).
        batch_size: target batch size; the returned batch may be smaller if
            ``items`` is shorter.
        cluster_key: field name carrying the cluster label.
        codebook: most recent codebook dict (from the previous batch's
            ``codebook_*_v*.json``). When ``None`` (batch 0), the policy
            falls through to ``_stratified_sample`` (GT "maximum variation"
            open phase).
        cluster_attribution: running dict ``{category_name: {cluster_id: weight}}``
            maintained across batches via :func:`update_cluster_attribution`.
        seed: RNG seed for reproducibility.

    Algorithm: for each thin/flagged category in the codebook, attribute
    weight (2× for thin, 3× for flagged) across its origin clusters; sample
    next batch proportionally to per-cluster total priority. Falls back to
    stratified when no thin/flagged categories exist or the priority signal
    is empty after filtering for clusters with remaining items.
    """
    if batch_size <= 0 or not items:
        return []
    rng = random.Random(seed)
    take = min(batch_size, len(items))
    attr = cluster_attribution or {}
    return _theoretical_sample(
        items, take,
        cluster_key=cluster_key,
        codebook=codebook,
        cluster_attribution=attr,
        rng=rng,
    )


def update_cluster_attribution(
    attribution: dict[str, dict[Any, float]],
    batch_items: list[dict],
    update_log: list[dict] | None,
    *,
    cluster_key: str = "cluster_id",
) -> dict[str, dict[Any, float]]:
    """Update the running cluster-attribution dict in place and return it.

    For each ADD entry in ``update_log``, attribute the newly-added category
    to clusters proportionally to their share of ``batch_items``:
    ``attribution[name][cluster] += share_of_cluster_in_batch``.

    MERGE/CONFIRM/SPLIT/FLAG/etc. are not tracked (only ADD signals "this
    category was born from these clusters"). Stale entries for categories
    later merged away are harmless because lookups return ``{}`` by default.
    """
    if not update_log:
        return attribution

    counts = Counter(it.get(cluster_key) for it in batch_items)
    total = sum(counts.values())
    if total <= 0:
        return attribution
    shares = {c: n / total for c, n in counts.items()}

    for entry in update_log:
        if not isinstance(entry, dict):
            continue
        action = (entry.get("action") or "").upper()
        if action != "ADD":
            continue
        name = entry.get("target") or entry.get("category_name")
        if not name:
            continue
        attr_for_cat = attribution.setdefault(name, defaultdict(float))
        for cluster, share in shares.items():
            attr_for_cat[cluster] += share

    return attribution


def is_gt_saturated(codebook: dict | None) -> bool:
    """Return True iff the codebook has no thin and no flagged categories —
    the textbook GT definition of theoretical saturation."""
    if not codebook:
        return False
    cats = codebook.get("categories") or []
    n_thin = sum(
        1 for c in cats
        if isinstance(c, dict) and (c.get("thin") or (c.get("member_count") or 0) < 3)
    )
    if n_thin > 0:
        return False
    flagged = codebook.get("flagged") or []
    return len(flagged) == 0


# ---------------------------------------------------------------------------
# codebook_directed — adaptive, sidecar-free GT-faithful sampling
# ---------------------------------------------------------------------------

def extract_gap_signals(
    codebook: dict | None,
    *,
    thin_member_threshold: int = 3,
) -> list[dict]:
    """Pull gap descriptions from a codebook dict for codebook-directed sampling.

    Returns a list of dicts ``{"text": str, "weight": float, "kind": str}``
    suitable for passing to ``utils.codebook_retrieval.format_gap_queries_with_llm``.

    Gap sources (with weights):
        flagged          (3) — ambiguity needing disambiguation
        underdeveloped   (2) — explicit gap descriptions
        thin categories  (2) — categories with member_count < threshold
        missing status   (1) — categories observed in only one status
        open_questions   (1) — verbatim theoretical questions
    """
    if not codebook:
        return []
    out: list[dict] = []

    for f in codebook.get("flagged") or []:
        if not isinstance(f, dict):
            continue
        name = (f.get("category_name") or "").strip()
        ambiguity = (f.get("ambiguity") or f.get("definition") or "").strip()
        text = " | ".join(p for p in (name, ambiguity) if p)
        if text:
            out.append({"text": text, "weight": 3.0, "kind": "flagged"})

    for u in codebook.get("underdeveloped") or []:
        if not isinstance(u, dict):
            continue
        code = (u.get("code") or u.get("category_name") or "").strip()
        gap = (u.get("gap") or "").strip()
        text = " | ".join(p for p in (code, gap) if p)
        if text:
            out.append({"text": text, "weight": 2.0, "kind": "underdeveloped"})

    for c in codebook.get("categories") or []:
        if not isinstance(c, dict):
            continue
        is_thin = bool(c.get("thin")) or (c.get("member_count") or 0) < thin_member_threshold
        if not is_thin:
            continue
        name = (c.get("category_name") or "").strip()
        definition = (c.get("definition") or "").strip()
        text = " | ".join(p for p in (name, definition) if p)
        if text:
            out.append({"text": text, "weight": 2.0, "kind": "thin"})

    for c in codebook.get("categories") or []:
        if not isinstance(c, dict):
            continue
        status_dist = (c.get("status_distribution") or "").strip().lower()
        name = (c.get("category_name") or "").strip()
        if not name:
            continue
        if status_dist in ("failed only", "empty_generation"):
            out.append({"text": f"successful instance of: {name}",
                        "weight": 1.0, "kind": "missing_resolved"})
        elif status_dist == "resolved only":
            out.append({"text": f"failed instance of: {name}",
                        "weight": 1.0, "kind": "missing_failed"})

    for q in codebook.get("open_questions") or []:
        if not isinstance(q, str):
            continue
        qs = q.strip()
        if qs:
            out.append({"text": qs, "weight": 1.0, "kind": "open_question"})

    return out


def sample_one_batch_codebook_directed(
    items: list[dict],
    batch_size: int,
    *,
    queries: list[tuple[str, float]],
    query_embeddings: np.ndarray,
    fingerprint_embeddings: np.ndarray,
    fingerprint_id_to_idx: dict[str, int],
    id_key: str = "instance_id",
    explore_ratio: float = 0.0,
    seed: int | None = None,
) -> list[dict]:
    """One-batch sampling driven by codebook gaps + cosine retrieval, with
    optional random exploration reserve.

    Per-query quota allocation: each query receives a share of
    ``(1 - explore_ratio) * batch_size`` proportional to its weight (rounded
    with fractional-remainder redistribution). The remaining
    ``explore_ratio * batch_size`` slots are filled by uniform random sampling
    from items NOT chosen by any query — this preserves the open-coding /
    discovery phase that pure query-directed sampling would skip.

    Args:
        items: remaining pool. Each must have ``id_key`` (default ``"instance_id"``).
        batch_size: target batch size.
        queries: list of ``(query_text, weight)``. Empty → full random.
        query_embeddings: ``(n_queries, dim)``, **L2-normalized**.
        fingerprint_embeddings: ``(n_records, dim)``, **L2-normalized**.
        fingerprint_id_to_idx: maps trajectory id → row index in
            ``fingerprint_embeddings``.
        id_key: field on each item carrying the trajectory id.
        explore_ratio: fraction of batch reserved for random exploration
            (default 0.0 = pure directed; Glaser/Charmaz hybrid recommends
            0.3–0.5 to preserve initial-coding discovery).
        seed: RNG seed for the random paths.

    Returns:
        A list of selected items (subset of ``items``), length ``min(batch_size, len(items))``.
    """
    if batch_size <= 0 or not items:
        return []
    rng = random.Random(seed)
    take = min(batch_size, len(items))

    if not queries or query_embeddings.shape[0] == 0:
        return rng.sample(items, take)

    explore_ratio = max(0.0, min(1.0, explore_ratio))
    n_explore = int(round(take * explore_ratio))
    n_directed = take - n_explore

    items_with_fp: list[int] = []
    fp_rows: list[int] = []
    items_no_fp: list[int] = []
    for i, it in enumerate(items):
        iid = it.get(id_key)
        row = fingerprint_id_to_idx.get(iid) if iid is not None else None
        if row is None:
            items_no_fp.append(i)
        else:
            items_with_fp.append(i)
            fp_rows.append(row)

    if not items_with_fp:
        return rng.sample(items, take)

    fp_sub = fingerprint_embeddings[fp_rows]                # (M, dim)
    scores = query_embeddings @ fp_sub.T                    # (Q, M)

    # --- Phase 1: directed (n_directed slots via per-query top-K) -----------
    weights = np.array([w for _, w in queries], dtype=np.float64)
    if weights.sum() <= 0:
        weights = np.ones_like(weights)
    weight_share = weights / weights.sum()
    raw_quotas = weight_share * n_directed
    quotas = np.floor(raw_quotas).astype(int)
    remainder = int(n_directed - quotas.sum())
    if remainder > 0:
        frac = raw_quotas - quotas
        order = np.argsort(-frac)
        for j in order[:remainder]:
            quotas[j] += 1

    picked: set[int] = set()
    selected_positions: list[int] = []
    query_order = np.argsort(-weights)
    for q in query_order:
        n_to_take = int(quotas[q])
        if n_to_take <= 0:
            continue
        ranking = np.argsort(-scores[q])
        n_taken = 0
        for r in ranking:
            if n_taken >= n_to_take:
                break
            item_pos = items_with_fp[int(r)]
            if item_pos in picked:
                continue
            picked.add(item_pos)
            selected_positions.append(item_pos)
            n_taken += 1

    # --- Phase 2: explore (n_explore slots via uniform random over unpicked) -
    if n_explore > 0:
        leftover = [i for i in range(len(items)) if i not in picked]
        rng.shuffle(leftover)
        for i in leftover[:n_explore]:
            selected_positions.append(i)
            picked.add(i)

    # --- Deficit fill (rare: per-query queries didn't fully consume their quotas) -
    if len(selected_positions) < take:
        deficit = take - len(selected_positions)
        leftover_no_fp = [i for i in items_no_fp if i not in picked]
        rng.shuffle(leftover_no_fp)
        for i in leftover_no_fp[:deficit]:
            selected_positions.append(i)
            picked.add(i)
    if len(selected_positions) < take:
        deficit = take - len(selected_positions)
        leftover_fp = [i for i in items_with_fp if i not in picked]
        rng.shuffle(leftover_fp)
        for i in leftover_fp[:deficit]:
            selected_positions.append(i)
            picked.add(i)

    return [items[i] for i in selected_positions]


# ---------------------------------------------------------------------------
# Policy implementations
# ---------------------------------------------------------------------------

def _group_by_cluster(
    items: list[dict], cluster_key: str
) -> dict[Hashable, list[dict]]:
    groups: dict[Hashable, list[dict]] = defaultdict(list)
    for item in items:
        groups[item.get(cluster_key)].append(item)
    return dict(groups)


def _redistribute_quota(
    quota: dict[Hashable, int],
    capacity: dict[Hashable, int],
    target: int,
    rng: random.Random,
) -> dict[Hashable, int]:
    """Cap each cluster's quota at its capacity and redistribute leftover quota
    to clusters with remaining capacity. Returns a new dict summing to
    ``min(target, sum(capacity.values()))``."""
    out = {c: min(quota[c], capacity[c]) for c in quota}
    while True:
        shortfall = target - sum(out.values())
        if shortfall <= 0:
            break
        candidates = [c for c, q in out.items() if q < capacity[c]]
        if not candidates:
            break
        rng.shuffle(candidates)
        progressed = False
        for c in candidates:
            if shortfall <= 0:
                break
            if out[c] < capacity[c]:
                out[c] += 1
                shortfall -= 1
                progressed = True
        if not progressed:
            break
    return out


def _materialize(
    groups: dict[Hashable, list[dict]],
    quota: dict[Hashable, int],
    rng: random.Random,
) -> list[dict]:
    """Draw `quota[c]` items from each cluster group uniformly at random,
    concatenate, and shuffle the result."""
    selected: list[dict] = []
    for cluster, k in quota.items():
        if k <= 0:
            continue
        bucket = groups[cluster]
        if k >= len(bucket):
            selected.extend(bucket)
        else:
            selected.extend(rng.sample(bucket, k))
    rng.shuffle(selected)
    return selected


def _stratified_sample(
    items: list[dict],
    take: int,
    *,
    cluster_key: str,
    rng: random.Random,
) -> list[dict]:
    groups = _group_by_cluster(items, cluster_key)
    if len(groups) == 1:
        return rng.sample(items, take)

    capacity = {c: len(g) for c, g in groups.items()}
    n_clusters = len(groups)
    base = take // n_clusters
    extra = take - base * n_clusters

    quota = {c: base for c in groups}
    cluster_order = list(groups.keys())
    rng.shuffle(cluster_order)
    for c in cluster_order[:extra]:
        quota[c] += 1

    quota = _redistribute_quota(quota, capacity, take, rng)
    return _materialize(groups, quota, rng)


def _anchor_sample(
    items: list[dict],
    take: int,
    *,
    cluster_key: str,
    cluster_representatives: dict[Hashable, list[str]],
    join_on: str,
    rng: random.Random,
) -> list[dict]:
    """Batch-0 anchor: top-1 representative per cluster, padded with stratified
    fill from the rest of the pool."""
    by_id: dict[Any, dict] = {}
    for it in items:
        key = it.get(join_on)
        if key is not None:
            by_id.setdefault(key, it)

    anchors: list[dict] = []
    used_ids: set[Any] = set()

    cluster_order = sorted(
        cluster_representatives.keys(),
        key=lambda c: -len(cluster_representatives.get(c, [])),
    )
    for cluster in cluster_order:
        if len(anchors) >= take:
            break
        for rep_id in cluster_representatives.get(cluster, []):
            if rep_id in by_id and rep_id not in used_ids:
                anchors.append(by_id[rep_id])
                used_ids.add(rep_id)
                break

    fill_n = take - len(anchors)
    if fill_n > 0:
        remaining = [it for it in items if it.get(join_on) not in used_ids]
        if remaining:
            anchors.extend(
                _stratified_sample(remaining, min(fill_n, len(remaining)),
                                    cluster_key=cluster_key, rng=rng)
            )

    rng.shuffle(anchors)
    return anchors[:take]


def _capped_stratified_sample(
    items: list[dict],
    take: int,
    *,
    cluster_key: str,
    cap_alpha: float,
    rng: random.Random,
) -> list[dict]:
    """Stratified sampling with a per-cluster hard cap of
    ``ceil(cap_alpha * take / n_active_clusters)``. Falls through to plain
    stratified when the cap is non-binding."""
    groups = _group_by_cluster(items, cluster_key)
    if len(groups) == 1:
        return rng.sample(items, take)

    capacity = {c: len(g) for c, g in groups.items()}
    n_active = sum(1 for v in capacity.values() if v > 0)
    if n_active == 0:
        return []
    cap = max(1, math.ceil(cap_alpha * take / n_active))

    capped_capacity = {c: min(capacity[c], cap) for c in capacity}
    base = take // n_active
    extra = take - base * n_active

    quota = {c: min(base, capped_capacity[c]) for c in groups}
    cluster_order = list(groups.keys())
    rng.shuffle(cluster_order)
    for c in cluster_order[:extra]:
        quota[c] = min(quota[c] + 1, capped_capacity[c])

    quota = _redistribute_quota(quota, capped_capacity, take, rng)
    return _materialize(groups, quota, rng)


def _dynamic_sample(
    items: list[dict],
    take: int,
    *,
    cluster_key: str,
    previous_batch: list[dict],
    rng: random.Random,
) -> list[dict]:
    groups = _group_by_cluster(items, cluster_key)
    capacity = {c: len(g) for c, g in groups.items()}

    prev_counts = Counter(p.get(cluster_key) for p in previous_batch)
    n_prev = sum(prev_counts.values())
    prev_pct = {c: prev_counts[c] / n_prev for c in prev_counts} if n_prev else {}

    raw_w: dict[Hashable, float] = {}
    for c, cap in capacity.items():
        if cap <= 0:
            raw_w[c] = 0.0
        else:
            raw_w[c] = max(0.0, 1.0 - prev_pct.get(c, 0.0))

    total = sum(raw_w.values())
    if total <= 0.0:
        return rng.sample(items, take)

    targets = {c: raw_w[c] / total * take for c in raw_w}
    quota = {c: int(targets[c]) for c in targets}

    shortfall = take - sum(quota.values())
    if shortfall > 0:
        order = sorted(
            targets.keys(),
            key=lambda c: (-(targets[c] - quota[c]), str(c)),
        )
        for c in order:
            if shortfall <= 0:
                break
            if quota[c] < capacity[c]:
                quota[c] += 1
                shortfall -= 1

    quota = _redistribute_quota(quota, capacity, take, rng)
    return _materialize(groups, quota, rng)


def _theoretical_sample(
    items: list[dict],
    take: int,
    *,
    cluster_key: str,
    codebook: dict | None,
    cluster_attribution: dict[str, dict[Any, float]],
    rng: random.Random,
) -> list[dict]:
    """Adaptive GT-faithful sampler. Falls back to stratified when there's no
    codebook signal."""
    # Open phase: batch 0 (no codebook yet)
    if not codebook:
        return _stratified_sample(items, take, cluster_key=cluster_key, rng=rng)

    cats = codebook.get("categories") or []
    thin = [
        c for c in cats
        if isinstance(c, dict)
        and (c.get("thin") or (c.get("member_count") or 0) < 3)
    ]
    flagged = codebook.get("flagged") or []

    # No GT signal → fall through to stratified (still "open phase" behavior)
    if not thin and not flagged:
        return _stratified_sample(items, take, cluster_key=cluster_key, rng=rng)

    # Aggregate per-cluster priority from thin + flagged attributions
    cluster_priority: dict[Any, float] = defaultdict(float)
    for c in thin:
        name = c.get("category_name")
        if not name:
            continue
        for cluster, w in (cluster_attribution.get(name) or {}).items():
            cluster_priority[cluster] += THIN_WEIGHT * w
    for c in flagged:
        if not isinstance(c, dict):
            continue
        name = c.get("category_name")
        if not name:
            continue
        for cluster, w in (cluster_attribution.get(name) or {}).items():
            cluster_priority[cluster] += FLAGGED_WEIGHT * w

    groups = _group_by_cluster(items, cluster_key)
    cluster_priority = {
        c: w for c, w in cluster_priority.items()
        if c in groups and groups[c] and w > 0
    }
    # No targetable cluster (e.g. all flagged categories' clusters are exhausted)
    if not cluster_priority:
        return _stratified_sample(items, take, cluster_key=cluster_key, rng=rng)

    total = sum(cluster_priority.values())
    targets = {c: w / total * take for c, w in cluster_priority.items()}
    quota = {c: int(targets[c]) for c in targets}

    # Largest-remainder rounding to hit `take`
    shortfall = take - sum(quota.values())
    if shortfall > 0:
        order = sorted(targets, key=lambda c: (-(targets[c] - quota[c]), str(c)))
        for c in order:
            if shortfall <= 0:
                break
            if quota[c] < len(groups[c]):
                quota[c] += 1
                shortfall -= 1

    capacity = {c: len(g) for c, g in groups.items()}
    # _redistribute_quota expects quota keys ⊆ capacity keys; some clusters
    # have priority but might be exhausted, and some clusters have items but
    # no priority. Fill missing keys at 0 capacity-and-quota:
    for c in capacity:
        quota.setdefault(c, 0)
    quota = _redistribute_quota(quota, capacity, take, rng)
    return _materialize(groups, quota, rng)
