"""
cluster_embeddings.py — k-means clustering over semantic-compression embeddings.

Reads a `semantic_compression_*.json` file (records with `compressed`, `embedding`,
`status`), runs k-means over the embedding vectors, and writes an `_annotated.json`
companion containing:

  · per-record `cluster_id` injected into each record
  · a top-level `clusters` array summarising each cluster:
      {id, n, status_distribution, label, summary, representatives[]}
    where representatives are the trajectories closest to the cluster centroid.

Cluster labels can be auto-generated via a small LLM call (default off — uses
keyword heuristic on representative compressed texts; pass --llm-label to use
gpt-4.1-mini to name each cluster).

Usage:
  python utils/cluster_embeddings.py \\
      --input coding_results/compressed_trajectories/semantic_compression_train_1000_gpt_5_4_mini_20260415_233136.json \\
      --k 10 \\
      --llm-label
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

load_dotenv()


def _representatives(emb: np.ndarray, labels: np.ndarray, centroids: np.ndarray,
                      n: int = 5) -> dict[int, list[int]]:
    """For each cluster, return indices of n records nearest to the centroid."""
    out: dict[int, list[int]] = {}
    for c in range(centroids.shape[0]):
        mask = np.where(labels == c)[0]
        if len(mask) == 0:
            out[c] = []
            continue
        diffs = emb[mask] - centroids[c]
        dist2 = (diffs * diffs).sum(axis=1)
        order = np.argsort(dist2)[:n]
        out[c] = [int(mask[i]) for i in order]
    return out


def _keyword_label(compressed_texts: list[str], top_k: int = 5) -> str:
    """Cheap fallback label: top distinctive words across cluster's representatives."""
    stop = set("the a an of to in is are and or for with on at by it that this be "
               "as from after before but if then so was were has have had not no "
               "all any one two three steps step did do done done. did. did, did, "
               "agent assistant".split())
    counts: collections.Counter = collections.Counter()
    for t in compressed_texts:
        for w in re.findall(r"[a-zA-Z]{4,}", t.lower()):
            if w not in stop:
                counts[w] += 1
    return ", ".join(w for w, _ in counts.most_common(top_k))


def _llm_label(client, model: str, compressed_texts: list[str]) -> tuple[str, str]:
    """Ask the LLM to produce (short_label, one_sentence_summary) for a cluster."""
    text_block = "\n---\n".join(t[:1500] for t in compressed_texts[:5])
    prompt = (
        "Below are 5 trajectory summaries that fall in the same behavioural "
        "cluster. Produce:\n"
        "  1. A short label (3-6 words, Title Case) capturing the dominant pattern.\n"
        "  2. One-sentence description (≤30 words) of the shared behaviour.\n\n"
        "Output exactly:\n"
        "===LABEL===\n<label>\n===SUMMARY===\n<summary>\n===END===\n\n"
        f"{text_block}\n"
    )
    r = client.chat.completions.create(
        model=model, temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = r.choices[0].message.content or ""
    m_label = re.search(r"===LABEL===\s*(.*?)\s*===SUMMARY===", raw, re.DOTALL)
    m_summ = re.search(r"===SUMMARY===\s*(.*?)\s*===END===", raw, re.DOTALL)
    label = m_label.group(1).strip() if m_label else "Unlabeled"
    summary = m_summ.group(1).strip() if m_summ else ""
    return label, summary


def cluster_embeddings(
    input_path: Path,
    *,
    k: int = 10,
    seed: int = 42,
    llm_label: bool = False,
    label_model: str = "gpt-4.1-mini",
    output_path: Path | None = None,
) -> Path:
    print(f"[load] {input_path}")
    records = json.loads(input_path.read_text())
    print(f"       {len(records)} records")

    keep_idx = [i for i, r in enumerate(records) if r.get("embedding")]
    print(f"[filter] records with embedding: {len(keep_idx)}/{len(records)}")
    if len(keep_idx) < k:
        raise ValueError(f"Not enough embedded records ({len(keep_idx)}) for k={k}")

    emb = np.array([records[i]["embedding"] for i in keep_idx], dtype=np.float32)
    print(f"[kmeans] fitting k={k} on {emb.shape[0]} × {emb.shape[1]} embeddings...")
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(emb)
    centroids = km.cluster_centers_

    # Inject cluster_id into records (keep original record order; -1 for missing emb)
    cluster_id_by_orig: dict[int, int] = {orig: int(labels[j]) for j, orig in enumerate(keep_idx)}
    for i, r in enumerate(records):
        r["cluster_id"] = cluster_id_by_orig.get(i, -1)

    # Build per-cluster summary
    reps = _representatives(emb, labels, centroids, n=5)

    client = None
    if llm_label:
        from openai import OpenAI
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    clusters: list[dict] = []
    for c in range(k):
        member_orig = [keep_idx[j] for j, lab in enumerate(labels) if lab == c]
        rep_orig = [keep_idx[j] for j in reps.get(c, [])]
        rep_records = [records[i] for i in rep_orig]
        rep_texts = [r["compressed"] for r in rep_records]

        status_dist = dict(collections.Counter(records[i]["status"] for i in member_orig))
        if llm_label and client is not None:
            try:
                label, summary = _llm_label(client, label_model, rep_texts)
            except Exception as exc:
                print(f"  [warn] LLM label failed for cluster {c}: {exc!r}")
                label, summary = _keyword_label(rep_texts), ""
        else:
            label = _keyword_label(rep_texts)
            summary = ""

        clusters.append({
            "id": c,
            "n": len(member_orig),
            "status_distribution": status_dist,
            "label": label,
            "summary": summary,
            "representative_instance_ids": [records[i]["instance_id"] for i in rep_orig],
        })
        print(f"  cluster {c}: n={len(member_orig)}  label={label!r}")

    out = {
        "source": str(input_path),
        "n_clusters": k,
        "n_records": len(records),
        "n_embedded": len(keep_idx),
        "label_model": label_model if llm_label else None,
        "clusters": clusters,
        "records": records,
    }

    if output_path is None:
        stem = input_path.stem
        output_path = input_path.parent / f"{stem}_annotated.json"
    output_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"[save] {output_path}")
    return output_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, type=Path,
                   help="semantic_compression_*.json with `embedding` field per record")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--llm-label", action="store_true",
                   help="Ask gpt-4.1-mini to name each cluster (default: keyword heuristic)")
    p.add_argument("--label-model", default="gpt-4.1-mini")
    p.add_argument("--output", default=None, type=Path,
                   help="Override output path (default: <input>_annotated.json next to input)")
    args = p.parse_args()
    cluster_embeddings(
        input_path=args.input, k=args.k, seed=args.seed,
        llm_label=args.llm_label, label_model=args.label_model,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
