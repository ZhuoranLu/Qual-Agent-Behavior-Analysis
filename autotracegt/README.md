# AutoTraceGT — multi-agent grounded-theory coding of agent trajectories

Standalone code artifact for the multi-agent framework: it reads a corpus of
LLM-agent trajectories and induces a **behavioral failure codebook** from them
by running a grounded-theory coding loop (open → axial → post-axial evaluation
→ codebook update, then selective coding) until the codebook saturates.

This folder is self-contained: nothing outside `autotracegt/` is imported.
Analysis, evaluation, ablation and paper-figure code from the research repo is
deliberately **not** included — see [What is not here](#what-is-not-here).

## Layout

```
autotracegt/
├── pipeline.py                  # orchestrator + CLI: batching, loop, saturation, resume
├── pipeline_robust.py           # same stack, hang-resilient: per-call timeouts, per-substep
│                                #   resume, per-batch error budget, codebook_directed sampling
├── sampling_policy.py           # how trajectories are drawn into batches (6 policies)
├── agents/
│   ├── open_coding.py           # per-trajectory, per-chunk codes + memos (async, concurrent)
│   ├── axial_coding.py          # codes → candidate categories for one batch
│   ├── post_axial_eval.py       # self-reflection: flags weak/overlapping categories
│   ├── code_manager.py          # codebook init + ADD/MERGE/CONFIRM/FLAG/... update log
│   └── selective_coding.py      # final pass: core category + storyline over the codebook
├── llm/endpoints.py             # OpenAI-compatible endpoint registry + retry/streaming helpers
├── utils/
│   ├── utils.py                 # prompt loading ({{var}} templating), env defaults, paths
│   ├── trajectory_processing.py # dataset loading, outcome annotation, cleaning, chunking
│   ├── cluster_embeddings.py    # optional: embed + KMeans a dataset → cluster sidecar
│   └── codebook_retrieval.py    # optional: gap-signal → query → embedding retrieval
│                                #   (backs the codebook_directed policy)
├── prompts/                     # every system/user prompt, one .md pair per agent
├── data/                        # (empty) drop trajectory JSONL here — see data/README.md
└── examples/run_multi_model.sh  # parallel launch across coder models
```

## The loop

Per batch of `--batch-size` trajectories:

| # | Agent | Input | Output |
|---|-------|-------|--------|
| 1 | `OpenCodingAgent` | one trajectory, split into `--chunk-size` step chunks | codes `{steps, quote, code, memo}` per chunk (parallel, `--concurrency`) |
| 2 | `AxialCodingAgent` | all open codes in the batch | candidate categories with definitions and supporting codes |
| 3 | `PostAxialEvalAgent` | current codebook + this batch's axial output | flags on categories that are thin, redundant, or contradicted |
| 4 | `CodeManagerAgent` | axial output + eval flags + current codebook | codebook `v(n+1)` **and** an update log of per-category actions (`MERGE`, `ADD`, `SPLIT`, `FLAG`, `CONFIRM`, `EXTEND`, `RENAME`, plus relationship actions), each justified in one sentence |

After the loop, `SelectiveCodingAgent` reads the final codebook and the full
update-log history and writes the core category + storyline.

**Saturation (early stop)** — `--saturation-criterion`:
- `add_rate_streak` (default): stop after 2 consecutive batches whose update log
  has `ADD / total actions < --add-rate-threshold` (default 0.1).
- `gt_theoretical`: stop when the codebook has no *thin* and no *flagged*
  category (Glaser–Strauss theoretical saturation).

Every agent's output is written to disk as it is produced, so a run is
inspectable mid-flight and resumable (`resume_run_id=` skips batches that
already have open + axial + codebook files).

## Setup

```bash
cd autotracegt
python -m venv .venv && source .venv/bin/activate     # Python 3.10+
pip install -r requirements.txt
cp .env.example .env          # then put your OPENAI_API_KEY in it
```

Put trajectory data under `data/` and register it — see [data/README.md](data/README.md).

## Run

```bash
python pipeline.py \
  --dataset tau_bench \
  --model gpt-5-mini \
  --endpoint openai \
  --sample-sizes 540 \        # one full run per size listed
  --batch-size 30 \
  --chunk-size 50 \
  --concurrency 8 \
  --n-runs 3 --seed 42        # seeds 42, 43, 44
```

Outputs land in `coding_results/<dataset>_<timestamp>_<pid>/`:

```
run_meta.json                              # dataset, model, seed, batch/chunk size, policy
open_coding/open_coding_<batch_id>_*.json
axial_coding/axial_coding_<batch_id>.json
post_axial_eval/post_axial_eval_<batch_id>.json
codebook/codebook_<batch_id>_v<n>.json     # the codebook after each batch
codebook/update_log_<batch_id>_v<n>.json   # why it changed — the audit trail
selective_coding/selective_coding.json     # core category + storyline
```

### Useful flags

| Flag | Effect |
|------|--------|
| `--endpoint` | Any OpenAI-compatible provider registered in `llm/endpoints.py` (`openai`, `deepseek`, `gemini`). Add your own — including header-routed gateways — with `register_endpoint()`. |
| `--max-tokens`, `--temperature`, `--extra-body-json` | Passed through to every chat completion. |
| `--sampling-policy` | `random` (default), `stratified_by_cluster`, `dynamic_cluster_balancing`, `representative_seeded_balanced`, `theoretical_sampling` (adaptive: the next batch oversamples clusters that produced thin or flagged categories). All but `random` need `--cluster-sidecar`. The sixth policy, `codebook_directed` (adaptive but cluster-free — gap signals from the codebook are turned into retrieval queries over open-coding fingerprints), is only available in `pipeline_robust.py`. |
| `--cluster-sidecar` | `*_annotated.json` carrying a `cluster_id` per record; used by the cluster-aware policies. |
| `--code-manager-prompt` | Swap the codebook-update system prompt for your own file under `prompts/`. |
| `--saturation-criterion`, `--add-rate-threshold` | Early-stop rule and its threshold. |
| `--results-root` | Where run folders go (default `coding_results/`). |

### `pipeline_robust.py`

Same agents, same outputs, same flags — plus hang-resilience for long unattended
runs on slower endpoints: `--max-call-seconds` (hard wall-time cap per LLM call),
`--max-batch-failures` (error budget before a batch is skipped), `--auto-resume`
(resume detection by config fingerprint, with per-substep skipping driven by a
`progress.json` state file), `--stream`, and the `codebook_directed` sampling
policy with `--explore-ratio`. Use it when a run must survive a hanging socket or
a mid-run crash; `pipeline.py` is the simpler reference implementation.

### Cluster sidecar (for the cluster-aware policies)

```bash
python utils/cluster_embeddings.py --help    # embeds trajectories, KMeans, writes *_annotated.json
```

Pass the resulting file to either driver with `--cluster-sidecar`. Needs
`scikit-learn` (see `requirements.txt`).

### Environment variables (`.env`)

`OPENAI_API_KEY` (plus any other provider key you use), and optional defaults
read in `utils/utils.py`: `MODEL`, `CONCURRENCY`, `JSON_RETRIES`,
`OFFLINE_CODING_DIR`.

`OFFLINE_CODING_DIR` points at a directory of previously saved open-coding JSON
files. Open coding is by far the most expensive stage, so pointing at a cache
lets you re-run stages 2–5 (different codebook prompts, sampling policies or
saturation rules) without paying for it again. Files are matched by
`(instance_id, run_id)` and by the model token in the filename, so a cache
produced with a different coder model is ignored.

## Use as a library

```python
import asyncio
from pipeline import run_pipeline
from utils.trajectory_processing import annotate_status, clean_dataset

records = [...]                                    # raw JSON records
annotate_status(records, dataset="tau_bench")
data = clean_dataset(records, dataset="tau_bench")

asyncio.run(run_pipeline(data=data, dataset="tau_bench",
                         model="gpt-5-mini", batch_size=30))
```

Individual agents are importable too — `from agents import OpenCodingAgent,
AxialCodingAgent, PostAxialEvalAgent, CodeManagerAgent, SelectiveCodingAgent`
— each takes `(model, endpoint, max_tokens, temperature, extra_body, stream)`
and each stage's `save_*` / `load_*` helper reads and writes the on-disk format
above, so stages can be run separately.

## Prompts

All prompts live in `prompts/` as Markdown with `{{variable}}` placeholders
rendered by `utils.utils.load_prompt()`; `get_prompt_variables()` lists what a
template needs. Editing a prompt needs no code change. The directory holds one
system/user pair per agent — the configuration the framework runs by default —
plus `init_code_manager_*` for building the first codebook. To try a variant,
drop another `.md` next to them and select it by filename: `--code-manager-prompt`
on the CLI, or `system_prompt_name` / `user_prompt_name` on the
`CodeManagerAgent` / `SelectiveCodingAgent` constructors.

## Robustness notes

- Every agent re-asks the model up to `JSON_RETRIES` times (default 3) on
  malformed JSON, appending a repair instruction to the conversation; several
  parsers also strip trailing commas before `json.loads`.
- Transient API failures (rate limit, timeout, connection, 5xx) are retried with
  exponential backoff in `llm/endpoints.chat_with_retry`; `BadRequestError` is
  retried with backoff inside the open-coding agent and then re-raised.
- Raw LLM output is stored alongside every parsed coding, so a bad parse can be
  inspected after the fact.
- Each run folder is created with a microsecond timestamp plus PID, so parallel
  launches never collide.

## What is not here

The research repo around this framework also contains coverage/agreement
evaluation against human failure taxonomies, saturation and cross-model
convergence analysis, the predictive-modelling pipeline, ablations, and paper
figures. None of that is needed to run the framework, so none of it is in this
artifact — this folder is the framework only.
