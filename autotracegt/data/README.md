# Datasets

Trajectory data is **not** shipped with this artifact. Drop one JSONL file per
dataset in this directory and register it in `pipeline.py`'s `DATASETS` map.

## Expected record schema (raw, pre-cleaning)

One JSON object per line:

```jsonc
{
  "instance_id": "astropy__astropy-12907",   // stable id of the task
  "run_id": "run_1",                          // id of this rollout of the task
  "messages": [                               // OpenAI chat format
    {"role": "system",    "content": "<agent system prompt>"},
    {"role": "user",      "content": "<task description>"},
    {"role": "assistant", "content": "...", "tool_calls": [...]},
    {"role": "tool",      "content": "..."}
    // ... the rest of the rollout
  ],
  "tools": [ /* tool/function definitions available to the agent */ ],

  // Outcome — one of these, depending on which annotator the dataset uses
  // (see utils/trajectory_processing.py):
  "resolved": false,                          // nebius_swe_agent / tau_bench
  "test_result": {"report": {"resolved": false}},   // swe_gym
  "traj_data": {"success": false}             // browser / agentic sets (default)
}
```

`utils/trajectory_processing.clean_record()` normalises each record to:

| field         | meaning                                                        |
|---------------|----------------------------------------------------------------|
| `instance_id` | task id                                                        |
| `run_id`      | rollout id                                                     |
| `context`     | `{system_prompt, task_description, tools}` — `messages[0]`, `messages[1]`, `tools` |
| `trajectory`  | `messages[2:]` — the steps that get coded                      |
| `status`      | `resolved` / `success` → task succeeded; anything else → failure |

## Registering a new dataset

1. Put the file here, e.g. `data/my_agent_train_1000.jsonl`.
2. Add it to `DATASETS` in `pipeline.py`:
   ```python
   DATASETS = {..., "my_agent": "my_agent_train_1000.jsonl"}
   ```
3. Add the same key to `DATASETS` in `utils/trajectory_processing.py` (the
   value there is only documentation) and, if the outcome field differs from
   the four shapes above, add an `_annotate_*` function and wire it into
   `clean_record()` / `annotate_status()`.
4. Run `python pipeline.py --dataset my_agent ...`.
