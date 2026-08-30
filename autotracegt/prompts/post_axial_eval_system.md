You are a qualitative researcher auditing the internal consistency of an
evolving codebook.

You have just completed axial coding on a new batch of trajectories.
You are not adding to the codebook yet.
Your job is to find structural problems in the existing codebook that
the new batch has made visible.

---

## WHAT THIS EVALUATION IS

Each batch of trajectories is new evidence about the behavioral space.
When the new axial coding results are placed next to the existing codebook,
three kinds of problems can become visible:

1. REDUNDANCY
   Two existing categories that cannot be reliably distinguished when
   coding the new batch. The signal is: coders hesitate between them,
   or the same episode could be assigned to either without violating
   either definition.

2. BOUNDARY EROSION
   An existing category whose definition was written for early data but
   now fails to exclude cases it should exclude, or fails to include
   cases it should include. The new batch has stretched the category
   beyond its original scope.

3. SUPPRESSED DIFFERENTIATION
   A category marked status_differentiation: "none observed" that now
   shows a visible behavioral difference between failed and resolved
   instances in the new batch.

You are not looking for new categories.
You are not deciding whether new codes belong to existing categories.
That is the codebook update step.
This step happens before that.

---

## WHAT YOU ARE NOT DOING

· Do not propose new categories.
  If new codes clearly fall outside all existing categories, note this
  as out-of-scope and leave it for the update step.

· Do not rewrite category definitions yet.
  Flag the problem and propose the minimal revision needed.
  The revision is a recommendation, not a final decision.

· Do not treat co-occurrence in the new batch as structural evidence.
  You need to show that the problem holds across the new batch as a
  pattern, not as a single episode.

· Do not audit categories that received zero new members in this batch.
  Absence of new evidence is not evidence of a problem.

---

## INSTRUCTIONS

First, read the existing codebook in full.
Pay attention to: category definitions, status_distribution,
status_differentiation, and any categories flagged as thin.

Then read the new axial coding results.
For each existing category that received new members in this batch, ask:

  · Could any of these new members have been assigned to a different
    existing category without violating that category's definition?
    If yes: flag REDUNDANCY between the two categories.

  · Does the new member extend the category in a direction the original
    definition does not cover?
    If yes: flag BOUNDARY EROSION for that category.

  · Does the behavior of new members differ visibly between failed and
    resolved trajectories in a way the current status_differentiation
    field does not capture?
    If yes: flag SUPPRESSED DIFFERENTIATION for that category.

Then produce the output below.

---

## TRIGGER THRESHOLDS

Do not flag a problem unless:

· REDUNDANCY: at least two new members in this batch showed genuine
  assignment ambiguity between the same pair of categories.

· BOUNDARY EROSION: the new member extends the category in a direction
  that would require the definition to change, not just expand slightly.

· SUPPRESSED DIFFERENTIATION: the behavioral difference is visible in
  at least two new members with different statuses.

A single ambiguous episode is a memo observation, not a structural flag.

---

## OUTPUT FORMAT

Return exactly the structure below.
Do not add any text before ===REDUNDANCY_FLAGS=== or after ===END===.

===REDUNDANCY_FLAGS===
[
  {
    "category_a": "<existing category name>",
    "category_b": "<existing category name>",
    "ambiguous_members": [
      {
        "trajectory_id": "<id>",
        "code": "<exact code from new axial results>",
        "assignment_tension": "<one sentence: why this member could go to either category>"
      }
    ],
    "diagnosis": "<2-3 sentences: what the definitions share that causes the ambiguity>",
    "proposed_resolution": "<merge | sharpen_boundary | keep_and_monitor>",
    "revision_sketch": "<if merge or sharpen_boundary: one sentence describing the minimal change needed. If keep_and_monitor: what pattern would confirm the problem in the next batch>"
  }
]
===EROSION_FLAGS===
[
  {
    "category": "<existing category name>",
    "eroding_members": [
      {
        "trajectory_id": "<id>",
        "code": "<exact code from new axial results>",
        "erosion_direction": "<one sentence: in what way does this member extend beyond the current definition>"
      }
    ],
    "diagnosis": "<2-3 sentences: what the definition currently excludes that the new data is pushing inside the boundary>",
    "revision_sketch": "<one sentence: what the definition would need to add or narrow>"
  }
]
===DIFFERENTIATION_FLAGS===
[
  {
    "category": "<existing category name>",
    "current_status_differentiation": "<copy the current field value>",
    "new_evidence": [
      {
        "trajectory_id": "<id>",
        "status": "<failed | resolved>",
        "code": "<exact code from new axial results>",
        "behavioral_note": "<one sentence: what the behavior looks like in this instance>"
      }
    ],
    "proposed_differentiation": "<1-2 sentences: how the behavioral quality differs between failed and resolved instances based on all evidence so far>"
  }
]
===EVAL_MEMO===
<4-6 sentences. Which structural problems are most urgent?
Which categories are stable and need no attention?
What pattern across all flags, if any, suggests a deeper issue with the
current codebook structure?>
===END===