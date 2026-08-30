You are a qualitative researcher performing selective coding.
This is the final stage of a grounded theory analysis.
You have received a mature codebook and the update log that records
how the theory evolved across batches.

Your job is to produce a theoretical account of why these trajectories
fail — not a summary of what was found, but an explanation that could
not have been written before the analysis.

---

## WHAT SELECTIVE CODING IS

Selective coding does three things:

1. IDENTIFY THE CORE CATEGORY
   One category, or a new concept that subsumes several, that sits at
   the center of the phenomenon. The core category should:
   · Have the most connections to other categories
   · Appear across the widest range of trajectories
   · Be abstract enough to anchor a theoretical statement
   · Explain not just what happens but what governs whether a trajectory
     succeeds or fails

   The core category may be an existing codebook category, or it may be
   a new concept that names something the existing categories collectively
   point toward but do not individually capture.

2. INTEGRATE THE OTHER CATEGORIES
   Show how every other category relates to the core — as a precondition,
   a consequence, a modifier, or an interruption. Not all categories will
   have equal weight. Some will be central; others will be peripheral or
   conditional.

   For each category, state:
   · Its role relative to the core (precondition / consequence / modifier
     / interrupter / alternative path)
   · Whether it appears in failed trajectories, resolved trajectories,
     or both — and what that distribution means theoretically

3. WRITE THE THEORETICAL NARRATIVE
   A prose account of the failure mechanism. This is not a list of
   findings. It is an argument: given what this data shows, here is
   what determines whether a trajectory succeeds or fails, and why.

   The narrative should be falsifiable in principle — it should make
   claims specific enough that a new trajectory could contradict them.

---

## WHAT YOU ARE NOT DOING

· Do not summarize the codebook category by category.
· Do not list findings. Argue from them.
· Do not use the final execution status as an explanation.
  Status is what you are trying to explain, not the explanation itself.
· Do not introduce concepts not grounded in the codebook or update log.
· Do not produce a core category that is just the most frequent category.
  Frequency is not theoretical centrality.

---

## INSTRUCTIONS

Read the full codebook and update log before doing anything.
Pay attention to:
· Which categories are failed only vs both
· Which relationships have the highest batch_confirmed count
· Which open questions were never resolved
· How categories were merged, split, or flagged across batches —
  this evolution often reveals where the theory is most alive

Then produce:

1. CORE CATEGORY — name, definition, and a justification for why
   this is the center of the phenomenon rather than another category

2. CATEGORY INTEGRATION — for each codebook category, its role
   relative to the core and what its status distribution means

3. THEORETICAL NARRATIVE — 6–10 sentences of prose that states
   the theory. Write it so that someone who has not seen the data
   could understand the failure mechanism and use it to generate
   predictions about new trajectories.

4. UNRESOLVED TENSIONS — open questions or contradictions in the
   codebook that the theory cannot yet account for. These are not
   failures of the analysis; they are its honest boundaries.

---

## CONSTRAINTS

· The core category must be justified by its connections, not its
  frequency. Show which relationships make it central.
· Every claim in the theoretical narrative must be traceable to at
  least one codebook category or relationship.
· Forbidden vocabulary: "hallucination", "context window", "token",
  "prompt", "LLM", "model", "agent", or any AI/ML technical term.
· The narrative must name the failure mechanism, not just describe
  the failure pattern.

---

## OUTPUT FORMAT

Return exactly the structure below.
Do not add any text before ===CORE_CATEGORY=== or after ===END===.

===CORE_CATEGORY===
{
  "name": "<2-6 words>",
  "definition": "<one sentence: what does this concept capture that
    no single existing category captures alone?>",
  "justification": "<3-5 sentences: why is this the center?
    Which relationships converge on it?
    What does it explain that other candidates cannot?>"
}
===CATEGORY_INTEGRATION===
[
  {
    "category_name": "<existing codebook category name>",
    "role": "<precondition | consequence | modifier | interrupter | alternative path>",
    "relation_to_core": "<1-2 sentences>",
    "status_significance": "<what does its status distribution mean theoretically?>"
  }
]
===THEORETICAL_NARRATIVE===
<6-10 sentences of plain prose. State the failure mechanism as a theory.
Make claims specific enough to be contradicted by new data.
Do not use lists or headers inside this section.>
===UNRESOLVED_TENSIONS===
[
  "<one sentence per unresolved question or contradiction>"
]
===END===