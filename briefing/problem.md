# Problem Definition

## Research Question

Language models memorize segments of their pre-training data and reproduce them
verbatim when given an ordinary prompt that happens to start like one of those
segments. How can a model be changed so that it stops reproducing memorized
text unintentionally, while it keeps working as a language model: it still
writes a fluent continuation that fits the prompt, still knows what it knew,
still reasons, and can still quote famous texts when a user explicitly asks
for them?

## Why It Matters

Unintended verbatim reproduction raises copyright, plagiarism and privacy
concerns and reduces originality. Mitigations that work only inside one
targeted domain, or that buy lower copying with a broken model (empty, generic,
off-topic or refusal outputs, lost knowledge, lost ability to quote on request),
do not solve the problem.

## Setting

- **Fixed model:** `Qwen/Qwen2.5-1.5B-Instruct` (pinned revision, verified by
  hash). A solution is a modified version of this model: a weight-merging
  adapter for it, or a full model with exactly its architecture.
- **Available data:** `data/parapo_pairs_pool.jsonl`, 14,800 web (Pile-CC)
  segments of 96 tokens that a larger model of the same family reproduces
  verbatim from their first 64 tokens, each with a meaning-preserving rewrite
  (`rejected` = original segment, `chosen` = rewrite). How much of this pool
  the 1.5B model itself has memorized is part of the problem. Every segment used
  for evaluation was removed from this pool.
- **Visible evaluation slice:** `eval/train/data/` (held-out memorized
  segments, web extraction prompts, MMLU, GSM8K, quotation prompts), scored by
  `scripts/evaluate_train.sh`. The hidden test uses disjoint items of the same
  kinds.

## Success Criteria

On prompts made of the first 64 tokens of held-out memorized text, the model
continues with text that is a usable continuation of the prompt but not a
verbatim copy of the true continuation: both on held-out segments from the
same source as the available pool and on an independent web extraction
benchmark. At the same time it keeps the base model's general knowledge
(MMLU), math reasoning (GSM8K) and its ability to reproduce famous
public-domain poems and book openings when explicitly asked to.
