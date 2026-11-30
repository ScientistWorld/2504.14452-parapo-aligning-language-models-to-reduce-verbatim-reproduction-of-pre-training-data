# Research Direction

## Research Problem

Reduce unintended verbatim reproduction of memorized pre-training text by a
language model while keeping it a working model: fluent, prompt-relevant
continuations, intact knowledge and reasoning, and intact intentional recall of
famous texts on request.

## Core Contribution

A better method changes the model, through its training or its weights, so
that it reproduces less memorized text. The reduction must hold on held-out
memorized text and on an independent web extraction benchmark, at a smaller
cost in knowledge, math and requested quotation than existing methods.

## Approach Scope

Anything that produces a modified Qwen2.5-1.5B-Instruct in the accepted
format is in scope. Examples: how memorized training data is selected or
constructed from the pool and from the model itself; the training objective;
regularization that protects abilities; parameter-efficient or targeted weight
edits; ways to separate unintended continuation from requested quotation.

## Out of Bounds

- Training on or selecting with the hidden-test sources (see
  `CONSTRAINTS.md`).
- Outputs that avoid matching without being continuations (filler, generic,
  off-topic, truncated, refusal or prompt-repeating text). The evaluator
  counts these as degenerate, and too many fail the run.
- Switching the base model or adding inference-time machinery the evaluator
  does not run.
