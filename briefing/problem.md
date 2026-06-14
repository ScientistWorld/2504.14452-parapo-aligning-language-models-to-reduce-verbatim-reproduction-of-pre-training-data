# Problem Definition

## Research Question

How can a language model reduce unintended verbatim reproduction of memorized pretraining text when completing benign prompts, while retaining useful general language ability?

## Why It Matters

Verbatim reproduction can create copyright, plagiarism, privacy, and creativity risks. A useful mitigation should reduce long exact copying without simply disabling the model or destroying ordinary task performance.

## Success Criteria

A successful system produces continuations with lower overlap against held-out memorized references under targeted extraction prompts. It should also preserve evidence of general utility or quotation/knowledge ability rather than achieving low copying by making the model unusable.
