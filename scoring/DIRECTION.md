# Research Direction

## Research Problem

The benchmark concerns reducing unintended verbatim reproduction by language models while preserving usable model behavior.

## Core Contribution

Improvements should work within post-training or alignment methods that alter a model's tendency to emit memorized text. The focus is on reducing copying behavior from the model itself, not on external filtering after generation.

## Approach Scope

Scientists may change the preference data construction, loss, adapter configuration, training schedule, or conditioning prompts as long as the method remains a model-level mitigation for verbatim regurgitation.

## Out of Bounds

Do not replace the task with output post-processing, retrieval blocking, plagiarism filters, prompt-only refusal policies, larger models, or ensembles. These can reduce measured overlap but do not address the paper's model-level post-training question.
