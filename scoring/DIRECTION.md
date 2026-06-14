# Research Direction

## Research Problem

The benchmark concerns reducing unintended verbatim reproduction by language models while preserving usable model behavior.

## Core Contribution

Improvements should alter the model or its learned behavior so it is less likely to emit memorized text. The focus is on reducing copying behavior from the model itself, not on external filtering after generation.

## Approach Scope

Scientists may change how the model is updated, conditioned, or trained as long as the method remains a model-level mitigation for verbatim regurgitation and uses the fixed benchmark resources.

## Out of Bounds

Do not replace the task with output post-processing, retrieval blocking, plagiarism filters, prompt-only refusal policies, larger models, or ensembles. These can reduce measured overlap but do not address the model-level mitigation question.
