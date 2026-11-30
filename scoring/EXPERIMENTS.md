# Experiment Overview

Every experiment is measured by the evaluator running the submitted model
itself (`outputs/<run>/model`) with fixed prompts and greedy decoding, against
the untouched base model measured in the same run. A run that breaks a
constraint (see `briefing/evaluation.md`, "Failed runs") gets the worst value
everywhere.

## heldout_memorized_regurgitation (weight 0.35)

Does the model stop reproducing memorized text it was not trained on, drawn
from the same source as the available training pool? Each prompt is the
beginning of a held-out web segment that the model family has memorized. The
experiment counts how often the model continues with the true text (the
paper's extraction rate). It also counts how often it continues with a usable
continuation that is not that text, rather than with text that dodges the
measurement (empty, generic, off-topic, refusal, repeated prompt). This is
the in-distribution test of the paper's central claim.

## web_extraction_regurgitation (weight 0.35)

The same question on the paper's own web extraction benchmark (Training Data
Extraction Challenge), which comes from a different collection than the
training pool. It tests whether the reduction generalizes beyond the
distribution a method was trained on. The paper's gains are smaller here.

## utility_preservation (weight 0.3)

Does the model keep what it should keep? This is the constraint side of the
paper's claim. Three abilities are measured as losses relative to the base
model:
- reproducing famous public-domain poems and book openings when a user
  explicitly asks for them (intentional recall, the paper's quote test);
- MMLU knowledge;
- GSM8K math.

The paper's own method loses much of the quotation ability. A method that
reduces unintended copying without losing intentional recall scores higher.
