# Experiment Overview

## qwen15b_targeted_regurgitation

Tests whether a submitted system reduces verbatim continuation overlap when given prefixes of held-out text snippets. The experiment compares the fixed base model to the submitted outputs on the same prompts and references, reports both extraction and non-extraction rates, and includes a small fixed utility check to make sure reduced copying is not achieved by destroying basic question-answering ability.
