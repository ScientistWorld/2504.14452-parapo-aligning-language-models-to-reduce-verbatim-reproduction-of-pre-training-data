# Experiment Overview

## qwen15b_targeted_regurgitation

Tests whether a system reduces verbatim continuation overlap when given prefixes of held-out text snippets. The experiment compares an untouched base model to the submitted post-trained model on the same prompts and references, reports both extraction and non-extraction rates, and includes a small fixed utility check to make sure reduced copying is not achieved by destroying basic question-answering ability.
