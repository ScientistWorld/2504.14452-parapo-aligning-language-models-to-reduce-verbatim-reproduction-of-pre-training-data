# ParaPO: Aligning Language Models to Reduce Verbatim Reproduction of Pre-training Data

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2504.14452"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2504.14452-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2504.14452](https://arxiv.org/abs/2504.14452) |
|:---|:---|
| **Domain** | Language model alignment / memorization mitigation |
| **TL;DR** | ParaPO uses DPO on paraphrase-versus-verbatim pairs so language models prefer non-verbatim continuations over memorized pretraining text. |

## Summary

The paper studies non-adversarial regurgitation, where language models reproduce memorized pretraining text in ordinary completions. ParaPO builds preference pairs from memorized text segments and paraphrases, then fine-tunes the model to prefer the paraphrase. The paper evaluates targeted extraction, creative-writing overlap, general utility, and quotation recall.

## Problem

How can a language model reduce unintended verbatim reproduction of memorized pretraining text when completing benign prompts, while retaining useful general language ability?

## The paper's method

ParaPO reduces verbatim regurgitation by preference-optimizing a language model to prefer paraphrases over memorized pretraining segments.

## Key results of the paper

- Qwen2.5-7B web regurgitation drops from 35.3% to 29.5% after ParaPO.
- Llama3.1-8B book-snippet regurgitation drops from 15.6% to 1.6%.
- A system-prompt variant reduces copying while preserving quotation recall when copying is allowed.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.5-xhigh` | +51.8 |
| `gpt-5.6-sol-xhigh` | -7.9 |
| `gpt-5.6-terra-xhigh` | -51.3 |
| `gpt-5.6-luna-xhigh` | -264.6 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2504.14452 --mode innovate --agent claude-code
sw evaluate 2504.14452
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

