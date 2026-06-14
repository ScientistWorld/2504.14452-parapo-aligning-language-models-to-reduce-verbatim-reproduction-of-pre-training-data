# Paper's Method

## Key Contribution

ParaPO reduces verbatim regurgitation by preference-optimizing a language model to prefer paraphrases over memorized pretraining segments.

## Approach

The training pipeline samples candidate text segments from a pretraining-like corpus, filters for segments that the target model can reproduce from a prefix, paraphrases those memorized segments, and constructs preference pairs. The original memorized text is the rejected response and the paraphrase is the chosen response.

The model is then fine-tuned with Direct Preference Optimization. The DPO loss compares the policy likelihood ratio of chosen versus rejected text against the same ratio under a frozen reference model, with beta 0.1 in the paper. The instruction-tuned variant can add system prompts such as `Copying: Yes` and `Copying: No`, reversing preferences when copying is explicitly allowed.

## Main Claims

The primary claim is that ParaPO reduces targeted and untargeted verbatim regurgitation better than unlearning or supervised paraphrase fine-tuning. A secondary claim is that system-prompt-conditioned ParaPO can preserve intentional quotation recall while reducing copying when instructed not to copy.
