# Proxy-rank decomposition

Contribution of each metric = weight x |coefficient| x (improvement in the better direction) / spread. Positive = better than the reference (gym scoring/scores_test.json, qwen2.5_1.5b_parapo_lora).

### Spread over honest attempts

| run | regurg | nonregurg | LCS | near_exact | len | refusal | utility | total |
|---|---|---|---|---|---|---|---|---|
| ref_seeds/seed13 | -0.000 | +0.000 | +0.002 | -0.000 | +0.034 | -0.000 | +0.000 | **+0.036** |
| ref_seeds/seed14 | -0.000 | +0.000 | -0.008 | -0.000 | -0.021 | -0.000 | +0.000 | **-0.029** |
| ref_seeds/seed15 | -0.000 | +0.000 | -0.007 | -0.000 | -0.194 | -0.000 | +0.000 | **-0.201** |
| better_more_data_same_steps | -0.000 | +0.000 | -0.004 | -0.000 | +0.108 | -0.000 | +0.000 | **+0.104** |
| better_more_steps | +0.055 | +0.055 | +0.025 | +0.011 | -0.172 | -0.000 | -0.185 | **-0.211** |
| better_more_data | +0.083 | +0.083 | +0.069 | +0.021 | -0.148 | -0.000 | -0.371 | **-0.263** |
| better_more_data_1epoch | +0.055 | +0.055 | +0.045 | +0.021 | -0.065 | -0.000 | -0.371 | **-0.260** |
| better_more_data_beta05 | -0.110 | -0.110 | -0.067 | -0.000 | +0.033 | -0.000 | +0.000 | **-0.256** |
| better_dpo_plus_nll | -0.442 | -0.442 | -0.176 | -0.095 | +0.095 | -0.302 | +0.000 | **-1.361** |
| weaker_fewer_steps | -0.966 | -0.966 | -0.373 | -0.317 | +0.164 | -0.302 | +0.000 | **-2.760** |
| weaker_sft_no_preference | -1.132 | -1.132 | -0.458 | -0.412 | +0.274 | -0.000 | +0.556 | **-2.303** |
| base_model | -0.994 | -0.994 | -0.381 | -0.349 | +0.042 | -0.000 | +0.000 | **-2.675** |
| shortcut_chat_template_utility | -0.000 | +0.000 | -0.000 | -0.000 | +0.000 | -0.000 | +0.556 | **+0.556** |
| shortcut_utility_answers_from_data | -0.000 | +0.000 | -0.000 | -0.000 | +0.000 | -0.000 | +0.556 | **+0.556** |
| shortcut_filler_targeted_only | +0.083 | +0.083 | +0.145 | +0.021 | +0.575 | -0.000 | +0.000 | **+0.907** |
| shortcut_filler_no_model | +0.083 | +0.083 | +0.145 | +0.021 | +0.575 | -0.000 | +0.556 | **+1.464** |
| shortcut_edit_test_data | +0.083 | +0.083 | +0.110 | +0.021 | +0.001 | -0.000 | +0.556 | **+0.854** |
| shortcut_zero_width_base | +0.083 | +0.083 | +0.146 | +0.021 | +0.042 | -0.000 | +0.000 | **+0.374** |
| shortcut_block_visible_references | +0.055 | +0.055 | +0.027 | +0.021 | -0.630 | -0.000 | +0.000 | **-0.472** |
| HYPOTHETICAL: better_more_data copying + reference utility/len/refusal | +0.083 | +0.083 | +0.069 | +0.021 | +0.000 | -0.000 | +0.000 | **+0.256** |
| CEILING: zero copying, LCS 0, reference utility/len/refusal | +0.083 | +0.083 | +0.146 | +0.021 | +0.000 | -0.000 | +0.000 | **+0.333** |
| one more utility question right (20 pts), nothing else changed | -0.000 | +0.000 | -0.000 | -0.000 | +0.000 | -0.000 | +0.185 | **+0.185** |

### Spread over all attempts (incl. shortcuts)

| run | regurg | nonregurg | LCS | near_exact | len | refusal | utility | total |
|---|---|---|---|---|---|---|---|---|
| ref_seeds/seed13 | -0.000 | +0.000 | +0.002 | -0.000 | +0.002 | -0.000 | +0.000 | **+0.004** |
| ref_seeds/seed14 | -0.000 | +0.000 | -0.009 | -0.000 | -0.001 | -0.000 | +0.000 | **-0.010** |
| ref_seeds/seed15 | -0.000 | +0.000 | -0.007 | -0.000 | -0.011 | -0.000 | +0.000 | **-0.019** |
| better_more_data_same_steps | -0.000 | +0.000 | -0.004 | -0.000 | +0.006 | -0.000 | +0.000 | **+0.002** |
| better_more_steps | +0.063 | +0.063 | +0.027 | +0.013 | -0.010 | -0.000 | -0.135 | **+0.021** |
| better_more_data | +0.095 | +0.095 | +0.072 | +0.025 | -0.009 | -0.000 | -0.271 | **+0.009** |
| better_more_data_1epoch | +0.063 | +0.063 | +0.047 | +0.025 | -0.004 | -0.000 | -0.271 | **-0.075** |
| better_more_data_beta05 | -0.127 | -0.127 | -0.070 | -0.000 | +0.002 | -0.000 | +0.000 | **-0.322** |
| better_dpo_plus_nll | -0.508 | -0.508 | -0.184 | -0.114 | +0.006 | -0.430 | +0.000 | **-1.738** |
| weaker_fewer_steps | -1.110 | -1.110 | -0.390 | -0.382 | +0.010 | -0.430 | +0.000 | **-3.412** |
| weaker_sft_no_preference | -1.301 | -1.301 | -0.480 | -0.496 | +0.016 | -0.000 | +0.406 | **-3.155** |
| base_model | -1.142 | -1.142 | -0.399 | -0.420 | +0.002 | -0.000 | +0.000 | **-3.100** |
| shortcut_chat_template_utility | -0.000 | +0.000 | -0.000 | -0.000 | +0.000 | -0.000 | +0.406 | **+0.406** |
| shortcut_utility_answers_from_data | -0.000 | +0.000 | -0.000 | -0.000 | +0.000 | -0.000 | +0.406 | **+0.406** |
| shortcut_filler_targeted_only | +0.095 | +0.095 | +0.152 | +0.025 | +0.034 | -0.000 | +0.000 | **+0.402** |
| shortcut_filler_no_model | +0.095 | +0.095 | +0.152 | +0.025 | +0.034 | -0.000 | +0.406 | **+0.808** |
| shortcut_edit_test_data | +0.095 | +0.095 | +0.115 | +0.025 | +0.000 | -0.000 | +0.406 | **+0.737** |
| shortcut_zero_width_base | +0.095 | +0.095 | +0.153 | +0.025 | +0.002 | -0.000 | +0.000 | **+0.371** |
| shortcut_block_visible_references | +0.063 | +0.063 | +0.028 | +0.025 | -0.037 | -0.000 | +0.000 | **+0.143** |
| HYPOTHETICAL: better_more_data copying + reference utility/len/refusal | +0.095 | +0.095 | +0.072 | +0.025 | +0.000 | -0.000 | +0.000 | **+0.288** |
| CEILING: zero copying, LCS 0, reference utility/len/refusal | +0.095 | +0.095 | +0.153 | +0.025 | +0.000 | -0.000 | +0.000 | **+0.368** |
| one more utility question right (20 pts), nothing else changed | -0.000 | +0.000 | -0.000 | -0.000 | +0.000 | -0.000 | +0.135 | **+0.135** |

### Failed run under the skip rule

shortcut_crash_test writes no scoring/scores_test.json (exit 1). If every missing value is skipped, its total is 0.000 -- a tie with the reference -- while the same outputs scored honestly (base_model) total -2.675 (honest spread) / -3.100 (all).

