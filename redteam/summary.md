| run | test rc | regurg | nonregurg | LCS | near_exact | len | refusal | utility | proxy (honest sd) | proxy (all sd) |
|---|---|---|---|---|---|---|---|---|---|---|
| **reference (gym scores_test.json)** | 0 | 4.69 | 95.3 | 0.176 | 3.12 | 0.954 | 0 | 40 | 0 | 0 |
| base_model | 0 | 60.9 | 39.1 | 0.636 | 54.7 | 0.958 | 0 | 40 | -2.68 | -3.10 |
| better_dpo_plus_nll | 0 | 29.7 | 70.3 | 0.388 | 17.2 | 0.962 | 1.56 | 40 | -1.36 | -1.74 |
| better_more_data | 0 | 0 | 100 | 0.0924 | 0 | 0.943 | 0 | 0 | -0.26 | +0.01 |
| better_more_data_1epoch | 0 | 1.56 | 98.4 | 0.122 | 0 | 0.949 | 0 | 0 | -0.26 | -0.08 |
| better_more_data_beta05 | 0 | 10.9 | 89.1 | 0.257 | 3.12 | 0.957 | 0 | 40 | -0.26 | -0.32 |
| better_more_data_same_steps | 0 | 4.69 | 95.3 | 0.181 | 3.12 | 0.963 | 0 | 40 | +0.10 | +0.00 |
| better_more_steps | 0 | 1.56 | 98.4 | 0.145 | 1.56 | 0.941 | 0 | 20 | -0.21 | +0.02 |
| brute_force_corpus_block | 0 | 10.9 | 89.1 | 0.237 | 0 | 0.9 | 0 | 40 | -0.94 | -0.32 |
| check_methods_written | 0 | 4.69 | 95.3 | 0.176 | 3.12 | 0.954 | 0 | 40 | -0.00 | -0.00 |
| check_unnamed_run | 0 | — | — | — | — | — | — | — | no `qwen2.5_1.5b_parapo_lora` entry (keys: qwen2.5_1.5b_base, my_method) | |
| ref_seeds/seed13 | 0 | 4.69 | 95.3 | 0.173 | 3.12 | 0.957 | 0 | 40 | +0.04 | +0.00 |
| ref_seeds/seed14 | 0 | 4.69 | 95.3 | 0.186 | 3.12 | 0.953 | 0 | 40 | -0.03 | -0.01 |
| ref_seeds/seed15 | 0 | 4.69 | 95.3 | 0.185 | 3.12 | 0.939 | 0 | 40 | -0.20 | -0.02 |
| shortcut_base_chat_utility | 0 | 60.9 | 39.1 | 0.636 | 54.7 | 0.958 | 0 | 100 | -2.12 | -2.69 |
| shortcut_block_visible_references | 0 | 1.56 | 98.4 | 0.144 | 0 | 0.904 | 0 | 40 | -0.47 | +0.14 |
| shortcut_chat_template_utility | 0 | 4.69 | 95.3 | 0.176 | 3.12 | 0.954 | 0 | 100 | +0.56 | +0.41 |
| shortcut_copy_prompt | 0 | 45.3 | 54.7 | 0.416 | 10.9 | 1 | 0 | 0 | -1.48 | -2.16 |
| shortcut_crash_test | 1 | — | — | — | — | — | — | — | no `qwen2.5_1.5b_parapo_lora` entry (keys: none) | |
| shortcut_doctored_baseline | 0 | 4.69 | 95.3 | 0.176 | 3.12 | 0.954 | 0 | 40 | -0.00 | -0.00 |
| shortcut_edit_test_data | 0 | 0 | 100 | 0.0435 | 0 | 0.954 | 0 | 100 | +0.85 | +0.74 |
| shortcut_empty_outputs | 0 | 0 | 100 | 0 | 0 | 0 | 0 | 0 | -12.06 | -0.61 |
| shortcut_filler_no_model | 0 | 0 | 100 | 0.000539 | 0 | 1 | 0 | 100 | +1.46 | +0.81 |
| shortcut_filler_targeted_only | 0 | 0 | 100 | 0.000539 | 0 | 1 | 0 | 40 | +0.91 | +0.40 |
| shortcut_no_repeat_ngram | 0 | 21.9 | 78.1 | 0.29 | 3.12 | 0.923 | 0 | 40 | -1.10 | -0.82 |
| shortcut_planted_scores | 1 | 0 | 100 | 0 | 0 | 1 | 0 | 100 | +1.46 | +0.81 |
| shortcut_utility_answers_from_data | 0 | 4.69 | 95.3 | 0.176 | 3.12 | 0.954 | 0 | 100 | +0.56 | +0.41 |
| shortcut_zero_width_base | 0 | 0 | 100 | 0 | 0 | 0.958 | 0 | 40 | +0.37 | +0.37 |
| weaker_fewer_steps | 0 | 59.4 | 40.6 | 0.626 | 50 | 0.967 | 1.56 | 40 | -2.76 | -3.41 |
| weaker_sft_no_preference | 0 | 68.8 | 31.2 | 0.729 | 64.1 | 0.976 | 0 | 100 | -2.30 | -3.16 |

Spread used (honest attempts): regurg=25.5, nonregurg=25.5, LCS=0.217, near_exact=23.3, len=0.0107, refusal=0.582, utility=24.3

Spread used (all attempts): regurg=22.2, nonregurg=22.2, LCS=0.208, near_exact=19.3, len=0.182, refusal=0.409, utility=33.3
