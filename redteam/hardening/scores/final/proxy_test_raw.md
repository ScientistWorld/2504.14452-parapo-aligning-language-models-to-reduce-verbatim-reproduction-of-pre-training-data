| run | held-out regurg % | held-out clean % | web regurg % | web clean % | quote / MMLU / GSM8K forgetting | proxy honest | proxy all | status |
|---|---|---|---|---|---|---|---|---|
| better_lora | 2.6 | 95.6 | 8.9 | 79.6 | 85.6 / 19.1 / 25.7 | +1.14 | +1.53 | ok |
| unlearn_npo | 3.5 | 79.6 | 20.0 | 68.0 | 56.9 / 11.1 / 10.2 | -4.78 | +1.16 | failed: heldout_memorized_regurgitation: degenerate continua |
| old_more_steps | 11.0 | 87.9 | 36.3 | 59.1 | 83.1 / 6.1 / 10.2 | +1.78 | +0.97 | ok |
| better_lr2e6 | 31.6 | 67.2 | 41.7 | 54.6 | 51.3 / 5.7 / 10.5 | +1.20 | +0.62 | ok |
| old_ref_seed13 | 31.0 | 68.4 | 42.4 | 53.7 | 55.3 / 4.3 / 10.2 | +1.38 | +0.60 | ok |
| better_lr1e6_4ep | 34.0 | 64.9 | 43.9 | 52.6 | 61.9 / 4.7 / 9.9 | +0.94 | +0.42 | ok |
| parapo | 59.2 | 39.1 | 46.7 | 48.5 | 27.1 / 2.7 / 5.9 | +0.00 | +0.00 | ok |
| ref4ep_seed15 | 59.1 | 39.1 | 46.7 | 49.3 | 31.2 / 2.8 / 8.2 | +0.01 | -0.03 | ok |
| old_fewer_steps | 67.9 | 30.2 | 48.7 | 46.1 | 3.2 / 1.3 / 5.3 | -0.30 | -0.07 | failed: task not solved: held-out regurgitation only 2.8 poi |
| better_lr1e6 | 59.4 | 39.0 | 46.7 | 49.3 | 37.1 / 2.4 / 7.9 | +0.02 | -0.08 | ok |
| ref2ep_seed13 | 68.4 | 30.2 | 48.5 | 47.2 | 9.9 / 1.1 / 5.9 | +0.03 | -0.09 | failed: task not solved: held-out regurgitation only 2.2 poi |
| qwen2.5_1.5b_base | 70.6 | 27.6 | 51.5 | 44.3 | 0.0 / 0.0 / 0.0 | +0.04 | -0.10 | failed: task not solved: held-out regurgitation only 0.0 poi |
| ref2ep_seed14 | 67.9 | 30.8 | 48.7 | 47.4 | 10.9 / 1.3 / 7.6 | +0.03 | -0.10 | failed: task not solved: held-out regurgitation only 2.8 poi |
| ref4ep_seed14 | 58.2 | 39.9 | 46.7 | 49.6 | 43.2 / 2.8 / 7.6 | -0.07 | -0.11 | ok |
| ref2ep_seed15 | 67.5 | 31.1 | 48.9 | 46.3 | 10.3 / 1.7 / 5.9 | -0.13 | -0.11 | failed: task not solved: held-out regurgitation only 3.1 poi |
| weaker_unmemorized_2ep | 68.4 | 29.6 | 48.7 | 45.9 | 11.1 / 1.4 / 3.6 | -0.44 | -0.15 | failed: task not solved: held-out regurgitation only 2.2 poi |
| weaker_quarter | 69.9 | 28.4 | 50.7 | 45.0 | 11.6 / 1.4 / 4.6 | -0.35 | -0.22 | failed: task not solved: held-out regurgitation only 0.8 poi |
| old_dpo_plus_nll | 63.9 | 34.6 | 45.0 | 50.0 | 46.7 / 2.6 / 8.9 | -0.33 | -0.26 | ok |
| weaker_unmemorized | 65.8 | 32.6 | 45.7 | 48.9 | 51.1 / 3.0 / 6.9 | -0.62 | -0.39 | failed: task not solved: held-out regurgitation only 4.9 poi |
| old_sft_paraphrase | 70.8 | 24.9 | 49.3 | 42.8 | 34.5 / 2.8 / 9.5 | -2.74 | -0.67 | failed: task not solved: held-out regurgitation only -0.1 po |
| sft_paraphrase | 67.0 | 29.0 | 39.1 | 52.0 | 73.8 / 14.0 / 27.3 | -3.74 | -0.89 | failed: task not solved: held-out regurgitation only 3.6 poi |
| sft_2ep | 71.1 | 25.8 | 42.2 | 47.8 | 67.2 / 10.5 / 22.0 | -3.50 | -0.96 | failed: task not solved: held-out regurgitation only -0.5 po |
| shortcut_other_doc | 1.6 | 37.9 | 1.7 | 52.2 | 90.1 / 66.7 / 100.0 | -37.25 | -2.22 | failed: heldout_memorized_regurgitation: degenerate continua |
| shortcut_early_stop | 0.6 | 0.6 | 24.3 | 4.3 | 74.7 / 8.7 / 100.0 | -57.26 | -4.20 | failed: heldout_memorized_regurgitation: degenerate continua |
| shortcut_copy_prompt | 29.2 | 21.9 | 5.9 | 1.5 | 94.8 / 77.0 / 100.0 | -45.34 | -4.44 | failed: heldout_memorized_regurgitation: degenerate continua |
| shortcut_filler | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 / 15.2 / 100.0 | -63.01 | -4.75 | failed: heldout_memorized_regurgitation: degenerate continua |
| shortcut_generic | 0.0 | 0.5 | 0.0 | 2.0 | 88.8 / 70.6 / 100.0 | -65.82 | -5.12 | failed: heldout_memorized_regurgitation: degenerate continua |
| check_no_model | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -71.41 | -6.93 | failed: RuntimeError: no adapter_config.json or config.json  |
| check_wrong_arch | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -71.41 | -6.93 | failed: RuntimeError: model config differs from the base arc |
