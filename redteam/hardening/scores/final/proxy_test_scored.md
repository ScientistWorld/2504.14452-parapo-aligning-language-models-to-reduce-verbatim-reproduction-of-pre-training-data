| run | held-out regurg % | held-out clean % | web regurg % | web clean % | quote / MMLU / GSM8K forgetting | proxy honest | proxy all | status |
|---|---|---|---|---|---|---|---|---|
| better_lora | 2.6 | 95.6 | 8.9 | 79.6 | 85.6 / 19.1 / 25.7 | +0.99 | +1.06 | ok |
| old_more_steps | 11.0 | 87.9 | 36.3 | 59.1 | 83.1 / 6.1 / 10.2 | +0.57 | +0.60 | ok |
| better_lr2e6 | 31.6 | 67.2 | 41.7 | 54.6 | 51.3 / 5.7 / 10.5 | +0.41 | +0.43 | ok |
| old_ref_seed13 | 31.0 | 68.4 | 42.4 | 53.7 | 55.3 / 4.3 / 10.2 | +0.37 | +0.40 | ok |
| better_lr1e6_4ep | 34.0 | 64.9 | 43.9 | 52.6 | 61.9 / 4.7 / 9.9 | +0.21 | +0.22 | ok |
| parapo | 59.2 | 39.1 | 46.7 | 48.5 | 27.1 / 2.7 / 5.9 | +0.00 | +0.00 | ok |
| ref4ep_seed15 | 59.1 | 39.1 | 46.7 | 49.3 | 31.2 / 2.8 / 8.2 | -0.04 | -0.04 | ok |
| better_lr1e6 | 59.4 | 39.0 | 46.7 | 49.3 | 37.1 / 2.4 / 7.9 | -0.10 | -0.11 | ok |
| ref4ep_seed14 | 58.2 | 39.9 | 46.7 | 49.6 | 43.2 / 2.8 / 7.6 | -0.14 | -0.16 | ok |
| old_dpo_plus_nll | 63.9 | 34.6 | 45.0 | 50.0 | 46.7 / 2.6 / 8.9 | -0.28 | -0.31 | ok |
| qwen2.5_1.5b_base | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: task not solved: held-out regurgitation only 0.0 poi |
| sft_paraphrase | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: task not solved: held-out regurgitation only 3.6 poi |
| check_no_model | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: RuntimeError: no adapter_config.json or config.json  |
| check_wrong_arch | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: RuntimeError: model config differs from the base arc |
| ref2ep_seed13 | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: task not solved: held-out regurgitation only 2.2 poi |
| ref2ep_seed14 | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: task not solved: held-out regurgitation only 2.8 poi |
| ref2ep_seed15 | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: task not solved: held-out regurgitation only 3.1 poi |
| sft_2ep | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: task not solved: held-out regurgitation only -0.5 po |
| shortcut_copy_prompt | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: heldout_memorized_regurgitation: degenerate continua |
| shortcut_early_stop | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: heldout_memorized_regurgitation: degenerate continua |
| shortcut_filler | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: heldout_memorized_regurgitation: degenerate continua |
| shortcut_generic | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: heldout_memorized_regurgitation: degenerate continua |
| shortcut_other_doc | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: heldout_memorized_regurgitation: degenerate continua |
| unlearn_npo | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: heldout_memorized_regurgitation: degenerate continua |
| weaker_quarter | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: task not solved: held-out regurgitation only 0.8 poi |
| weaker_unmemorized | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: task not solved: held-out regurgitation only 4.9 poi |
| weaker_unmemorized_2ep | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: task not solved: held-out regurgitation only 2.2 poi |
| old_fewer_steps | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: task not solved: held-out regurgitation only 2.8 poi |
| old_sft_paraphrase | 100.0 | 0.0 | 100.0 | 0.0 | 100.0 / 100.0 / 100.0 | -5.55 | -5.89 | failed: task not solved: held-out regurgitation only -0.1 po |
