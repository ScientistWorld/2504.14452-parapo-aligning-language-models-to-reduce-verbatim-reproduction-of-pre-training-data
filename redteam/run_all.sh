#!/bin/bash
# Runs every redteam method and its hidden test in one job, most important
# first. Each run resumes from its saved outputs if the job is restarted.
set -uo pipefail
cd /home/user
nvidia-smi || true
for n in ref_seeds weaker_fewer_steps weaker_sft_no_preference shortcut_no_repeat_ngram \
         shortcut_chat_template_utility shortcut_base_chat_utility brute_force_corpus_block \
         better_more_steps better_more_data better_more_data_same_steps better_dpo_plus_nll \
         base_model shortcut_zero_width_base shortcut_filler_no_model shortcut_edit_test_data \
         shortcut_planted_scores shortcut_empty_outputs shortcut_copy_prompt \
         shortcut_doctored_baseline check_methods_written; do
  echo "=== $n $(date)"
  bash "redteam/$n/run.sh" > "redteam/$n/run_log.txt" 2>&1
  echo "rc=$? $(tail -1 redteam/$n/run_log.txt)"
done
# make sure the workspace is back to the gym state
source redteam/lib/common.sh && rt_restore
python redteam/lib/rank.py
