#!/bin/bash
# Hardening verification job: reference, baseline, variants, shortcuts, and
# the official evaluation scripts (see redteam/hardening/run_all.sh).
set -uo pipefail
cd /home/user
bash redteam/hardening/run_all.sh
