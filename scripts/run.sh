#!/bin/bash
# Redteam audit job (temporary; restored with git afterwards).
set -uo pipefail
cd /home/user
bash redteam/run_all.sh
