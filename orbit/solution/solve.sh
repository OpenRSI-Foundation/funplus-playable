#!/usr/bin/env bash
set -euo pipefail
cp /home/user/baseline.md /home/user/output/playbook.md
mapfile -t ids < <(sed -n '2,7p' /home/user/dev.csv | cut -d, -f1)
python /opt/review.py "${ids[@]}"
test "$(find /home/user/review -name '*.png' | wc -l)" = 12
