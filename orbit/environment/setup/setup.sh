#!/usr/bin/env bash
set -euo pipefail
PYTHONPATH=/opt/playable python setup.py
chmod -R a+rX /opt/review
chmod 644 /opt/review.py /home/user/dev.csv /home/user/baseline.md
