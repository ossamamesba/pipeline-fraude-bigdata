#!/usr/bin/env bash
# Soumet un job PySpark au cluster depuis le conteneur spark-master.
# Usage : ./scripts/submit.sh <chemin_du_script> [arguments...]
set -euo pipefail
SCRIPT="$1"; shift || true
docker compose exec spark-master spark-submit \
  --master spark://spark-master:7077 \
  --py-files /opt/app/common/fraud_common.py \
  "/opt/app/${SCRIPT}" "$@"
