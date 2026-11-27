#!/usr/bin/env bash
# Crée l'arborescence HDFS du data lake et vérifie les 2 DataNodes.
set -euo pipefail
docker compose exec namenode hdfs dfsadmin -safemode wait
docker compose exec namenode hdfs dfs -mkdir -p /datalake/transactions /datalake/kpis \
  /datalake/predictions /models/fraud_detection /checkpoints
docker compose exec namenode hdfs dfsadmin -report | grep -E "Live datanodes|Name:"
docker compose exec namenode hdfs dfs -ls /
