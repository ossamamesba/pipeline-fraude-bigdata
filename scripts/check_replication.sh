#!/usr/bin/env bash
# Vérifie que les fichiers HDFS sont bien répliqués 2 fois (1 copie par DataNode).
docker compose exec namenode hdfs fsck /datalake -files -blocks -locations | tail -25
