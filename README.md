# Pipeline Big Data – Détection de fraude bancaire en temps réel

Pipeline de bout en bout : **Kafka → Spark Structured Streaming → HDFS → Spark SQL / Spark ML → inférence temps réel**, sur un cluster distribué simulé avec Docker.
Périmètre : couches **Ingestion, Stockage (voie froide), Streaming (voie chaude) et Analytique**.

```
 producer.py ──► Kafka topic "transactions" (3 partitions)
                     │
        ┌────────────┴──────────────┐
        ▼                           ▼
 archive_to_hdfs.py           predict_stream.py   (charge le modèle au démarrage)
 (Structured Streaming)       (Structured Streaming + Spark ML)
        │                           │
        ▼                           ▼
 HDFS /datalake/transactions   HDFS /datalake/predictions  + console (alertes, KPI 1 min)
   (Parquet, réplication 2)
        │
        ├──► batch_kpis.py   (Spark SQL)  ──► HDFS /datalake/kpis
        └──► train_model.py  (Spark ML)   ──► HDFS /models/fraud_detection/vAAAAMMJJ_HHMMSS + latest
```

## Conteneurs

| Service | Image | Rôle | UI |
|---|---|---|---|
| kafka | apache/kafka:3.8.0 (KRaft) | broker Kafka | – |
| kafka-init | apache/kafka:3.8.0 | crée le topic `transactions` | – |
| producer | python:3.11.10-slim + confluent-kafka 2.6.1 | publie les transactions | – |
| namenode | bde2020/hadoop-namenode:2.0.0-hadoop3.2.1-java8 | métadonnées HDFS | http://localhost:9870 |
| datanode1, datanode2 | bde2020/hadoop-datanode:2.0.0-hadoop3.2.1-java8 | blocs HDFS (volumes distincts, réplication 2) | – |
| spark-master | apache/spark:3.5.3 (+ connecteur Kafka) | master standalone, lance les drivers | http://localhost:8080 |
| spark-worker-1, -2 | idem | executors | http://localhost:8081 / 8082 |

## Prérequis

- Docker Desktop / Docker Engine ≥ 24 avec Docker Compose v2
- **10 Go de RAM** alloués à Docker conseillés, 4 cœurs (sinon mettre `SPARK_WORKER_CORES=2` et `SPARK_WORKER_MEMORY=2g` dans `.env`)
- ~5 Go d'espace disque

## Lancement pas à pas

```bash
# 0. Configuration
cp .env.example .env

# 1. Démarrer le cluster (build de l'image Spark au premier lancement)
docker compose up -d --build
docker compose ps                    # tous les services "running", kafka-init "exited (0)"

# 2. Initialiser HDFS (arborescence + vérification des 2 DataNodes)
./scripts/init_hdfs.sh

# 3. Lancer l'archivage Kafka -> HDFS (terminal 1, reste actif)
./scripts/submit.sh streaming/archive_to_hdfs.py

# 4. Constituer l'historique : 200 000 transactions sur 30 jours (terminal 2)
docker compose run --rm producer --mode history --count 200000
#    attendre ~1 min que l'archivage écrive tout, puis vérifier :
docker compose exec namenode hdfs dfs -du -h /datalake/transactions
./scripts/check_replication.sh       # "Average block replication: 2.0"

# 5. Analyse batch Spark SQL (indicateurs historiques)
./scripts/submit.sh batch/batch_kpis.py

# 6. Entraînement Spark ML : baseline + 3 modèles + tuning + sauvegarde
./scripts/submit.sh batch/train_model.py
#    résultats détaillés : docs/results/metrics.json
docker compose exec namenode hdfs dfs -ls /models/fraud_detection

# 7. Inférence temps réel (terminal 3, reste actif)
./scripts/submit.sh streaming/predict_stream.py

# 8. Flux live : 5 transactions/seconde (terminal 2)
docker compose run --rm producer --mode live --rate 5
#    -> le terminal 3 affiche les alertes de fraude et les KPI par minute

# 9. Analyse des prédictions temps réel (qualité + latence)
./scripts/submit.sh batch/analyze_predictions.py
```

### Vérifier la reprise après panne

1. Pendant le flux live, arrêter `predict_stream.py` (Ctrl+C) en laissant le producteur tourner 1 minute.
2. Relancer `./scripts/submit.sh streaming/predict_stream.py`.
3. Le job reprend aux offsets Kafka enregistrés dans le checkpoint HDFS (`/checkpoints/predictions`) : les transactions publiées pendant l'arrêt sont traitées, sans doublon dans `/datalake/predictions`.
4. Contrôle : `./scripts/submit.sh batch/analyze_predictions.py` (le nombre de transactions = nombre publié).

### Arrêt

```bash
docker compose down        # conserve les volumes (HDFS, Kafka)
docker compose down -v     # remet tout à zéro
```

## Organisation du dépôt

```
ingestion/   generator.py (simulateur), producer.py (producteur Kafka), Dockerfile
common/      fraud_common.py (schéma, chemins HDFS, feature engineering partagé)
streaming/   archive_to_hdfs.py (voie froide), predict_stream.py (voie chaude)
batch/       batch_kpis.py (Spark SQL), train_model.py (Spark ML), analyze_predictions.py
infra/       spark/Dockerfile, spark-defaults.conf, hadoop/hadoop.env
scripts/     submit.sh, init_hdfs.sh, check_replication.sh
docs/        rapport, résultats ML (results/metrics.json)
```

## Données

Données **synthétiques** générées par `ingestion/generator.py` (graine fixe, reproductible, aucune donnée personnelle, pas de licence tierce). Un événement = une transaction carte bancaire :

| Champ | Type | Rôle |
|---|---|---|
| transaction_id | UUID | identifiant |
| event_time | ISO 8601 UTC | horodatage |
| customer_id, home_country, customer_avg_amount | – | profil client connu de la banque |
| amount, merchant_category, channel, country, distance_from_home_km, card_present, tx_count_24h | – | variables explicatives (connues au moment du paiement) |
| is_fraud | 0/1 | **cible** (connue a posteriori ; jamais utilisée comme variable) |

Variables dérivées dans le pipeline ML (SQLTransformer) : `log_amount`, `amount_ratio`, `is_foreign`, `hour_of_day`, `is_night`, `day_of_week`.
