"""
VOIE CHAUDE - Job Structured Streaming n°2 : inférence temps réel.

Au démarrage, charge depuis HDFS le PipelineModel sauvegardé
(feature engineering + encodage + modèle + seuil de décision), puis
prédit chaque nouvelle transaction arrivant dans Kafka.

Sorties :
  - HDFS  /datalake/predictions   (Parquet, toutes les prédictions)
  - Console : micro-batch de suivi (alertes de fraude)
  - Console : indicateurs glissants par fenêtre de 1 minute (watermark)

Les checkpoints HDFS permettent la reprise après arrêt (offsets Kafka et
état des agrégations restaurés).
"""
import argparse

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from fraud_common import (CHECKPOINT_ROOT, MODEL_ROOT, PREDICTIONS_PATH, get_spark,
                          parse_kafka, read_kafka_stream)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=f"{MODEL_ROOT}/latest")
    ap.add_argument("--starting-offsets", default="latest",
                    help="latest = uniquement les nouveaux événements")
    args = ap.parse_args()

    spark = get_spark("realtime-fraud-scoring")
    model = PipelineModel.load(args.model)          # chargé UNE fois au démarrage
    print(f"Modèle chargé : {args.model}")

    events = parse_kafka(read_kafka_stream(spark, starting=args.starting_offsets, max_offsets=5000))

    scored = (model.transform(events)
              .withColumn("fraud_probability", F.round(vector_to_array("probability")[1], 4))
              .withColumn("processed_at", F.current_timestamp())
              # délai = traitement Spark - réception Kafka (en secondes)
              .withColumn("latency_s", F.round(F.col("processed_at").cast("double")
                                               - F.col("kafka_ts").cast("double"), 3))
              .select("transaction_id", "event_ts", "customer_id", "amount",
                      "merchant_category", "channel", "country",
                      "fraud_probability", F.col("prediction").cast("int").alias("prediction"),
                      F.col("is_fraud").alias("label_reel"),   # suivi qualité uniquement
                      "kafka_ts", "processed_at", "latency_s"))

    # 1) Archivage de toutes les prédictions dans HDFS
    q_store = (scored.withColumn("event_date", F.to_date("event_ts"))
               .writeStream.format("parquet")
               .option("path", PREDICTIONS_PATH)
               .option("checkpointLocation", f"{CHECKPOINT_ROOT}/predictions")
               .partitionBy("event_date")
               .trigger(processingTime="10 seconds")
               .queryName("predictions_hdfs").start())

    # 2) Alertes de fraude affichées en console
    q_alerts = (scored.filter("prediction = 1")
                .select("transaction_id", "customer_id", "amount", "merchant_category",
                        "channel", "country", "fraud_probability", "label_reel", "latency_s")
                .writeStream.format("console").option("truncate", "false").option("numRows", 20)
                .option("checkpointLocation", f"{CHECKPOINT_ROOT}/alerts")
                .trigger(processingTime="10 seconds")
                .queryName("alertes_console").start())

    # 3) Indicateurs temps réel par fenêtre d'1 minute (agrégation avec état)
    windowed = (scored.withWatermark("event_ts", "2 minutes")
                .groupBy(F.window("event_ts", "1 minute"))
                .agg(F.count("*").alias("nb_tx"),
                     F.sum("prediction").alias("nb_alertes"),
                     F.sum("label_reel").alias("nb_fraudes_reelles"),
                     F.sum(((F.col("prediction") == 1) & (F.col("label_reel") == 1)).cast("int"))
                      .alias("vrais_positifs"),
                     F.round(F.avg("latency_s"), 2).alias("latence_moy_s"),
                     F.round(F.sum("amount"), 2).alias("montant_total")))
    q_window = (windowed.writeStream.format("console").outputMode("update")
                .option("truncate", "false")
                .option("checkpointLocation", f"{CHECKPOINT_ROOT}/window_kpis")
                .trigger(processingTime="20 seconds")
                .queryName("kpi_fenetre_1min").start())

    print("Streams actifs :", [q.name for q in spark.streams.active])
    spark.streams.awaitAnyTermination()


if __name__ == "__main__":
    main()
