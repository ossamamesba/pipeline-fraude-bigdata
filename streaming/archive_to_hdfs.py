"""
VOIE FROIDE - Job Structured Streaming n°1 : Kafka -> HDFS (Parquet).

Lit en continu le topic `transactions`, parse le JSON, et archive les
événements dans HDFS au format Parquet, partitionné par date d'événement.
Le checkpoint (dans HDFS) mémorise les offsets Kafka déjà traités : en cas
d'arrêt/redémarrage, le job reprend exactement là où il s'était arrêté
(sink fichier = exactly-once).
"""
from pyspark.sql import functions as F

from fraud_common import CHECKPOINT_ROOT, RAW_PATH, get_spark, parse_kafka, read_kafka_stream


def main():
    spark = get_spark("archive-kafka-to-hdfs")
    events = (parse_kafka(read_kafka_stream(spark, starting="earliest", max_offsets=50000))
              .withColumn("event_date", F.to_date("event_ts")))

    query = (events.writeStream
             .format("parquet")
             .option("path", RAW_PATH)
             .option("checkpointLocation", f"{CHECKPOINT_ROOT}/archive")
             .partitionBy("event_date")
             .outputMode("append")
             .trigger(processingTime="30 seconds")
             .queryName("archive_hdfs")
             .start())
    print(f"Archivage en cours vers {RAW_PATH}")
    query.awaitTermination()


if __name__ == "__main__":
    main()
