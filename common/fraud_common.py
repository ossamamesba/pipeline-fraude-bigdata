"""
Code partagé par les jobs Spark (batch et streaming) :
schéma des événements, parsing Kafka, chemins HDFS, configuration.
"""
import os

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (DoubleType, IntegerType, StringType,
                               StructField, StructType)

# ---- Configuration (surchargeable par variables d'environnement) ----------
HDFS = os.getenv("HDFS_URL", "hdfs://namenode:9000")
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "kafka:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "transactions")

RAW_PATH = f"{HDFS}/datalake/transactions"            # voie froide (Parquet)
KPI_PATH = f"{HDFS}/datalake/kpis"
MODEL_ROOT = f"{HDFS}/models/fraud_detection"           # modèles versionnés
CHECKPOINT_ROOT = f"{HDFS}/checkpoints"
PREDICTIONS_PATH = f"{HDFS}/datalake/predictions"   # sortie voie chaude

# ---- Schéma d'un événement "transaction" ---------------------------------
EVENT_SCHEMA = StructType([
    StructField("transaction_id", StringType()),
    StructField("event_time", StringType()),
    StructField("customer_id", StringType()),
    StructField("amount", DoubleType()),
    StructField("customer_avg_amount", DoubleType()),
    StructField("merchant_category", StringType()),
    StructField("channel", StringType()),
    StructField("country", StringType()),
    StructField("home_country", StringType()),
    StructField("distance_from_home_km", DoubleType()),
    StructField("card_present", IntegerType()),
    StructField("tx_count_24h", IntegerType()),
    StructField("is_fraud", IntegerType()),
])

CATEGORICAL = ["merchant_category", "channel"]
# Variables numériques disponibles AU MOMENT de la transaction
NUMERIC = ["amount", "log_amount", "amount_ratio", "distance_from_home_km",
           "card_present", "tx_count_24h", "is_foreign", "hour_of_day",
           "is_night", "day_of_week"]
LABEL = "is_fraud"

# Feature engineering intégré au pipeline ML (SQLTransformer) => appliqué
# à l'identique en batch et en streaming.
FEATURE_SQL = """
SELECT *,
       log1p(amount)                                   AS log_amount,
       amount / greatest(customer_avg_amount, 1.0)      AS amount_ratio,
       CASE WHEN country <> home_country THEN 1 ELSE 0 END AS is_foreign,
       hour(event_ts)                                  AS hour_of_day,
       CASE WHEN hour(event_ts) < 6 THEN 1 ELSE 0 END    AS is_night,
       dayofweek(event_ts)                             AS day_of_week
FROM __THIS__
"""


def get_spark(app_name: str) -> SparkSession:
    spark = (SparkSession.builder.appName(app_name)
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.shuffle.partitions", os.getenv("SHUFFLE_PARTITIONS", "8"))
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    return spark


def parse_kafka(df: DataFrame) -> DataFrame:
    """Transforme les messages Kafka (value JSON) en colonnes typées."""
    return (df.select(F.col("timestamp").alias("kafka_ts"),
                      F.from_json(F.col("value").cast("string"), EVENT_SCHEMA).alias("e"))
              .select("kafka_ts", "e.*")
              .withColumn("event_ts", F.to_timestamp("event_time"))
              .filter(F.col("transaction_id").isNotNull()))


def read_kafka_stream(spark: SparkSession, starting="earliest", max_offsets=20000):
    return (spark.readStream.format("kafka")
            .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
            .option("subscribe", KAFKA_TOPIC)
            .option("startingOffsets", starting)
            .option("maxOffsetsPerTrigger", max_offsets)
            .option("failOnDataLoss", "false")
            .load())
