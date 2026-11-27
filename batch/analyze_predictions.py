"""
Analyse (Spark SQL) des prédictions produites par la voie chaude.

Relit /datalake/predictions dans HDFS et mesure la qualité du modèle "en
production" (labels réels arrivés a posteriori) ainsi que la latence observée.
"""
from fraud_common import PREDICTIONS_PATH, get_spark

spark = get_spark("analyze-predictions")
spark.read.parquet(PREDICTIONS_PATH).dropDuplicates(["transaction_id"]).createOrReplaceTempView("p")

print("=== Matrice de confusion (flux temps réel) ===")
spark.sql("""
  SELECT label_reel, prediction, COUNT(*) AS nb FROM p
  GROUP BY label_reel, prediction ORDER BY label_reel, prediction""").show()

print("=== Précision / rappel / F1 temps réel ===")
spark.sql("""
  WITH c AS (SELECT SUM(CASE WHEN prediction=1 AND label_reel=1 THEN 1 ELSE 0 END) tp,
                    SUM(CASE WHEN prediction=1 AND label_reel=0 THEN 1 ELSE 0 END) fp,
                    SUM(CASE WHEN prediction=0 AND label_reel=1 THEN 1 ELSE 0 END) fn,
                    COUNT(*) n FROM p)
  SELECT n, tp, fp, fn, ROUND(tp/(tp+fp),3) AS precision, ROUND(tp/(tp+fn),3) AS rappel,
         ROUND(2*tp/(2*tp+fp+fn),3) AS f1 FROM c""").show()

print("=== Latence Kafka -> prédiction (secondes) ===")
spark.sql("""
  SELECT ROUND(AVG(latency_s),2) moyenne, ROUND(percentile_approx(latency_s,0.5),2) mediane,
         ROUND(percentile_approx(latency_s,0.95),2) p95, ROUND(MAX(latency_s),2) max FROM p""").show()

print("=== Alertes par catégorie ===")
spark.sql("""
  SELECT merchant_category, COUNT(*) nb_tx, SUM(prediction) nb_alertes,
         ROUND(AVG(fraud_probability),3) proba_moy FROM p
  GROUP BY merchant_category ORDER BY nb_alertes DESC""").show()
spark.stop()
