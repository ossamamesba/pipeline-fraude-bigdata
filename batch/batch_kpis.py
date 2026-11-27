"""
ANALYSE BATCH (Spark SQL) : indicateurs historiques sur l'archive HDFS.

Lit les Parquet de HDFS, calcule des indicateurs métier avec Spark SQL,
les affiche et les sauvegarde dans HDFS (Parquet, /datalake/kpis/<indicateur>).
"""
import argparse

from fraud_common import KPI_PATH, RAW_PATH, get_spark

QUERIES = {
    # Vue globale
    "kpi_global": """
        SELECT COUNT(*)                         AS nb_transactions,
               SUM(is_fraud)                    AS nb_fraudes,
               ROUND(100*AVG(is_fraud), 3)      AS taux_fraude_pct,
               ROUND(SUM(amount), 2)            AS montant_total,
               ROUND(SUM(CASE WHEN is_fraud=1 THEN amount ELSE 0 END), 2) AS montant_fraude,
               COUNT(DISTINCT customer_id)      AS nb_clients,
               MIN(event_ts) AS debut, MAX(event_ts) AS fin
        FROM tx""",
    # Volume et fraude par jour
    "kpi_daily": """
        SELECT to_date(event_ts) AS jour, COUNT(*) AS nb_transactions,
               SUM(is_fraud) AS nb_fraudes, ROUND(100*AVG(is_fraud),3) AS taux_fraude_pct,
               ROUND(SUM(amount),2) AS montant_total
        FROM tx GROUP BY to_date(event_ts) ORDER BY jour""",
    # Fraude par catégorie de commerçant
    "kpi_category": """
        SELECT merchant_category, COUNT(*) AS nb_transactions, SUM(is_fraud) AS nb_fraudes,
               ROUND(100*AVG(is_fraud),3) AS taux_fraude_pct, ROUND(AVG(amount),2) AS montant_moyen
        FROM tx GROUP BY merchant_category ORDER BY taux_fraude_pct DESC""",
    # Fraude par canal
    "kpi_channel": """
        SELECT channel, COUNT(*) AS nb_transactions, SUM(is_fraud) AS nb_fraudes,
               ROUND(100*AVG(is_fraud),3) AS taux_fraude_pct
        FROM tx GROUP BY channel ORDER BY taux_fraude_pct DESC""",
    # Fraude par heure de la journée
    "kpi_hour": """
        SELECT hour(event_ts) AS heure, COUNT(*) AS nb_transactions, SUM(is_fraud) AS nb_fraudes,
               ROUND(100*AVG(is_fraud),3) AS taux_fraude_pct
        FROM tx GROUP BY hour(event_ts) ORDER BY heure""",
    # Fraude par pays de la transaction
    "kpi_country": """
        SELECT country, COUNT(*) AS nb_transactions, SUM(is_fraud) AS nb_fraudes,
               ROUND(100*AVG(is_fraud),3) AS taux_fraude_pct
        FROM tx GROUP BY country ORDER BY nb_fraudes DESC""",
    # Comparaison fraude / normal (connaissance extraite)
    "kpi_profile": """
        SELECT CASE WHEN is_fraud=1 THEN 'fraude' ELSE 'normale' END AS type,
               COUNT(*) AS nb, ROUND(AVG(amount),2) AS montant_moyen,
               ROUND(percentile_approx(amount, 0.5),2) AS montant_median,
               ROUND(AVG(amount/greatest(customer_avg_amount,1)),2) AS ratio_montant_moyen,
               ROUND(100*AVG(CASE WHEN country<>home_country THEN 1 ELSE 0 END),2) AS pct_etranger,
               ROUND(100*AVG(1-card_present),2) AS pct_carte_absente,
               ROUND(AVG(tx_count_24h),2) AS nb_tx_24h_moyen,
               ROUND(100*AVG(CASE WHEN hour(event_ts)<6 THEN 1 ELSE 0 END),2) AS pct_nuit
        FROM tx GROUP BY is_fraud""",
    # Clients les plus touchés
    "kpi_top_customers": """
        SELECT customer_id, COUNT(*) AS nb_transactions, SUM(is_fraud) AS nb_fraudes,
               ROUND(SUM(CASE WHEN is_fraud=1 THEN amount ELSE 0 END),2) AS montant_fraude
        FROM tx GROUP BY customer_id HAVING SUM(is_fraud) > 0
        ORDER BY nb_fraudes DESC, montant_fraude DESC LIMIT 20""",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=RAW_PATH)
    ap.add_argument("--output", default=KPI_PATH)
    args = ap.parse_args()

    spark = get_spark("batch-kpis")
    df = spark.read.parquet(args.input).dropDuplicates(["transaction_id"])
    df.createOrReplaceTempView("tx")
    print(f"Historique lu : {df.count()} transactions")

    for name, sql in QUERIES.items():
        res = spark.sql(sql)
        print(f"\n=== {name} ===")
        res.show(12, truncate=False)
        res.coalesce(1).write.mode("overwrite").parquet(f"{args.output}/{name}")
    spark.stop()


if __name__ == "__main__":
    main()
