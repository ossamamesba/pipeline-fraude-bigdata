"""
SPARK ML : entraînement, comparaison, tuning et sauvegarde du modèle de
détection de fraude (classification binaire).

Démarche (évaluation rigoureuse, sans fuite d'information) :
 1. Lecture de l'historique HDFS, dédoublonnage.
 2. Découpage TEMPOREL : 70 % plus anciens = train, 10 % suivants = validation,
    20 % plus récents = test (on simule "prédire le futur").
 3. Pré-traitements dans un Pipeline Spark ML (SQLTransformer, StringIndexer,
    OneHotEncoder, VectorAssembler, StandardScaler) -> ajustés sur le train
    uniquement (fit), puis appliqués tels quels aux autres jeux.
 4. Référence simple (règle métier) + 3 techniques ML :
    Régression logistique, Random Forest, Gradient-Boosted Trees.
 5. Tuning du meilleur modèle (grille d'hyper-paramètres évaluée sur la
    validation, métrique = aire sous la courbe Précision-Rappel), puis choix du
    seuil de décision qui maximise le F1 sur la validation.
 6. Évaluation finale sur le TEST : matrice de confusion, précision, rappel,
    F1, AUC-PR, AUC-ROC.
 7. Sauvegarde du PipelineModel complet (préparation + modèle + seuil) dans
    HDFS, versionné (vAAAAMMJJ_HHMMSS) + copie "latest" pour l'inférence.
"""
import argparse
import itertools
import json
import os
import time
from datetime import datetime, timezone

from pyspark.ml import Pipeline
from pyspark.ml.classification import (GBTClassifier, LogisticRegression,
                                       RandomForestClassifier)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import (OneHotEncoder, SQLTransformer, StandardScaler,
                                StringIndexer, VectorAssembler)
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from fraud_common import (CATEGORICAL, FEATURE_SQL, LABEL, MODEL_ROOT, NUMERIC,
                          RAW_PATH, get_spark)


# --------------------------------------------------------------------------
# Construction des pipelines
# --------------------------------------------------------------------------
def preparation_stages(scale: bool):
    stages = [SQLTransformer(statement=FEATURE_SQL)]
    idx_cols = [f"{c}_idx" for c in CATEGORICAL]
    ohe_cols = [f"{c}_ohe" for c in CATEGORICAL]
    stages.append(StringIndexer(inputCols=CATEGORICAL, outputCols=idx_cols,
                                handleInvalid="keep"))  # catégorie inconnue => classe "autre"
    stages.append(OneHotEncoder(inputCols=idx_cols, outputCols=ohe_cols, handleInvalid="keep"))
    stages.append(VectorAssembler(inputCols=NUMERIC + ohe_cols,
                                  outputCol="features_raw" if scale else "features",
                                  handleInvalid="keep"))
    if scale:
        stages.append(StandardScaler(inputCol="features_raw", outputCol="features",
                                     withMean=True, withStd=True))
    return stages


def make_classifier(kind: str, params: dict):
    common = dict(featuresCol="features", labelCol=LABEL, weightCol="weight", seed=42)
    if kind == "logistic_regression":
        common.pop("seed")
        return LogisticRegression(**common, **params)
    if kind == "random_forest":
        return RandomForestClassifier(**common, **params)
    if kind == "gbt":
        return GBTClassifier(**common, **params)
    raise ValueError(kind)


DEFAULT_PARAMS = {
    "logistic_regression": {"maxIter": 100, "regParam": 0.01, "elasticNetParam": 0.0},
    "random_forest": {"numTrees": 100, "maxDepth": 8},
    "gbt": {"maxIter": 50, "maxDepth": 5, "stepSize": 0.1},
}

# Mode rapide (--fast) : modeles plus legers, pour une machine portable.
FAST_PARAMS = {
    "logistic_regression": {"maxIter": 50, "regParam": 0.01, "elasticNetParam": 0.0},
    "random_forest": {"numTrees": 40, "maxDepth": 8},
    "gbt": {"maxIter": 25, "maxDepth": 5, "stepSize": 0.2},
}

# Grilles de tuning (paramètres spécifiques à chaque technique)
GRIDS = {
    "logistic_regression": {"regParam": [0.001, 0.01, 0.1], "elasticNetParam": [0.0, 0.5]},
    "random_forest": {"numTrees": [50, 150], "maxDepth": [8, 12, 16]},
    "gbt": {"maxDepth": [3, 5, 7], "stepSize": [0.1, 0.2]},
}

# Grilles reduites a 3 combinaisons (--fast)
FAST_GRIDS = {
    "logistic_regression": {"regParam": [0.001, 0.01, 0.1]},
    "random_forest": {"maxDepth": [6, 10, 14]},
    "gbt": {"maxDepth": [3, 5, 7]},
}

LABELS_FR = {"logistic_regression": "Régression logistique",
             "random_forest": "Random Forest", "gbt": "Gradient-Boosted Trees"}


def build_pipeline(kind, params):
    return Pipeline(stages=preparation_stages(scale=(kind == "logistic_regression"))
                    + [make_classifier(kind, params)])


# --------------------------------------------------------------------------
# Évaluation
# --------------------------------------------------------------------------
def add_proba(pred_df):
    return pred_df.withColumn("p_fraud", vector_to_array("probability")[1])


def metrics_at(pred_df, threshold):
    """Matrice de confusion + précision/rappel/F1 pour un seuil donné."""
    d = pred_df.select(F.col(LABEL).alias("y"),
                       (F.col("p_fraud") >= threshold).cast("int").alias("yhat"))
    c = d.groupBy().agg(
        F.sum(((F.col("y") == 1) & (F.col("yhat") == 1)).cast("int")).alias("tp"),
        F.sum(((F.col("y") == 0) & (F.col("yhat") == 1)).cast("int")).alias("fp"),
        F.sum(((F.col("y") == 1) & (F.col("yhat") == 0)).cast("int")).alias("fn"),
        F.sum(((F.col("y") == 0) & (F.col("yhat") == 0)).cast("int")).alias("tn"),
    ).first().asDict()
    return confusion_to_metrics(c)


def confusion_to_metrics(c):
    tp, fp, fn, tn = (int(c[k] or 0) for k in ("tp", "fp", "fn", "tn"))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = (tp + tn) / max(tp + fp + fn + tn, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(prec, 4),
            "recall": round(rec, 4), "f1": round(f1, 4), "accuracy": round(acc, 4)}


def auc_scores(pred_df):
    pr = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="rawPrediction",
                                       metricName="areaUnderPR").evaluate(pred_df)
    roc = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="rawPrediction",
                                        metricName="areaUnderROC").evaluate(pred_df)
    return {"auc_pr": round(pr, 4), "auc_roc": round(roc, 4)}


def best_threshold(pred_df):
    """Seuil qui maximise le F1 (choisi sur la VALIDATION uniquement)."""
    best = (0.5, -1.0)
    for t in [x / 100 for x in range(5, 96, 5)]:
        f1 = metrics_at(pred_df, t)["f1"]
        if f1 > best[1]:
            best = (t, f1)
    return best[0]


def feature_importances(model, transformed_df):
    clf = model.stages[-1]
    if not hasattr(clf, "featureImportances"):
        coefs = clf.coefficients.toArray()
        values = [abs(float(v)) for v in coefs]
    else:
        values = [float(v) for v in clf.featureImportances.toArray()]
    meta = transformed_df.schema["features"].metadata.get("ml_attr", {}).get("attrs", {})
    names = {}
    for group in meta.values():
        for a in group:
            names[a["idx"]] = a["name"]
    rows = [(names.get(i, f"f{i}"), v) for i, v in enumerate(values)]
    total = sum(v for _, v in rows) or 1.0
    rows = sorted(((n, round(v / total, 4)) for n, v in rows), key=lambda r: -r[1])
    return rows[:15]


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=RAW_PATH)
    ap.add_argument("--model-root", default=MODEL_ROOT)
    ap.add_argument("--results-dir", default=os.getenv("RESULTS_DIR", "/opt/app/docs/results"))
    ap.add_argument("--fast", action="store_true",
                    help="modeles allages et grille reduite (machine portable)")
    ap.add_argument("--sample", type=float, default=1.0,
                    help="fraction de l'historique a utiliser, ex. 0.5")
    args = ap.parse_args()

    spark = get_spark("train-fraud-model")
    t_start = time.time()
    params_by_kind = FAST_PARAMS if args.fast else DEFAULT_PARAMS
    grids = FAST_GRIDS if args.fast else GRIDS
    if args.fast:
        print("Mode rapide active : modeles allages, grille de 3 combinaisons.")

    df = (spark.read.parquet(args.input)
          .dropDuplicates(["transaction_id"])
          .withColumn("event_ts", F.col("event_ts").cast("timestamp"))
          .filter(F.col(LABEL).isNotNull()))
    if args.sample < 1.0:
        df = df.sample(fraction=args.sample, seed=42)
        print(f"Echantillon utilise : {args.sample:.0%} de l'historique")

    # ---- 1. Découpage temporel 70 / 10 / 20 -----------------------------
    ts = F.col("event_ts").cast("long")
    q70, q80 = df.select(ts.alias("t")).approxQuantile("t", [0.7, 0.8], 0.001)
    train = df.filter(ts < q70)
    valid = df.filter((ts >= q70) & (ts < q80))
    test = df.filter(ts >= q80)

    # Poids de classe calculés sur le TRAIN uniquement (déséquilibre ~2-3 % de fraudes)
    n_train = train.count()
    n_pos = train.filter(F.col(LABEL) == 1).count()
    w_pos, w_neg = n_train / (2.0 * n_pos), n_train / (2.0 * (n_train - n_pos))
    train = train.withColumn("weight", F.when(F.col(LABEL) == 1, w_pos).otherwise(w_neg)).cache()
    valid, test = valid.cache(), test.cache()
    split_info = {
        "train": n_train, "train_fraudes": n_pos,
        "validation": valid.count(), "validation_fraudes": valid.filter(F.col(LABEL) == 1).count(),
        "test": test.count(), "test_fraudes": test.filter(F.col(LABEL) == 1).count(),
        "coupure_train_valid": datetime.fromtimestamp(q70, timezone.utc).isoformat(),
        "coupure_valid_test": datetime.fromtimestamp(q80, timezone.utc).isoformat(),
        "poids_fraude": round(w_pos, 3), "poids_normal": round(w_neg, 3),
    }
    print("Découpage :", json.dumps(split_info, indent=2))

    results = {"split": split_info, "comparison": [], "tuning": []}

    # ---- 2. Référence simple : règle métier ----------------------------
    # "montant > 3x la moyenne du client ET (étranger OU carte absente)"
    rule = (test.withColumn("p_fraud", (
        (F.col("amount") / F.greatest(F.col("customer_avg_amount"), F.lit(1.0)) > 3) &
        ((F.col("country") != F.col("home_country")) | (F.col("card_present") == 0))
    ).cast("double")))
    m = metrics_at(rule, 0.5)
    m.update({"model": "baseline_regle", "nom": "Référence : règle métier", "seuil": None,
              "auc_pr": None, "auc_roc": None, "train_s": 0})
    results["comparison"].append(m)
    print("Baseline :", m)

    # ---- 3. Comparaison des 3 techniques (paramètres par défaut) -------
    fitted = {}
    for kind, params in params_by_kind.items():
        t0 = time.time()
        model = build_pipeline(kind, params).fit(train)
        dt = round(time.time() - t0, 1)
        pv = add_proba(model.transform(valid))
        pt = add_proba(model.transform(test))
        mv = auc_scores(pv)
        mt = metrics_at(pt, 0.5)
        mt.update(auc_scores(pt))
        mt.update({"model": kind, "nom": LABELS_FR[kind], "seuil": 0.5, "train_s": dt,
                   "valid_auc_pr": mv["auc_pr"], "params": params})
        results["comparison"].append(mt)
        fitted[kind] = (model, mv["auc_pr"])
        print(f"{kind}: valid AUC-PR={mv['auc_pr']}  test={mt}")

    # ---- 4. Tuning du meilleur modèle (choisi sur la validation) -------
    best_kind = max(fitted, key=lambda k: fitted[k][1])
    grid = grids[best_kind]
    print(f"\nTuning de {best_kind} - grille : {grid}")
    best = None
    for combo in itertools.product(*grid.values()):
        params = dict(params_by_kind[best_kind])
        params.update(dict(zip(grid.keys(), combo)))
        t0 = time.time()
        model = build_pipeline(best_kind, params).fit(train)
        pv = add_proba(model.transform(valid))
        score = auc_scores(pv)
        row = {"params": {k: params[k] for k in grid}, **score,
               "f1_seuil_0.5": metrics_at(pv, 0.5)["f1"], "train_s": round(time.time() - t0, 1)}
        results["tuning"].append(row)
        print("  ", row)
        if best is None or score["auc_pr"] > best[1]:
            best = (model, score["auc_pr"], params)
    model, _, best_params = best

    # Seuil de décision optimisé sur la validation
    pv = add_proba(model.transform(valid))
    thr = best_threshold(pv)
    model.stages[-1].setThresholds([1.0 - thr, thr])  # => prédiction = 1 si p_fraud >= seuil

    # ---- 5. Évaluation finale sur le test -------------------------------
    pred_test = add_proba(model.transform(test))
    final = metrics_at(pred_test, thr)
    final.update(auc_scores(pred_test))
    final.update({"model": f"{best_kind}_tuned", "nom": f"{LABELS_FR[best_kind]} (réglé)",
                  "seuil": thr, "params": best_params})
    # Contrôle : la colonne prediction du modèle sauvegardé applique bien le seuil
    check = pred_test.filter(F.col("prediction") != (F.col("p_fraud") >= thr).cast("double")).count()
    print(f"Contrôle cohérence seuil : {check} écart(s)")
    results["comparison"].append(final)
    results["best_model"] = final
    results["feature_importance"] = feature_importances(model, pred_test)

    # Courbe précision/rappel selon le seuil (pour l'interprétation)
    results["threshold_curve"] = [
        {"seuil": t, **{k: v for k, v in metrics_at(pred_test, t).items()
                        if k in ("precision", "recall", "f1", "fp", "fn")}}
        for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]]

    # Exemples d'erreurs pour l'analyse des faux positifs / faux négatifs
    cols = ["transaction_id", "amount", "customer_avg_amount", "merchant_category", "channel",
            "country", "home_country", "card_present", "tx_count_24h", "hour_of_day", "p_fraud"]
    results["false_positives"] = [r.asDict() for r in pred_test.filter(
        (F.col(LABEL) == 0) & (F.col("prediction") == 1)).orderBy(F.desc("p_fraud"))
        .select(*cols).limit(10).collect()]
    results["false_negatives"] = [r.asDict() for r in pred_test.filter(
        (F.col(LABEL) == 1) & (F.col("prediction") == 0)).orderBy("p_fraud")
        .select(*cols).limit(10).collect()]

    # ---- 6. Sauvegarde versionnée --------------------------------------
    version = datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")
    results["version"] = version
    results["duree_totale_s"] = round(time.time() - t_start, 1)
    model.write().overwrite().save(f"{args.model_root}/{version}")
    model.write().overwrite().save(f"{args.model_root}/latest")
    meta = json.dumps(results, default=str, ensure_ascii=False)
    spark.sparkContext.parallelize([meta], 1).saveAsTextFile(f"{args.model_root}/{version}_metrics")
    print(f"\nModèle sauvegardé : {args.model_root}/{version} (+ latest)")

    os.makedirs(args.results_dir, exist_ok=True)
    with open(os.path.join(args.results_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str, ensure_ascii=False)

    print(json.dumps(results["best_model"], indent=2, default=str))
    spark.stop()


if __name__ == "__main__":
    main()
