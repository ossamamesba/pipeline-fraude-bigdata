"""
Generation des figures du rapport a partir des resultats du pipeline.

Sources lues :
  - docs/results/metrics.json  (produit par batch/train_model.py)
  - HDFS /datalake/kpis/*      (produit par batch/batch_kpis.py)

Figures ecrites dans docs/results/figures/ :
  1. fig1_fraude_par_categorie.png   taux de fraude par categorie de commercant
  2. fig2_fraude_par_canal_heure.png taux de fraude par canal et par heure
  3. fig3_comparaison_modeles.png    precision / rappel / F1 des modeles compares
  4. fig4_courbe_seuil.png           precision et rappel selon le seuil de decision
  5. fig5_importance_variables.png   importance des variables du modele retenu

Lancement (depuis le conteneur spark-master, matplotlib requis) :
    pip install matplotlib
    spark-submit --master spark://spark-master:7077 \
        --py-files /opt/app/common/fraud_common.py /opt/app/batch/make_charts.py
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")           # pas d'affichage : on ecrit des fichiers
import matplotlib.pyplot as plt

from fraud_common import KPI_PATH, get_spark

GRIS = "#9aa0a6"
BLEU = "#1a73e8"
ROUGE = "#d93025"


def style(ax, titre, xlabel=None, ylabel=None):
    ax.set_title(titre, fontsize=12, fontweight="bold", loc="left", pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_categorie(spark, kpi_path, out):
    rows = (spark.read.parquet(f"{kpi_path}/kpi_category")
            .orderBy("taux_fraude_pct").collect())
    noms = [r["merchant_category"] for r in rows]
    taux = [float(r["taux_fraude_pct"]) for r in rows]
    couleurs = [BLEU if t >= sorted(taux)[-3] else GRIS for t in taux]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(noms, taux, color=couleurs, height=0.65)
    for n, t in zip(noms, taux):
        ax.text(t + 0.3, n, f"{t:.1f} %".replace(".", ","), va="center", fontsize=9)
    style(ax, "Taux de fraude par categorie de commercant", "Taux de fraude (%)")
    ax.set_xlim(0, max(taux) * 1.18)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"ecrit : {out}")


def fig_canal_heure(spark, kpi_path, out):
    canal = spark.read.parquet(f"{kpi_path}/kpi_channel").orderBy("taux_fraude_pct").collect()
    heure = spark.read.parquet(f"{kpi_path}/kpi_hour").orderBy("heure").collect()

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    noms = [r["channel"] for r in canal]
    taux = [float(r["taux_fraude_pct"]) for r in canal]
    a1.barh(noms, taux, color=[BLEU if t > 5 else GRIS for t in taux], height=0.6)
    for n, t in zip(noms, taux):
        a1.text(t + 0.15, n, f"{t:.1f} %".replace(".", ","), va="center", fontsize=9)
    style(a1, "Par canal de paiement", "Taux de fraude (%)")
    a1.set_xlim(0, max(taux) * 1.2)

    h = [int(r["heure"]) for r in heure]
    t = [float(r["taux_fraude_pct"]) for r in heure]
    a2.bar(h, t, color=[BLEU if x < 6 else GRIS for x in h], width=0.75)
    style(a2, "Par heure de la journee", "Heure (UTC)", "Taux de fraude (%)")
    a2.set_xticks(range(0, 24, 2))
    a2.annotate("0 h - 5 h : la fraude triple", xy=(2.5, max(t)), xytext=(7, max(t) * 0.97),
                fontsize=9, color=BLEU,
                arrowprops=dict(arrowstyle="->", color=BLEU, linewidth=1))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"ecrit : {out}")


def fig_modeles(metrics, out):
    comp = metrics["comparison"]
    noms = [r["nom"].replace(" (", "\n(") for r in comp]
    x = range(len(comp))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    largeur = 0.26
    for i, (cle, lib, coul) in enumerate([("precision", "Precision", BLEU),
                                          ("recall", "Rappel", GRIS),
                                          ("f1", "F1", ROUGE)]):
        vals = [float(r[cle]) for r in comp]
        pos = [p + (i - 1) * largeur for p in x]
        ax.bar(pos, vals, largeur, label=lib, color=coul)
        for p, v in zip(pos, vals):
            ax.text(p, v + 0.015, f"{v:.2f}".replace(".", ","), ha="center", fontsize=7.5)
    style(ax, "Comparaison des modeles sur le jeu de test", ylabel="Score")
    ax.set_xticks(list(x))
    ax.set_xticklabels(noms, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9, frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"ecrit : {out}")


def fig_seuil(metrics, out):
    courbe = metrics["threshold_curve"]
    seuils = [float(r["seuil"]) for r in courbe]
    prec = [float(r["precision"]) for r in courbe]
    rapp = [float(r["recall"]) for r in courbe]
    retenu = float(metrics["best_model"]["seuil"])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(seuils, prec, "-o", color=BLEU, linewidth=2, markersize=4, label="Precision")
    ax.plot(seuils, rapp, "--o", color=GRIS, linewidth=2, markersize=4, label="Rappel")
    ax.axvline(retenu, color=ROUGE, linestyle=":", linewidth=1.5)
    ax.text(retenu, 1.02, f"seuil retenu {retenu:.2f}".replace(".", ","),
            ha="right", fontsize=9, color=ROUGE, fontweight="bold")
    style(ax, "Precision et rappel selon le seuil de decision",
          "Seuil applique a la probabilite de fraude", "Score")
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"ecrit : {out}")


def fig_importance(metrics, out, n=10):
    items = metrics["feature_importance"][:n][::-1]
    noms = [i[0] for i in items]
    vals = [float(i[1]) * 100 for i in items]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(noms, vals, color=[BLEU if v >= sorted(vals)[-3] else GRIS for v in vals], height=0.65)
    for nom, v in zip(noms, vals):
        ax.text(v + max(vals) * 0.01, nom, f"{v:.1f} %".replace(".", ","), va="center", fontsize=9)
    style(ax, "Variables les plus importantes du modele retenu", "Part de l'importance (%)")
    ax.set_xlim(0, max(vals) * 1.18)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"ecrit : {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=os.getenv("RESULTS_DIR", "/opt/app/docs/results"))
    ap.add_argument("--kpi-path", default=KPI_PATH)
    args = ap.parse_args()

    figures = os.path.join(args.results_dir, "figures")
    os.makedirs(figures, exist_ok=True)

    with open(os.path.join(args.results_dir, "metrics.json"), encoding="utf-8") as f:
        metrics = json.load(f)

    spark = get_spark("make-charts")
    fig_categorie(spark, args.kpi_path, f"{figures}/fig1_fraude_par_categorie.png")
    fig_canal_heure(spark, args.kpi_path, f"{figures}/fig2_fraude_par_canal_heure.png")
    spark.stop()

    fig_modeles(metrics, f"{figures}/fig3_comparaison_modeles.png")
    fig_seuil(metrics, f"{figures}/fig4_courbe_seuil.png")
    fig_importance(metrics, f"{figures}/fig5_importance_variables.png")
    print(f"\n5 figures ecrites dans {figures}")


if __name__ == "__main__":
    main()
