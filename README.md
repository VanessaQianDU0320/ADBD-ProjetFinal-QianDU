# Détection de fraudes financières avec PySpark

**Auteur :** Qian DU — Master 2 Big Data, Université Paris 8  
**Cours :** Algorithmique distribuée pour le big data

## 1. Objectif

Comparer plusieurs méthodes de classification binaire sur des données de transactions financières volumineuses : régression logistique (LR), arbre de décision (CART) et forêt aléatoire (RF), ainsi qu'une baseline majoritaire.

Le projet étudie l'effet du prétraitement, de la pondération des classes, des hyperparamètres et du seuil de décision. Le traitement des données, l'entraînement et l'évaluation sont réalisés avec PySpark et Spark MLlib. Les graphiques sont construits avec Matplotlib à partir des résultats agrégés.

## 2. Jeu de données

- Source : [PaySim — Synthetic Financial Datasets for Fraud Detection](https://www.kaggle.com/ealaxi/paysim1/metadata).
- Licence indiquée par la source : CC BY-SA 4.0.
- Fichier : `PS_20174392719_1491204439457_log.csv`
- Dimensions : 6 362 620 transactions et 11 variables.
- Taille du fichier brut : environ 494 Mo.
- Transactions frauduleuses : 8 213 (0,1291 %).
- Variable cible : `isFraud`.

La séparation initiale est chronologique (seuil `step = 355`). Le jeu d'entraînement initial est ensuite séparé en entraînement et validation avec une graine fixée à 42.

| Jeu | Transactions | Fraudes |
|---|---:|---:|
| Entraînement initial | 5 113 884 | 3 963 |
| Entraînement effectif | 4 091 045 | 3 131 |
| Validation | 1 022 839 | 832 |
| Test indépendant | 1 248 736 | 4 250 |

## 3. Structure du projet

```text
Projet/
├── data/
│   ├── raw/
│   │   └── PS_20174392719_1491204439457_log.csv
│   └── processed/
│       ├── train/
│       └── test/
├── notebooks/
│   ├── 01_exploration.ipynb
│   ├── 02_preparation.ipynb
│   ├── 03_modelisation.ipynb
│   ├── 04_optimisation.ipynb
│   └── 05_visualisation.ipynb
├── src/
│   ├── __init__.py
│   └── utils.py
├── results/
│   ├── metrics/
│   └── figures/
│       ├── eda/
│       └── modelisation/
├── requirements.txt
└── README.md
```

Le module `src/utils.py` regroupe les fonctions communes de lecture, prétraitement, pondération, entraînement, optimisation, prédiction, évaluation et sauvegarde des résultats.

## 4. Prérequis techniques

Environnement utilisé :

- Python 3.12.9 (64 bits).
- Java OpenJDK Temurin 17.0.20.1 (64 bits).
- PySpark 3.5.9 et Hadoop 3.3.4.
- VS Code avec les extensions Python et Jupyter.
- Mode Spark local : `local[4]` ; mémoire du driver : 4 Go.

Java doit être installé séparément. Vérifier sa disponibilité avec `java -version`.

Depuis le répertoire racine du projet, sous Windows :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Si un environnement virtuel compatible existe déjà, il peut être réutilisé. Dans VS Code, sélectionner son interpréteur Python comme noyau des notebooks. Les dépendances Python et leurs versions sont précisées dans `requirements.txt`.

## 5. Exécution du projet

Télécharger et extraire le fichier CSV depuis la source PaySim, puis le placer dans `data/raw/`.

Ouvrir les notebooks dans l'ordre suivant. Les chemins relatifs supposent que le répertoire de travail du noyau est `notebooks/`.

| Notebook | Contenu |
|---|---|
| 01 — Exploration | Qualité des données, statistiques descriptives, déséquilibre des classes et analyse exploratoire. |
| 02 — Préparation | Sélection des variables, séparation chronologique et export Parquet du train/test. |
| 03 — Modélisation | Baseline, comparaison de LR, CART et RF, prétraitements Original, Standard et MinMax, avec et sans pondération. |
| 04 — Optimisation | Recherche d'hyperparamètres par TrainValidationSplit, sélection du seuil selon le F1, évaluation finale sur le Test, analyse des erreurs et importance des variables. |
| 05 — Visualisation | Lecture des CSV d'expérimentation et génération des figures récapitulatives. |

Les notebooks 03 et 04 nécessitent les fichiers Parquet produits à l'étape 02. Le notebook 04 charge également les résultats de l'étape 03. Le notebook 05 ne nécessite ni session Spark ni réentraînement si les résultats CSV sont déjà disponibles.

Exécuter chaque notebook depuis son premier Cell, puis passer au suivant. Fermer le noyau Spark précédent avant d'ouvrir le suivant pour éviter de cumuler les sessions et leur mémoire.

### Particularité Windows : export Parquet

Dans l'environnement Windows utilisé pour ce projet, l'écriture native Spark/Parquet a rencontré un problème lié aux bibliothèques Hadoop natives manquantes. La préparation a donc été exportée avec PySpark dans Google Colab, puis les fichiers ont été transférés dans `data/processed/train/` et `data/processed/test/`.

Si ces dossiers sont déjà fournis, ne pas réexécuter les derniers Cells d'écriture et de relecture de l'étape 02 sous Windows. Le module `utils.py` lit directement les fichiers `part-*.parquet`.

Pour recréer les fichiers, utiliser l'étape 02 dans un environnement Linux compatible avec Spark, ou les commandes suivantes dans Google Colab. Placer d'abord le CSV dans Google Drive sous `ADBD/raw/`.

```python
%pip install pyspark==3.5.9
```

```python
from google.colab import drive
from pyspark.sql import SparkSession, functions as F
import shutil

drive.mount("/content/drive")
spark = SparkSession.builder.appName("PaySim_Preparation").getOrCreate()

source = "/content/drive/MyDrive/ADBD/raw/PS_20174392719_1491204439457_log.csv"
df = spark.read.csv(source, header=True, inferSchema=True)

selected = df.select("step", "type", "amount", "oldbalanceOrg",
                     "oldbalanceDest", "isFraud")

for name, data in [
    ("train", selected.filter(F.col("step") <= 355)),
    ("test", selected.filter(F.col("step") > 355))
]:
    data.write.mode("overwrite").parquet(f"/content/processed/{name}")

shutil.make_archive("/content/processed", "zip", "/content/processed")
```

Télécharger `processed.zip`, puis extraire les dossiers `train` et `test` dans `Projet/data/processed/`. Vérifier les effectifs du train initial et du test. La disposition des partitions peut influer sur le découpage aléatoire ultérieur et les temps de calcul.

## 6. Protocole expérimental

- Encodage One-Hot de la variable `type` et assemblage des variables numériques avec Spark MLlib.
- Comparaison des données originales, de la standardisation et de la normalisation MinMax.
- Pondération inverse de la fréquence des classes à partir du jeu d'entraînement.
- Optimisation des hyperparamètres par TrainValidationSplit selon la PR AUC.
- Sélection du seuil de classification parmi 32 valeurs candidates selon le F1-score sur la validation.
- Évaluation finale des modèles et de la baseline sur le test indépendant, sans ajustement sur ce dernier.

Les indicateurs utilisés sont l'accuracy, la précision, le recall, le F1-score, la ROC AUC et la PR AUC. La PR AUC et le F1-score sont privilégiés en raison du fort déséquilibre des classes.

## 7. Résultats

Principaux résultats observés sur le jeu de test pour la configuration expérimentale actuelle :

| Modèle | Précision | Recall | F1 | ROC AUC | PR AUC |
|---|---:|---:|---:|---:|---:|
| Baseline | 0,0000 | 0,0000 | 0,0000 | 0,5000 | 0,0034 |
| LR | 0,9194 | 0,1558 | 0,2664 | 0,9327 | 0,1794 |
| CART | 0,9685 | 0,4480 | 0,6126 | 0,8635 | 0,7200 |
| RF | 0,7792 | 0,7226 | 0,7498 | 0,9944 | 0,7432 |

Les tableaux détaillés sont enregistrés dans `results/metrics/` (notamment `final_test_results.csv`, `optimization_results.csv` et `optimized_configs.json`). Les figures sont disponibles dans `results/figures/`.

Les temps d'entraînement et les temps totaux de recherche d'hyperparamètres sont distingués ; ils dépendent du matériel et de l'environnement d'exécution.

### Limite liée aux données

La fiche PaySim recommande de ne pas utiliser les variables de solde pour détecter les fraudes, en raison du fonctionnement du simulateur. La configuration actuelle conserve les deux soldes avant transaction (`oldbalanceOrg`, `oldbalanceDest`) mais exclut les soldes après transaction et `isFlaggedFraud`. Les résultats ci-dessus doivent donc être interprétés comme ceux de cette configuration expérimentale, sans présumer de leur validité en production. Une analyse de sensibilité excluant tous les soldes reste à effectuer pour mesurer l'influence de cette limitation.

## 8. Référence

Lopez-Rojas, E. A., Elmir, A. et Axelsson, S. (2016). *PaySim: A financial mobile money simulator for fraud detection*. EMSS 2016.
