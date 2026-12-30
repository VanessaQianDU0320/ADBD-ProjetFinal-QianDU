"""Fonctions communes du projet PaySim."""

import csv
import time
from pathlib import Path

from pyspark import StorageLevel
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer, OneHotEncoder, VectorAssembler,
    StandardScaler, MinMaxScaler
)
from pyspark.ml.classification import (
    LogisticRegression, DecisionTreeClassifier, RandomForestClassifier
)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import (
    ParamGridBuilder,
    TrainValidationSplit
)


def load_parquet_splits(spark, processed_path):
    """Charge les fichiers Parquet train et test."""
    processed_path = Path(processed_path).resolve()
    train_files = sorted((processed_path / "train").glob("*.parquet"))
    test_files = sorted((processed_path / "test").glob("*.parquet"))

    if not train_files or not test_files:
        raise FileNotFoundError("Fichiers Parquet train ou test introuvables")

    # Lecture directe des fichiers (compatible avec le chemin Windows)
    train_full = spark.read.parquet(*[p.as_posix() for p in train_files])
    test_df = spark.read.parquet(*[p.as_posix() for p in test_files])
    return train_full, test_df


def dataset_stats(name, data, target_col="isFraud"):
    stats = data.agg(
        F.count("*").alias("total"),
        F.sum(target_col).alias("frauds")
    ).first()

    print(
        name,
        "- Total :", stats["total"],
        "- Fraudes :", stats["frauds"],
        "- Taux :", round(stats["frauds"] / stats["total"] * 100, 4), "%"
    )


def add_class_weights(train_df, target_col="isFraud"):
    """Calcule les poids des classes à partir du train."""
    class_counts = {
        row[target_col]: row["count"]
        for row in train_df.groupBy(target_col).count().collect()
    }
    total_train = sum(class_counts.values())
    weight_0 = total_train / (2 * class_counts[0])
    weight_1 = total_train / (2 * class_counts[1])

    train_weighted = train_df.withColumn(
        "classWeight",
        F.when(F.col(target_col) == 1, weight_1).otherwise(weight_0)
    )
    return train_weighted, weight_0, weight_1


# Construction des étapes de prétraitement
def build_preprocessing(method, numerical_cols):

    indexer = StringIndexer(
        inputCol="type",
        outputCol="type_idx",
        handleInvalid="keep"
    )

    encoder = OneHotEncoder(
        inputCol="type_idx",
        outputCol="type_ohe",
        dropLast=False
    )

    numeric_assembler = VectorAssembler(
        inputCols=numerical_cols,
        outputCol="numeric_features"
    )

    stages = [indexer, encoder, numeric_assembler]

    # Standardisation
    if method == "Standard":
        scaler = StandardScaler(
            inputCol="numeric_features",
            outputCol="scaled_features",
            withMean=True,
            withStd=True
        )
        stages.append(scaler)
        numeric_output = "scaled_features"

    # Normalisation MinMax
    elif method == "MinMax":
        scaler = MinMaxScaler(
            inputCol="numeric_features",
            outputCol="scaled_features"
        )
        stages.append(scaler)
        numeric_output = "scaled_features"

    # Données sans mise à l'échelle
    elif method == "Original":
        numeric_output = "numeric_features"

    else:
        raise ValueError("Méthode inconnue")

    # Assemblage final des variables
    assembler = VectorAssembler(
        inputCols=[numeric_output, "type_ohe"],
        outputCol="features"
    )

    stages.append(assembler)

    return stages


# Construction des modèles de classification
def build_model(model_name, weighted=True, target_col="isFraud"):

    params = {
        "featuresCol": "features",
        "labelCol": target_col
    }

    if weighted:
        params["weightCol"] = "classWeight"

    if model_name == "LR":
        return LogisticRegression(
            **params,
            maxIter=50,
            regParam=0.01,
            standardization=False
        )

    elif model_name == "CART":
        return DecisionTreeClassifier(
            **params,
            maxDepth=5,
            maxBins=32,
            seed=42
        )

    elif model_name == "RF":
        return RandomForestClassifier(
            **params,
            numTrees=20,
            maxDepth=5,
            maxBins=32,
            seed=42
        )

    else:
        raise ValueError("Modèle inconnu")


# Calcul des métriques de classification
def evaluate_model(predictions, target_col="isFraud"):

    stats = predictions.agg(
        F.sum(F.when(
            (F.col(target_col) == 1) & (F.col("prediction") == 1),
            1
        ).otherwise(0)).alias("TP"),

        F.sum(F.when(
            (F.col(target_col) == 0) & (F.col("prediction") == 0),
            1
        ).otherwise(0)).alias("TN"),

        F.sum(F.when(
            (F.col(target_col) == 0) & (F.col("prediction") == 1),
            1
        ).otherwise(0)).alias("FP"),

        F.sum(F.when(
            (F.col(target_col) == 1) & (F.col("prediction") == 0),
            1
        ).otherwise(0)).alias("FN")
    ).first()

    tp = stats["TP"]
    tn = stats["TN"]
    fp = stats["FP"]
    fn = stats["FN"]

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0.0
    )

    roc_auc = BinaryClassificationEvaluator(
        labelCol=target_col,
        rawPredictionCol="fraud_score",
        metricName="areaUnderROC"
    ).evaluate(predictions)

    pr_auc = BinaryClassificationEvaluator(
        labelCol=target_col,
        rawPredictionCol="fraud_score",
        metricName="areaUnderPR"
    ).evaluate(predictions)

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn
    }


# Entraînement et évaluation d'une configuration
def run_experiment(
    model_name, preprocessing, weighted=True, *,
    train_weighted, valid_df, numerical_cols, target_col="isFraud"
):

    stages = build_preprocessing(preprocessing, numerical_cols)

    model = build_model(
        model_name,
        weighted=weighted,
        target_col=target_col
    )

    pipeline = Pipeline(stages=stages + [model])

    training_data = (
        train_weighted
        if weighted
        else train_weighted.drop("classWeight")
    )

    # Mesure du temps d'entraînement
    start_time = time.perf_counter()

    fitted_model = pipeline.fit(training_data)

    training_time = time.perf_counter() - start_time

    # Prédictions sur le jeu de validation
    predictions = fitted_model.transform(valid_df).select(
        target_col,
        "prediction",
        vector_to_array("probability")[1].alias("fraud_score")
    )

    predictions.persist(StorageLevel.MEMORY_AND_DISK)

    try:
        metrics = evaluate_model(predictions, target_col)
    finally:
        predictions.unpersist()

    return {
        "Model": model_name,
        "Preprocessing": preprocessing,
        "Weighted": weighted,
        "Training_Time": training_time,
        **metrics
    }


def save_results(results, filename, metrics_path):
    metrics_path = Path(metrics_path)
    metrics_path.mkdir(parents=True, exist_ok=True)

    with open(
        metrics_path / filename,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)


# Construction des grilles d'hyperparamètres
def build_param_grid(model_name, model):

    grid = ParamGridBuilder()

    if model_name == "LR":

        grid.addGrid(
            model.regParam,
            [0.001, 0.01, 0.1]
        )

        grid.addGrid(
            model.elasticNetParam,
            [0.0, 0.5]
        )

    elif model_name == "CART":

        grid.addGrid(
            model.maxDepth,
            [5, 8]
        )

        grid.addGrid(
            model.maxBins,
            [32, 64]
        )

    elif model_name == "RF":

        grid.addGrid(
            model.numTrees,
            [20, 40]
        )

        grid.addGrid(
            model.maxDepth,
            [5, 8]
        )

    else:
        raise ValueError("Modèle inconnu")

    return grid.build()

# Optimisation des hyperparamètres
def tune_model(
    model_name,
    preprocessing,
    weighted,
    train_weighted,
    valid_df,
    numerical_cols,
    target_col="isFraud"
):

    # Construction du pipeline
    stages = build_preprocessing(
        preprocessing,
        numerical_cols
    )

    model = build_model(
        model_name,
        weighted=weighted,
        target_col=target_col
    )

    pipeline = Pipeline(
        stages=stages + [model]
    )

    # Grille d'hyperparamètres
    param_grid = build_param_grid(
        model_name,
        model
    )

    # Métrique de sélection
    evaluator = BinaryClassificationEvaluator(
        labelCol=target_col,
        rawPredictionCol="probability",
        metricName="areaUnderPR"
    )

    # Données d'entraînement
    training_data = (
        train_weighted
        if weighted
        else train_weighted.drop("classWeight")
    )

    # Recherche des meilleurs paramètres
    tvs = TrainValidationSplit(
        estimator=pipeline,
        estimatorParamMaps=param_grid,
        evaluator=evaluator,
        trainRatio=0.8,
        seed=42,
        parallelism=1
    )

    start_time = time.perf_counter()

    tuned_model = tvs.fit(training_data)

    tuning_time = time.perf_counter() - start_time

    best_model = tuned_model.bestModel

    # Identification des meilleurs paramètres
    best_index = max(
        range(len(tuned_model.validationMetrics)),
        key=lambda i: tuned_model.validationMetrics[i]
    )

    best_params = {
        param.name: value
        for param, value in param_grid[best_index].items()
    }

    # Évaluation sur le jeu de validation
    predictions = best_model.transform(valid_df).select(
        target_col,
        "prediction",
        vector_to_array("probability")[1].alias("fraud_score")
    )

    predictions.persist(StorageLevel.MEMORY_AND_DISK)

    try:
        metrics = evaluate_model(
            predictions,
            target_col
        )
    finally:
        predictions.unpersist()

    return best_model, best_params, tuning_time, metrics


# Recherche du meilleur seuil de classification
def optimize_threshold(
    fitted_model,
    validation_data,
    thresholds,
    target_col="isFraud"
):

    scores = fitted_model.transform(validation_data).select(
        target_col,
        vector_to_array("probability")[1].alias("fraud_score")
    )

    expressions = [
        F.count("*").alias("total"),
        F.sum(F.col(target_col)).alias("positives")
    ]

    # Calcul des TP et FP pour chaque seuil
    for i, threshold in enumerate(thresholds):

        predicted_positive = F.col("fraud_score") > threshold

        expressions.extend([
            F.sum(
                F.when(
                    predicted_positive & (F.col(target_col) == 1),
                    1
                ).otherwise(0)
            ).alias(f"TP_{i}"),

            F.sum(
                F.when(
                    predicted_positive & (F.col(target_col) == 0),
                    1
                ).otherwise(0)
            ).alias(f"FP_{i}")
        ])

    stats = scores.agg(*expressions).first()

    results = []

    for i, threshold in enumerate(thresholds):

        tp = stats[f"TP_{i}"]
        fp = stats[f"FP_{i}"]
        fn = stats["positives"] - tp
        tn = stats["total"] - tp - fp - fn

        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0.0
        )

        results.append({
            "Threshold": threshold,
            "Accuracy": (tp + tn) / stats["total"],
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn
        })

    return results


# Prédiction avec un seuil personnalisé
def predict_with_threshold(
    fitted_model,
    data,
    threshold
):

    predictions = fitted_model.transform(data)

    predictions = predictions.withColumn(
        "fraud_score",
        vector_to_array("probability")[1]
    )

    predictions = predictions.withColumn(
        "prediction",
        (F.col("fraud_score") > threshold).cast("double")
    )

    return predictions