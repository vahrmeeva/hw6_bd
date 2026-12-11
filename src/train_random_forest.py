"""Обучение и оценка RandomForestClassifier (Spark MLlib)."""
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.functions import vector_to_array


def fit_forest(train, params, seed=42):
    rf = RandomForestClassifier(featuresCol="features", labelCol="label", seed=seed, **params)
    return rf.fit(train)


def score_forest(model, df):
    """DataFrame(label, prob): вероятность класса 1."""
    return model.transform(df).select(
        "label", vector_to_array("probability")[1].alias("prob"))


def forest_info(model, feature_names):
    trees = model.trees
    return {
        "num_trees": model.getNumTrees,
        "max_depth_actual": max(t.depth for t in trees),
        "mean_depth": sum(t.depth for t in trees) / len(trees),
        "total_nodes": model.totalNumNodes,
        "feature_importances": dict(
            zip(feature_names, model.featureImportances.toArray().tolist())),
    }