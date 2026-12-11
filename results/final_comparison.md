| Модель | Параметры | PR-AUC | ROC-AUC | logloss | Точность (precision) | Полнота (recall) | Порог | Обучение, с (медиана) | Прогноз, с (медиана) | Полная цена подбора, с |
|---|---|---|---|---|---|---|---|---|---|---|
| Spark LR | regParam=2e-05, elasticNetParam=0, maxIter=100 | 0.6914 | 0.9675 | 0.1281 | 0.582 | 0.774 | 0.25 | 3.025 | 0.487 | не подбирался |
| SGD LR (наша) | lr=32.0, decay=0.01, l2=1e-05, batch=0.05, patience=6 | 0.6914 | 0.9675 | 0.1281 | 0.581 | 0.775 | 0.25 | 89.759 | 2.874 | 784.7 |
| Random Forest | numTrees=50, maxDepth=14, maxBins=64, minInstancesPerNode=10, bootstrap=True, subsamplingRate=0.1, featureSubsetStrategy=sqrt | 0.9700 | 0.9969 | 0.0422 | 0.879 | 0.910 | 0.4 | 423.823 | 12.866 | 3127.6 |
