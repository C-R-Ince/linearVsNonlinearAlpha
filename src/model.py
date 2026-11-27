import numpy as np
import pandas as pd
import logging
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

import config
import log


def run(df, k, featureCols, models):
    resultsList = []

    for trainDf, testDf in walkForwardIndex(df):
        X_train = trainDf[featureCols]
        X_test = testDf[featureCols]
        y_train = trainDf["returns"]

        stepDf = pd.DataFrame(index=testDf.index)
        stepDf["returns"] = testDf["returns"]

        for task in models:
            preds = runModel(
                task=task,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test
            )

            stepDf[f"pred{task}"] = preds

        resultsList.append(stepDf)

    resultsDf = pd.concat(resultsList).sort_index()

    return resultsDf

def walkForwardIndex(df):
    for i in range(config.BACKTEST_WINDOW, len(df), config.STEP_SIZE):
        trainDf = df.iloc[:i]
        testDf = df.iloc[i:i + config.STEP_SIZE]

        if len(trainDf) == 0 or len(testDf) == 0:
            continue

        yield trainDf, testDf

def runModel(task, X_train, y_train, X_test):
    if task == "En":
        model = make_pipeline(
            StandardScaler(),
            ElasticNet(
                alpha=0.01,
                l1_ratio=0.5
            )
        )
    elif task == "Xgb":
        model = XGBRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=1
        )

    else:
        raise ValueError(f"Model not recognised: {task}")

    model.fit(X_train, y_train)
    return model.predict(X_test)
