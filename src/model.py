import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

def run(df, k, featureCols, models, backtestWindow, stepSize, modelParams, seed):
    resultsList = []

    for trainDf, testDf in walkForwardIndex(df, backtestWindow, stepSize):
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
                X_test=X_test,
                modelParams=modelParams,
                seed=seed
            )

            stepDf[f"pred{task}"] = preds

        resultsList.append(stepDf)

    resultsDf = pd.concat(resultsList).sort_index()

    return resultsDf

def walkForwardIndex(df, backtestWindow, stepSize):
    for i in range(backtestWindow, len(df), stepSize):
        trainDf = df.iloc[:i]
        testDf = df.iloc[i:i + stepSize]

        if len(trainDf) == 0 or len(testDf) == 0:
            continue

        yield trainDf, testDf

def runModel(task, X_train, y_train, X_test, modelParams, seed):
    if task == "En":
        params = modelParams["En"]

        model = make_pipeline(
            StandardScaler(),
            ElasticNet(
                alpha=params["alpha"],
                l1_ratio=params["l1Ratio"]
            )
        )

    elif task == "Xgb":
        params = modelParams["Xgb"]

        model = XGBRegressor(
            n_estimators=params["nEstimators"],
            max_depth=params["maxDepth"],
            learning_rate=params["learningRate"],
            subsample=params["subsample"],
            colsample_bytree=params["colsampleBytree"],
            random_state=seed,
            n_jobs=1
        )

    else:
        raise ValueError(f"Model not recognised: {task}")

    model.fit(X_train, y_train)
    return model.predict(X_test)
