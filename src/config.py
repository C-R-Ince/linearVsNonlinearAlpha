import numpy as np
import hashlib
import json

'''
HISTORICAL_OBS = 5000
SIGNAL_STRENGTH = [0.1, 0.3, 0.5, 0.7]
PERSISTENCE = [0.3, 0.5, 0.7, 0.9]
VOLATILITY = [0.3, 0.5, 0.7]
THRESHOLD = [0.2, 0.5, 0.7]
N_RUNS = 30
STEP_SIZE = 100
BACKTEST_WINDOW = 1000
'''

HISTORICAL_OBS = 5000
SIGNAL_STRENGTH = [0.1, 0.7] 
PERSISTENCE = [0.3, 0.9] 
VOLATILITY = [0.3, 0.7]
THRESHOLD = [0.2, 0.7] 
N_RUNS = 2
STEP_SIZE = 50
BACKTEST_WINDOW = 1000

MODELS = ("En", "Xgb")



COST_RATE = 0.001 

def getConfig(seed):
    return {
        "seed": seed,
        "historicalObs": HISTORICAL_OBS,
        "signalStrength": SIGNAL_STRENGTH,
        "persistence": PERSISTENCE,
        "volatility": VOLATILITY,
        "threshold": THRESHOLD,
        "nRuns": N_RUNS,
        "models": MODELS,
        "stepSize": STEP_SIZE,
        "backtestWindow": BACKTEST_WINDOW,
        "costRate": COST_RATE,
        "modelParams": {
            "En": {
                "alpha": 0.01,
                "l1Ratio": 0.5
            },
            "Xgb": {
                "nEstimators": 300,
                "maxDepth": 5,
                "learningRate": 0.05,
                "subsample": 0.8,
                "colsampleBytree": 0.8
            }
        },
        "tradingRule": {
            "method": "expanding",
            "minPeriods": 30
        }
    }
    
def configHash(configDict):
    configString = json.dumps(
        configDict,
        sort_keys=True,
        separators=(",", ":")
    )

    return hashlib.sha256(
        configString.encode("utf-8")
    ).hexdigest()
    

'''
# Elastic Net settings
elasticNetParam = {
  "type": "ElasticNetCV",
  "sample_weight": {
    "UPPER_WEIGHT": 0,
    "LOWER_WEIGHT": -4
  },
  "l1_ratio_grid": [0.05, 0.1, 0.3, 0.5, 0.7, 0.9],
  "TimeSeriesSplit": {
    "n_splits": 5,
    "gap": 6
  },
  "max_iter": 1000000
}
def getTimeCv():
    return TimeSeriesSplit(n_splits=elasticNetParam["TimeSeriesSplit"]["n_splits"], gap=elasticNetParam["TimeSeriesSplit"]["gap"])
'''