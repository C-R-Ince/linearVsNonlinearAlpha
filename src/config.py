import numpy as np
import hashlib
import json

from pathlib import Path
from itertools import product

HISTORICAL_OBS = 5000
SIGNAL_STRENGTH = [0.1, 0.7] 
PERSISTENCE = [0.3, 0.9] 
VOLATILITY = [0.3, 0.7]
THRESHOLD = [0.2, 0.7] 
N_RUNS = 20
STEP_SIZE = 50
BACKTEST_WINDOW = 1000

MODELS = ("En", "Xgb")

COST_RATE = 0.001 

def getConfig(seed, SIGNAL_TYPE):
    return {
        "runId": None,
        "seed": seed,
        "signalType": SIGNAL_TYPE,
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
    hashDict = {
        k: v for k, v in configDict.items()
        if k != "runId"
    }

    configString = json.dumps(
        hashDict,
        sort_keys=True,
        separators=(",", ":")
    )

    return hashlib.sha256(
        configString.encode("utf-8")
    ).hexdigest()
    
def loadConfig(configFile):
    configPath = Path(configFile)

    if configPath.is_dir():
        configPath = configPath / "simulation" / "config.json"

    with configPath.open("r") as f:
        return json.load(f)

def getTasks(configDict):
    return list(product(
        configDict["signalType"],
        configDict["signalStrength"],
        configDict["persistence"],
        configDict["volatility"],
        range(configDict["nRuns"]),
        configDict["threshold"]
    ))

def createSeedSequence(seed, tasks):
    seedSeq = np.random.SeedSequence(seed)
    childSeed = seedSeq.spawn(len(tasks))
    return childSeed