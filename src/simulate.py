import numpy as np
import pandas as pd
from _datetime import datetime, timedelta

import config

def getTasks():
    signalType = [
        "linear", "thresholdInteraction", "smoothNonlinear", "quadratic", "random"
        ]
    '''
    tasks = [
        (signalType, signalStrength, persistence, vol, run, k)
        for signalType in signalType
        for signalStrength in config.SIGNAL_STRENGTH #0.1, 1.0
        for persistence in config.PERSISTENCE
        for vol in config.VOLATILITY
        for k in config.THRESHOLD #0.5
        for run in range(config.N_RUNS)
    ]
    '''
    return signalType

def dataGeneration(rng, historicalObs, signalType, signalStrength, persistence, vol):
    df = pd.DataFrame()
    featureCols = []

    # --- Volatility clustering ---
    sigma = np.zeros(historicalObs)
    sigma[0] = 0.5

    for t in range(1, historicalObs):
        sigma[t] = persistence * sigma[t-1] + 0.1 * abs(rng.normal(0, 0.2))

    # --- Base features ---
    df["x1"] = rng.normal(0, 1, historicalObs)
    df["x2"] = rng.normal(0, 1, historicalObs)

    # --- Feature engineering ---
    for col in ["x1", "x2"]:
        featureCols.append(col)
    
        df[f"{col}_lag1"] = df[col].shift(1)
        featureCols.append(f"{col}_lag1")
    
        df[f"{col}_lag2"] = df[col].shift(2)
        featureCols.append(f"{col}_lag2")
    
        df[f"{col}_roll5"] = df[col].rolling(5).mean()
        featureCols.append(f"{col}_roll5")
    
        df[f"{col}_vol5"] = df[col].rolling(5).std()
        featureCols.append(f"{col}_vol5")
    
        df[f"{col}_z"] = (
            (df[col] - df[col].rolling(20).mean()) /
            df[col].rolling(20).std()
        )
        featureCols.append(f"{col}_z")
    
        df[f"{col}_diff"] = df[col].diff()
        featureCols.append(f"{col}_diff")

    # --- Interaction features (important for XGB) ---
    df["x1_x2"] = df["x1"] * df["x2"]
    featureCols.append("x1_x2")
    
    df["x1_minus_x2"] = df["x1"] - df["x2"]
    featureCols.append("x1_minus_x2")

    # --- Create relationships ---
    if signalType == "linear":
        signal = signalStrength * df["x1"] - 0.05 * df["x2"]
    elif signalType == "thresholdInteraction":
        signal = signalStrength * np.where(df["x2"] > 0, df["x1"], -df["x1"])
    elif signalType == "smoothNonlinear":
        signal = signalStrength * np.tanh(df["x1"] + df["x2"])
    elif signalType == "quadratic":
        signal = signalStrength * (df["x1"]**2 - 1)
    elif signalType == "random":
        signal = np.zeros(historicalObs)
    else:
        raise ValueError(f"Unrecognised signal type: {signalType}")

    # --- Returns ---
    returns = signal + rng.normal(0, vol * sigma)

    # --- Time index ---
    startDate = datetime.today().date() - timedelta(days=historicalObs)
    dateIndex = pd.date_range(start=startDate, periods=historicalObs, freq="D")

    # --- Attach outputs ---
    df["returns"] = returns
    df["sigma"] = sigma
    df.index = dateIndex

    # --- Drop NaNs from rolling/lags ---
    df = df.dropna()

    return df, featureCols
 