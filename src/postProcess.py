import pandas as pd
import numpy as np

def summaryAgg(summary):
    summaryDf = pd.DataFrame(summary)
    summaryDf["sharpeDiff"] = summaryDf["sharpeXgb"] - summaryDf["sharpeEn"]
    
    groupCols = [
        "signalType",
        "signalStrength",
        "persistence",
        "vol",
        "threshold"
    ]
    
    aggCols = [
        "sharpeEn", "sharpeNetEn",
        "sharpeXgb", "sharpeNetXgb",
        "sharpeDiff",
        "maxDrawdownNetEn", "maxDrawdownNetXgb",
        "turnoverEn", "turnoverXgb"
    ]
    
    aggDict = {col: ["mean", "std"] for col in aggCols}
    
    aggDf = (
        summaryDf.groupby(
            groupCols, as_index=False
            ).agg(aggDict)
        )
    
    aggDf.columns = [
        "_".join(col) if isinstance(col, tuple) else col
        for col in aggDf.columns
    ]
    
    aggDf.columns = aggDf.columns.str.removesuffix("_")
        
    aggDf["confidence"] = aggDf["sharpeDiff_mean"] / aggDf["sharpeDiff_std"].replace(0, np.nan)
    aggDf = aggDf[aggDf["sharpeDiff_std"] > 1e-4]
    aggDf["confidenceAbs"] = np.log1p(np.abs(aggDf["confidence"]))  
    
    return aggDf

def pathResultsAgg(results):
    resultsDf = pd.concat(results).sort_index().reset_index(names="date")
   
    groupCols = [
        "date",
        "signalType",
        "signalStrength",
        "persistence",
        "vol",
        "threshold"
    ]
    
    aggCols = [
            "returns",
            "predEn", "positionsEn",    "positionChangeEn", "costEn", "pnlEn", "pnlNetEn" ,   
            "predXgb", "positionsXgb", "positionChangeXgb", "costXgb", "pnlXgb", "pnlNetXgb", 
            "cumPnlEn", "cumPnlNetEn", "runningMaxNetEn", "drawdownNetEn",
            "cumPnlXgb", "cumPnlNetXgb", "runningMaxNetXgb", "drawdownNetXgb"
        ]
    
    aggDict = {col: ["mean", "std"] for col in aggCols}
    
    aggDf = (
        resultsDf.groupby(
            groupCols, as_index=False
            ).agg(aggDict)
        )
    
    aggDf.columns = [
        "_".join(col) if isinstance(col, tuple) else col
        for col in aggDf.columns
    ]
    aggDf.columns = aggDf.columns.str.removesuffix("_")
    
    return aggDf