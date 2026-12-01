import pandas as pd
import numpy as np

import config

'''
positions /
turnover /
slippage X
costs /
cumulative pnl /
drawdown /
alternative trading rules X
'''

def buildResults(resultsDf, k, models, costRate, tradingRuleConfig):
    for model in models:
        preds = resultsDf[f"pred{model}"].to_numpy()
        returns = resultsDf["returns"].to_numpy()

        positions = tradingRule(
            preds,
            k,
            minPeriods=tradingRuleConfig["minPeriods"]
        )
        positionChange = np.diff(positions, prepend=0)
    
        cost = costRate * np.abs(positionChange)
    
        pnl = positions * returns
        pnlNet = pnl - cost
    
        resultsDf[f"positions{model}"] = positions
        resultsDf[f"positionChange{model}"] = positionChange
        resultsDf[f"cost{model}"] = cost
        resultsDf[f"pnl{model}"] = pnl
        resultsDf[f"pnlNet{model}"] = pnlNet
    
        resultsDf[f"cumPnl{model}"] = (
            resultsDf[f"pnl{model}"]
            .fillna(0)
            .cumsum()
        )
    
        resultsDf[f"cumPnlNet{model}"] = (
            resultsDf[f"pnlNet{model}"]
            .fillna(0)
            .cumsum()
        )
    
        resultsDf[f"runningMaxNet{model}"] = (
            resultsDf[f"cumPnlNet{model}"]
            .cummax()
        )
    
        resultsDf[f"drawdownNet{model}"] = (
            resultsDf[f"cumPnlNet{model}"]
            - resultsDf[f"runningMaxNet{model}"]
        )
    
    return resultsDf

def tradingRule(preds, k, minPeriods=30):
    predSeries = pd.Series(preds)

    historicalStd = (
        predSeries
        .shift(1)
        .expanding(min_periods=minPeriods)
        .std()
    )

    historicalStd = historicalStd.where(historicalStd > 1e-8)

    signal = predSeries / historicalStd

    positions = signal.clip(-1, 1)
    positions[signal.abs() < k] = 0

    return positions.fillna(0).to_numpy()


def sharpe(x):
    std = np.std(x)

    if std < 1e-8:
        return 0.0

    return np.mean(x) / std


def buildSummary(resultsDf, models):
    summary = {}

    for model in models:
        summary.update({
            f"sharpe{model}": sharpe(
                resultsDf[f"pnl{model}"].fillna(0).to_numpy()
            ),
            f"sharpeNet{model}": sharpe(
                resultsDf[f"pnlNet{model}"].fillna(0).to_numpy()
            ),
            f"maxDrawdownNet{model}": (
                resultsDf[f"drawdownNet{model}"].min()
            ),
            f"turnover{model}": (
                resultsDf[f"positionChange{model}"]
                .abs()
                .sum()
            )
        })

    return summary
