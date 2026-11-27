import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

import config
import log

def violinPlot(summaryAgg, facet, outPath):
    plotDf = summaryAgg.copy()
    
    fig = px.violin(
        plotDf,
        x=facet,
        y="sharpeDiff_mean",
        facet_col="signalType",
        hover_data=["signalStrength", "vol", "threshold", "persistence"],
        points="all",
        box=True,
        title=f"facet = {facet}"
    )
    
    log.savePlot(outPath, fig, name=f"violin_{facet}.html") 


def ballonPlot(aggDf, outPath):
    for thresholdVal in config.THRESHOLD:
        plotDf = aggDf[aggDf["threshold"] == thresholdVal].copy()
    
        fig = px.scatter(
            plotDf,
            x="vol",
            y="persistence",
            size="confidenceAbs",
            color="sharpeDiff_mean",
            color_continuous_scale="RdBu",
            facet_row="signalType",
            facet_col="signalStrength",
            title=f"threshold = {thresholdVal}"
        )
    
        fig.update_layout(plot_bgcolor="white")
        log.savePlot(outPath, fig, name=f"ballon_{thresholdVal}.html") 
        
def heatmapPlot(aggDf, outPath, signalTypes):
    zMin = aggDf["sharpeDiff_mean"].min()
    zMax = aggDf["sharpeDiff_mean"].max()
    signalStrengths = config.SIGNAL_STRENGTH
    '''
    zBound = np.percentile(np.abs(aggDf["sharpeDiff_mean"]), 95)
    zMin = -zBound
    zMax = zBound
    '''

    for thresholdVal in config.THRESHOLD:

        fig = make_subplots(
            rows=len(signalTypes),
            cols=len(config.SIGNAL_STRENGTH),
            subplot_titles=[
                f"{signalType} | strength={signalStrength}"
                for signalType in signalTypes
                for signalStrength in signalStrengths
            ]
        )

        for rowIdx, signalType in enumerate(signalTypes, start=1):
            for colIdx, signalStrength in enumerate(signalStrengths, start=1):

                plotDf = aggDf[
                    (aggDf["threshold"] == thresholdVal) &
                    (aggDf["signalType"] == signalType) &
                    (aggDf["signalStrength"] == signalStrength)
                ].copy()

                matrixDf = (
                    plotDf
                    .pivot(index="persistence", columns="vol", values="sharpeDiff_mean")
                    .sort_index()
                    .sort_index(axis=1)
                )

                fig.add_trace(
                    go.Heatmap(
                        z=matrixDf.values,
                        x=matrixDf.columns,
                        y=matrixDf.index,
                        colorscale="RdBu_r",
                        zmid=0,
                        zmin=zMin,
                        zmax=zMax,
                        showscale=(rowIdx == 1 and colIdx == 4)
                    ),
                    row=rowIdx,
                    col=colIdx
                )

        fig.update_xaxes(title_text="vol")
        fig.update_yaxes(title_text="persistence")

        fig.update_layout(
            title=f"Heatmap for threshold: {thresholdVal} (sharpeXgb-sharpeEn)",
            height=700,
            width=1200,
            plot_bgcolor="white"
        )

        log.savePlot(outPath, fig, name=f"heatmap_{thresholdVal}.html")      
        
def linePlot(summaryAgg, pathResultsAgg, path):

    for scenario, idx in [
        ("Max Sharpe Difference", summaryAgg["sharpeDiff_mean"].idxmax()),
        ("Min Sharpe Difference", summaryAgg["sharpeDiff_mean"].idxmin())
    ]:

        key = summaryAgg.loc[idx]

        plotDf = pathResultsAgg[
            (pathResultsAgg["signalType"] == key["signalType"]) &
            (pathResultsAgg["signalStrength"] == key["signalStrength"]) &
            (pathResultsAgg["persistence"] == key["persistence"]) &
            (pathResultsAgg["vol"] == key["vol"]) &
            (pathResultsAgg["threshold"] == key["threshold"])
        ].copy().sort_values("date")

        for metric in ["cumPnlNet", "drawdownNet"]:

            enCol = f"{metric}En_mean"
            xgbCol = f"{metric}Xgb_mean"

            metricDf = plotDf[
                ["date", enCol, xgbCol]
            ].melt(
                id_vars="date",
                var_name="model",
                value_name=metric
            )

            metricDf["model"] = metricDf["model"].replace({
                enCol: "ElasticNet",
                xgbCol: "XGBoost"
            })

            fig = px.line(
                metricDf,
                x="date",
                y=metric,
                color="model",
                title=(
                    f'{metric} | {scenario}<br>'
                    f'<sup>signal type: {key["signalType"]} | '
                    f'signal strength: {key["signalStrength"]} | '
                    f'threshold: {key["threshold"]} | '
                    f'volatility: {key["vol"]} | '
                    f'vol. persistence: {key["persistence"]}</sup>'
                )
            )

            #fig.show()

'''   
def linePlot(summaryAgg, pathResultsAgg, scale, graph):

    # Select best or worst configuration
    if scale == "max":
        idx = summaryAgg["sharpeDiff_mean"].idxmax()
    elif scale == "min":
        idx = summaryAgg["sharpeDiff_mean"].idxmin()
    else:
        raise ValueError("scale must be 'max' or 'min'")

    key = summaryAgg.loc[idx]

    # Filter to the selected configuration
    plotDf = pathResultsAgg[
        (pathResultsAgg["signalType"] == key["signalType"]) &
        (pathResultsAgg["signalStrength"] == key["signalStrength"]) &
        (pathResultsAgg["persistence"] == key["persistence"]) &
        (pathResultsAgg["vol"] == key["vol"]) &
        (pathResultsAgg["threshold"] == key["threshold"])
    ].copy()

    # Reshape the chosen metric
    graphDf = plotDf[
        ["date", f"{graph}En_mean", f"{graph}Xgb_mean"]
    ].melt(
        id_vars="date",
        var_name="model",
        value_name=graph
    )

    # Replace column names with model names
    graphDf["model"] = graphDf["model"].replace({
        f"{graph}En_mean": "ElasticNet",
        f"{graph}Xgb_mean": "XGBoost"
    })

    # Plot the chosen metric
    fig = px.line(
        graphDf,
        x="date",
        y=graph,
        color="model",
        title=(
            f"{graph}<br>"
            f"<sup>signal type: {key['signalType']} | "
            f"signal strength: {key['signalStrength']} | "
            f"threshold: {key['threshold']} | "
            f"volatility: {key['vol']} | "
            f"vol. persistence: {key['persistence']}</sup>"
        )
    )

    fig.show()
    
    return fig
  
"""
    line plots model vs model is the right next step
    cumulative net PnL (EN vs XGB)
    drawdownNet
    maybe positions
    """  
    

    drawdownNetDf = plotDf[["date", "drawdownNetEn_mean", "drawdownNetXgb_mean"]].melt(
        id_vars="date",
        var_name="model",
        value_name="drawdownNet"
    )
    
    drawdownNetDf["model"] = drawdownNetDf["model"].replace({
        "drawdownNetEn_mean": "ElasticNet",
        "drawdownNetXgb_mean": "XGBoost"
    })
    
    fig = px.line(
        drawdownNetDf,
        x="date",
        y="drawdownNet",
        color="model",
        title=f'drawdownNet <br><sup>signal type: {key["signalType"]} | signal strength: {key["signalStrength"]} | threshold: {key["threshold"]} | volatility: {key["vol"]} | vol. persistence: {key["persistence"]}</sup>'
    )
    fig.show()
    
    
    # ----------- idxmin ------------------
    key = summaryAgg.loc[summaryAgg["sharpeDiff_mean"].idxmin()]

    plotDf = pathResultsAgg[
        (pathResultsAgg["signalType"] == key["signalType"]) &
        (pathResultsAgg["signalStrength"] == key["signalStrength"]) &
        (pathResultsAgg["persistence"] == key["persistence"]) &
        (pathResultsAgg["vol"] == key["vol"]) &
        (pathResultsAgg["threshold"] == key["threshold"])
    ].copy()
    
    cumPnlNetDf = plotDf[["date", "cumPnlNetEn_mean", "cumPnlNetXgb_mean"]].melt(
        id_vars="date",
        var_name="model",
        value_name="cumPnlNet"
    )
    
    cumPnlNetDf["model"] = cumPnlNetDf["model"].replace({
        "cumPnlNetEn_mean": "ElasticNet",
        "cumPnlNetXgb_mean": "XGBoost"
    })
    
    fig = px.line(
        cumPnlNetDf,
        x="date",
        y="cumPnlNet",
        color="model",
        title=f'cumPnlNet <br><sup>signal type: {key["signalType"]} | signal strength: {key["signalStrength"]} | threshold: {key["threshold"]} | volatility: {key["vol"]} | vol. persistence: {key["persistence"]}</sup>'
    )
    fig.show()
    
    

    drawdownNetDf = plotDf[["date", "drawdownNetEn_mean", "drawdownNetXgb_mean"]].melt(
        id_vars="date",
        var_name="model",
        value_name="drawdownNet"
    )
    
    drawdownNetDf["model"] = drawdownNetDf["model"].replace({
        "drawdownNetEn_mean": "ElasticNet",
        "drawdownNetXgb_mean": "XGBoost"
    })
    
    fig = px.line(
        drawdownNetDf,
        x="date",
        y="drawdownNet",
        color="model",
        title=f'drawdownNet <br><sup>signal type: {key["signalType"]} | signal strength: {key["signalStrength"]} | threshold: {key["threshold"]} | volatility: {key["vol"]} | vol. persistence: {key["persistence"]}</sup>'
    )
    fig.show()
    
    
    #resultsDf = pd.concat(results).sort_index().reset_index(names="date")
'''
