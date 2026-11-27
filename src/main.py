import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import pandas as pd
import numpy as np
import sys
from joblib import Parallel, delayed
import logging
import argparse
from pathlib import Path

import simulate
import model
import validation
import postProcess
import config
import log
import plot

parser = argparse.ArgumentParser()

parser.add_argument("-t", "--threads",
                    type = int,
                    required = False,
                    default = -2,
                    help = "Number of threads"
                    )

parser.add_argument("-s", "--seed", 
                    type=int, 
                    required=False,
                    default=42, 
                    help="Global seed"
                    )

parser.add_argument("-o", "--outPath", 
                    type=str, 
                    required=False, 
                    default="../audit/",
                    help="Output directory")

parser.add_argument("--no-simulation",
                    dest="simulation",
                    action="store_false",
                    default=True,
                    help="Reuse an existing completed simulation")

parser.add_argument("-p", "--portfolio",
                    required = False,
                    help = "Portfolio tickers")


def runSingle(outPath, signalType, signalStrength, persistence, vol, run, k, childSeed):
    rng = np.random.default_rng(childSeed)
    seedInt = childSeed.entropy
    
    df, featureCols = simulate.dataGeneration(
        rng=rng, 
        historicalObs=config.HISTORICAL_OBS, 
        signalType=signalType, 
        signalStrength=signalStrength, 
        persistence=persistence, 
        vol=vol
        )

    #logging.info(f"START: {signalType} | s={signalStrength} | p={persistence} | v={vol} | k={k} | run={run}")   
    resultsDf = model.run(
        df=df,
        k=k,
        featureCols=featureCols,
        models=config.MODELS
    )
    
    resultsDf = validation.buildResults(
        resultsDf=resultsDf,
        k=k,
        models=config.MODELS
        )
    
    summary = validation.buildSummary(
        resultsDf=resultsDf,
        models=config.MODELS
        )
    
    summary["signalType"] = signalType
    summary["signalStrength"] = signalStrength
    summary["persistence"] = persistence
    summary["vol"] = vol
    summary["threshold"] = k
    summary["run"] = run
    summary["seed"] = seedInt
  
    summaryDf = pd.DataFrame([summary])
    log.dfToParquet(
        path=outPath,
        res=summaryDf,
        name="../simulationSummary/summaryDf",
        childSeed=f"seed{seedInt}"
    )


    resultsDf["signalType"] = signalType
    resultsDf["signalStrength"] = signalStrength
    resultsDf["persistence"] = persistence
    resultsDf["vol"] = vol
    resultsDf["threshold"] = k
    resultsDf["run"] = run
    resultsDf["seed"] = seedInt

    log.dfToParquet(
        path=outPath,
        res=resultsDf,
        name="../simulationSummary/resultsDf",
        childSeed=f"seed{seedInt}"
    )       

    return summary, resultsDf

def checkSimulationFiles(runPath, seed):
    runPath = Path(runPath)

    for signalType, signalStrength, persistence, vol, run, k in tasks:
        fileName = (
            f"{signalType}"
            f"_s{signalStrength}"
            f"_p{persistence}"
            f"_v{vol}"
            f"_k{k}"
            f"_run{run}"
            f"_seed{seed}.parquet"
        )

        filePath = runPath / fileName

        if not filePath.is_file() or filePath.stat().st_size == 0:
            return False

    return True

def simulationComplete(runPath):
    logFile = Path(runPath) / "logFile.txt" #This needs /simulation_date added to ever return true

    if not logFile.is_file():
        return False

    with logFile.open("r") as f:
        exitLines = [
            line.strip()
            for line in f
            if line.startswith("Exit Status:")
        ]

    return bool(exitLines) and exitLines[-1] == "Exit Status: 0"

def main(outPath):
    status = 0
    
    try:        
        logging.info(f"Tasks: {len(tasks)} | historicalObs: {config.HISTORICAL_OBS}")
        
        #CHECK
        if not args.simulation:
            if (
                checkSimulationFiles(outPath, args.seed)
                and simulationComplete(runPath)
            ):
                logging.info(f"Reusing simulation: {runId[:12]}")
                return runPath
        
            raise FileNotFoundError(
                "No matching completed simulation found."
            )
        
        
        logging.info(f"Started Parallel on {len(tasks)} tasks")
        parallelResults = Parallel(n_jobs=args.threads)(
            delayed(runSingle)(
                outPath=outPath, 
                signalType=signalType,
                signalStrength=signalStrength,
                persistence=persistence,
                vol=vol,
                run=run,
                k=k,
                childSeed=childSeed
            )
            for (signalType, signalStrength, persistence, vol, run, k), childSeed in zip(tasks, childSeed)
        )
        logging.info(f"Finished Parallel on {len(tasks)} tasks")      
        summaryList = [summary for summary, _ in parallelResults]
        resultsDfList = [resultsDf for _, resultsDf in parallelResults]
        
        for df in resultsDfList:
            meta = df.iloc[0]
        
            name = (
                f"{meta['signalType']}_"
                f"s{meta['signalStrength']}_"
                f"p{meta['persistence']}_"
                f"v{meta['vol']}_"
                f"k{meta['threshold']}_"
                f"run{meta['run']}_"
                f"seed{meta['seed']}"
            )       
            log.dfToParquet(
                path=outPath, 
                res=df, 
                name=name,
                childSeed=''
                )
            
        
        summaryAgg = postProcess.summaryAgg(summaryList)
        log.dfToParquet(
            path=outPath,
            res=summaryAgg,
            name="../simulationSummary/summaryAgg",
            childSeed=f"seed{args.seed}"
        )

        for facet in ("signalStrength", "persistence", "vol", "threshold"):
            plot.violinPlot(
                summaryAgg=summaryAgg, 
                facet=facet, 
                outPath=outPath
                )
        
        
        plot.ballonPlot(
            aggDf=summaryAgg, 
            outPath=outPath
            )
        
        plot.heatmapPlot(
            aggDf=summaryAgg,
            outPath=outPath,
            signalTypes = list(dict.fromkeys(task[0] for task in tasks))
            )
        
        pathResultsAgg = postProcess.pathResultsAgg(resultsDfList)
        log.dfToParquet(
            path=outPath,
            res=pathResultsAgg,
            name="pathResultsAgg",
            childSeed=f"seed{args.seed}"
        )
        
        plot.linePlot(
            summaryAgg=summaryAgg, 
            pathResultsAgg=pathResultsAgg, 
            path=outPath
            )
        
        log.writeLogEnd(status)
        return status
    except:
        status = 1
        outPath = log.makeOutPath(runId[:12])
        log.configToJson(outPath)
        log.writeLogStart(outPath, runId[:12])
        logging.exception("Pipeline failed")
        log.writeLogEnd(status)
        raise

if __name__ == "__main__":
    
    args = parser.parse_args()
    log.startRamMonitor(interval=5)
    tasks = simulate.getTasks() 
    
    runId, runPath, childSeed = log.createRunId(
        seed=args.seed, 
        outPath=args.outPath, 
        tasks=tasks
        )    
    
    outPath = log.makeOutPath(runId[:12])    
    log.configToJson(outPath)
    log.writeLogStart(outPath, runId)
    log.setUpLogging()
    
    try:
        os.setpgrp()
        sys.exit(main(outPath))
    except Exception:
        logging.exception("Pipeline failed")  
        sys.exit(1)


