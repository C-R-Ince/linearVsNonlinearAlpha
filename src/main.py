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

import recovery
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
                    default=None, 
                    help="Global seed"
                    )

parser.add_argument("-p", "--portfolio",
                    required = False,
                    help = "Portfolio tickers")

parser.add_argument("-o", "--outPath", 
                    type=str, 
                    required=False, 
                    default=None,
                    help="Output directory")

group = parser.add_mutually_exclusive_group()
group.add_argument("-c", "--configuration", 
                    type=str, 
                    required=False,
                    default=None, 
                    help="Path to existing configuration file")
group.add_argument("-r", "--resume", 
                    type=str, 
                    required=False, 
                    help="Directory of an interupted run, file name: YYYYMMDD_HHMMSS_hash")

def runResume(resumePath):
    outPath = Path(resumePath)
    configDict = config.loadConfig(Path(resumePath) / "simulation/config.json")

    if config.configHash(configDict) != configDict["runId"]:
        raise ValueError("Configuration hash mismatch")

    seed = configDict["seed"]
    tasks = config.getTasks(configDict)
    childSeed = config.createSeedSequence(seed, tasks)
    taskSeedPairs = list(zip(tasks, childSeed))

    outPath = log.startResumeRun(
        outPath=outPath,
        configDict=configDict
    )
    logging.info(f"Resuming run: {outPath}")
    
    missingTasks, completedTasks = recovery.checkpoint(
        runPath=outPath,
        tasks=tasks,
        configDict=configDict
    )

    missingSet = set(missingTasks)

    taskSeedPairs = [
        (task, childSeed)
        for task, childSeed in taskSeedPairs
        if task in missingSet
    ]

    logging.info(f"Found {len(missingTasks)} missing tasks")

    return outPath, configDict, tasks, taskSeedPairs, completedTasks

def runConfiguration(configPath):
        configDict = config.loadConfig(Path(configPath))
        tasks = config.getTasks(configDict)
        childSeed = config.createSeedSequence(configDict["seed"], tasks)

        return configDict, tasks, childSeed

def runDefault(seed):
    signalTypes = simulate.getTasks() 
    configDict = config.getConfig(
        seed=seed,
        SIGNAL_TYPE=signalTypes
        )
    tasks = config.getTasks(configDict)
    childSeed = config.createSeedSequence(seed, tasks)

    return configDict, tasks, childSeed

def runSingle(outPath, signalType, signalStrength, persistence, vol, run, k, childSeed, configDict):
    rng = np.random.default_rng(childSeed)
    seedInt = childSeed.entropy
    
    df, featureCols = simulate.dataGeneration(
        rng=rng, 
        historicalObs=configDict["historicalObs"], 
        signalType=signalType, 
        signalStrength=signalStrength, 
        persistence=persistence, 
        vol=vol
    )
    
    resultsDf = model.run(
        df=df,
        k=k,
        featureCols=featureCols,
        models=configDict["models"],
        backtestWindow=configDict["backtestWindow"],
        stepSize=configDict["stepSize"],
        modelParams=configDict["modelParams"],
        seed=configDict["seed"]
    )
    
    resultsDf = validation.buildResults(
        resultsDf=resultsDf,
        k=k,
        models=configDict["models"],
        costRate=configDict["costRate"],
        tradingRuleConfig=configDict["tradingRule"]
    )
    
    summary = validation.buildSummary(
        resultsDf=resultsDf,
        models=configDict["models"]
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
        path= outPath / "simulationRunData/simulationMetrics",
        res=summaryDf,
        name=f"{signalType}_s{signalStrength}_p{persistence}_v{vol}_k{k}_run{run}_seed{seedInt}_metrics"
    )
    
    resultsDf["signalType"] = signalType
    resultsDf["signalStrength"] = signalStrength
    resultsDf["persistence"] = persistence
    resultsDf["vol"] = vol
    resultsDf["threshold"] = k
    resultsDf["run"] = run
    resultsDf["seed"] = seedInt
    log.dfToParquet(
        path= outPath / "simulationRunData/simulationResults",
        res=resultsDf,
        name=f"{signalType}_s{signalStrength}_p{persistence}_v{vol}_k{k}_run{run}_seed{seedInt}_result"
    )       

    return summary 

def main(runType, outPath, configDict, tasks, taskSeedPairs, completedTasks, threads):
    status = 0
    
    try:
        logging.info(f"Tasks: {len(taskSeedPairs)} | historicalObs: {configDict['historicalObs']}")
        logging.info(f"Started Parallel on {len(taskSeedPairs)} tasks")

        parallelResults = Parallel(n_jobs=threads)(
            delayed(runSingle)(
                outPath=outPath, 
                signalType=signalType,
                signalStrength=signalStrength,
                persistence=persistence,
                vol=vol,
                run=run,
                k=k,
                childSeed=seed,
                configDict=configDict
            )
            for (signalType, signalStrength, persistence, vol, run, k), seed in taskSeedPairs
        )
        logging.info(f"Finished Parallel on {len(taskSeedPairs)} tasks")      

        #Need to load previous results if resuming a run
        if runType == "resume" and len(completedTasks) > 0:
            metricsPath = outPath / "simulationRunData" / "simulationMetrics"
            for task in completedTasks:
                signalType, signalStrength, persistence, vol, run, k = task
                baseName = (
                    f"{signalType}_"
                    f"s{signalStrength}_"
                    f"p{persistence}_"
                    f"v{vol}_"
                    f"k{k}_"
                    f"run{run}_"
                )
                matches = list(metricsPath.glob(f"{baseName}*_metrics.parquet"))
                if len(matches) != 1:
                    raise ValueError(f"Expected exactly one metrics file for {baseName}, found {len(matches)}")

                summaryDf = pd.read_parquet(matches[0])
                parallelResults.append(summaryDf.to_dict(orient="records")[0])
   
        summaryAgg = postProcess.summaryAgg(parallelResults)
        log.dfToParquet(
            path= outPath / "simulationSummary",
            res=summaryAgg,
            name=f"summaryAgg_seed{configDict['seed']}"
        )

        for facet in ("signalStrength", "persistence", "vol", "threshold"):
            plot.violinPlot(
                summaryAgg=summaryAgg, 
                facet=facet, 
                outPath=outPath / "figures"
                )
        
        plot.ballonPlot(
            aggDf=summaryAgg, 
            outPath=outPath / "figures"
            )
        
        plot.heatmapPlot(
            aggDf=summaryAgg,
            outPath=outPath / "figures",
            signalTypes = list(dict.fromkeys(task[0] for task in tasks))
            )

        '''
        resultsDfList = [resultsDf for _, resultsDf in parallelResults]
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
        '''
        log.writeLogEnd(status)
        return status
    except:
        status = 1
        logging.exception("Pipeline failed")
        log.writeLogEnd(status)
        raise

if __name__ == "__main__":
    args = parser.parse_args()
    if args.resume is not None:
        if args.seed is not None or args.outPath is not None:
            parser.error("--resume cannot be combined with --seed or --outPath")
    elif args.configuration is not None:
        if args.seed is not None:
            parser.error("--configuration cannot be combined with --seed")

    if hasattr(os, "setpgrp"):
        os.setpgrp()
    log.startRamMonitor(interval=5)

    seed = args.seed if args.seed is not None else 42
    outPath = Path(args.outPath) if args.outPath is not None else Path("./audit/")
    try:
        if args.resume is not None:
            runType = "resume"
            outPath, configDict, tasks, taskSeedPairs, completedTasks = runResume(args.resume)
        else:
            runType = "prevConfig" 
            completedTasks = []
            if args.configuration is not None:
                configDict, tasks, childSeed = runConfiguration(args.configuration)
            else:
                runType = "default"
                configDict, tasks, childSeed = runDefault(seed)
                
            outPath, configDict = log.startDefaultRun(
                outPath=Path(outPath), 
                configDict=configDict
                )
            taskSeedPairs = list(zip(tasks, childSeed))   
    
        sys.exit(main(runType, outPath, configDict, tasks, taskSeedPairs, completedTasks, args.threads))
    except Exception:
        logging.exception("Pipeline failed")  
        sys.exit(1)
