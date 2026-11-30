from datetime import datetime
from importlib.resources import path
from pathlib import Path
import threading
import time
import signal
import psutil
import os
import json
import logging
import warnings
import pyarrow
import numpy as np

import config

statusMapper = {
    0: "Pipeline Successfully Run",
    1: "Pipeline Failed"
}

peakRamMb = 0
logFile = None
startTime = time.time()
startDateTime = time.strftime("%Y-%m-%d %H:%M:%S")

def intiateRun(seed, outPath, tasks):
    """Intiate start of the run. Creates unique run hash based on config, starts RAM monitor, creates log file, and creates necessary directories."""
    seedSeq = np.random.SeedSequence(seed)
    childSeed = seedSeq.spawn(len(tasks))
        
    configDict = config.getConfig(seed)
    runId = config.configHash(configDict)
    
    jsonConfig = {
        "runId": runId,
        "config": configDict
        }
    
    fileDateTime = time.strftime("%Y%m%d_%H%M%S")
    outPath = Path(f"./{outPath}/{fileDateTime}_{runId[:12]}/simulation/")
    
    outPath.mkdir(parents=True, exist_ok=True)
    
    with open(f"{outPath}/config.json", "w") as f:
        json.dump(jsonConfig, f, indent=2)

    #Begin run-level logging and tracking.
    global logFile

    updatePeakRam()

    logFile = outPath / "logFile.txt"
    
    logLine = (
        f"{'=' * 85}\n"
        f"Start: {startDateTime}\n"
        f"Hash ID: {runId}\n"
        f"{'=' * 85}\n"
    )

    with open(logFile, "w") as f:
        f.write(logLine)
        
    logging.basicConfig(
        filename=logFile,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
    )
    logging.captureWarnings(True)
    warnings.filterwarnings("always") 


    #Create necessary directories
    simulationMetrics = outPath / "simulationRunData/simulationMetrics"
    simulationResults = outPath / "simulationRunData/simulationResults"
    simulationSummary = outPath / "simulationSummary"
    simulationFigures = outPath / "figures"

    paths = [
        simulationMetrics, 
        simulationResults,
        simulationSummary,
        simulationFigures
    ]
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
  
    return runId, outPath, childSeed
     
def writeLogEnd(status):
    """Write final run metadata to the log file."""
    updatePeakRam()

    endTime = time.time()
    endDateTime = time.strftime("%Y-%m-%d %H:%M:%S")
    wallClock = endTime - startTime
    formatted = time.strftime("%H:%M:%S", time.gmtime(wallClock))

    logEnd = (
        f"{'=' * 85}\n"
        f"End: {endDateTime}\n"
        f"Wall: {formatted} ({wallClock:.2f}s)\n"
        f"Peak RAM: {peakRamMb:.2f} MB\n"
        f"{'=' * 85}\n"
        f"Exit Status: {status}\n"
    )
    
    with open(logFile, "a") as f:
        f.write(logEnd)

def totalRamMb():
    """Return total RAM usage (MB) of current process + all child processes."""
    process = psutil.Process(os.getpid())
    
    totalMb = process.memory_info().rss / (1024 ** 2)

    for child in process.children(recursive=True):
        try:
            totalMb += child.memory_info().rss / (1024 ** 2)
        except psutil.NoSuchProcess:
            continue

    return totalMb

def updatePeakRam(ramLimitGb=10):
    """Update peak RAM usage and kill process group if limit is exceeded."""
    global peakRamMb

    ramUsedMb = totalRamMb()
    ramLimitMb = ramLimitGb * 1024

    if ramUsedMb > ramLimitMb:
        logging.error(
            f"\nRAM exceeded: {ramUsedMb:.0f} MB > {ramLimitMb:.0f} MB. Killing process group.\n"
        )

        # Kill entire process group (main + joblib workers)
        os.killpg(os.getpid(), signal.SIGTERM)

    elif ramUsedMb > peakRamMb:
        peakRamMb = ramUsedMb

def startRamMonitor(interval=2, ramLimitGb=10):
    """Start a daemon thread that monitors RAM usage."""
    def run():
        while True:
            updatePeakRam(ramLimitGb=ramLimitGb)
            time.sleep(interval)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()

def dfToParquet(path, res, name):
    """Save dataframes in Parquet foramt"""
    res.to_parquet(path / f"{name}.parquet", engine="pyarrow")
    #res.to_csv(path /f"{name}.csv")

def savePlot(path, fig, name):
    """Save plotly figures in HTML format"""
    fig.write_html(path / name)
    