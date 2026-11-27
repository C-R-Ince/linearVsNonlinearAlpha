from datetime import datetime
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
fileDateTime = time.strftime("%Y%m%d_%H%M%S")

def createRunId(seed, outPath, tasks):
    """Create unique run hash"""
    seedSeq = np.random.SeedSequence(seed)
    childSeed = seedSeq.spawn(len(tasks))
        
    configDict = config.getConfig(seed)
    runId = config.configHash(configDict)
        
    runPath = Path(outPath) / runId[:12]
    
    return runId, runPath, childSeed

def writeLogStart(path, runId):
    """Begin run-level logging and tracking."""
    global logFile

    updatePeakRam()

    outPath = Path(path)
    outPath.mkdir(parents=True, exist_ok=True)

    logFile = outPath / "logFile.txt"
    
    logLine = (
        f"{'=' * 85}\n"
        f"Start: {startDateTime}\n"
        f"Hash ID: {runId}\n"
        f"{'=' * 85}\n"
    )

    with open(logFile, "w") as f:
        f.write(logLine)
        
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
    
def setUpLogging():
    """Configure Python logging to write to logFile."""
    logging.basicConfig(
        filename=logFile,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
    )
    logging.captureWarnings(True)
    warnings.filterwarnings("always")
'''
def manualLogStart(process):
    """Log the start time of a pipeline process."""
    logStart = datetime.now()
    logLine = (
        f"{'=' * 85}\n"
        f"Processs starting: {process} at {logStart:%Y-%m-%d %H:%M:%S}\n"
        )
    
    with open(logFile, "a") as f:
        f.write(logLine)
        
    return logStart 

def manualLogEnd(logStart, process):
    """Log the end and duration of a pipeline process."""
    end = datetime.now() - logStart
    logLine = (
        f"Process finishing: {process}, total time: {str(end).split('.')[0]}\n"
        )
    
    with open(logFile, "a") as f:
        f.write(logLine)
'''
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
    

def makeOutPath(runId):
    """Build the output path for the current run."""
    date = datetime.now().strftime("%Y%m%d")
    outPath = Path(f"../audit/{fileDateTime}_{runId}/simulation/")
    
    return outPath

def isSerializable(value):
    try:
        json.dumps(value)
        return True
    except (TypeError, OverflowError):
        return False

def configToJson(path):
    """Save serialisable config attributes to JSON for auditing."""
    outPath = Path(path)
    outPath.mkdir(parents=True, exist_ok=True)
    
    attributes = {
        key: value
        for key, value in config.__dict__.items()
        if not key.startswith("__") and isSerializable(value)
    }

    jsonConfig = {
        "module_name": config.__name__,
        "attributes": attributes
    }

    with open(f"{path}/config.json", "w") as f:
        json.dump(jsonConfig, f, indent=2)
        
def dfToParquet(path, res, name, childSeed):
    """Save dataframes in Parquet foramt"""
    outPath = Path(path) / "simulationResults"
    outPath.mkdir(parents=True, exist_ok=True)
    
    summaryPath = Path(path) / "simulationSummary"
    summaryPath.mkdir(parents=True, exist_ok=True)
    
    #res.to_parquet(outPath / f"{name}_{childSeed}.parquet", engine="pyarrow")
    res.to_csv(outPath /f"{name}_{childSeed}.csv")

def savePlot(path, fig, name):
    outPath = Path(path) / "figures"
    outPath.mkdir(parents=True, exist_ok=True)
    
    fig.write_html(outPath / name)
    