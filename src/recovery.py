import logging
import pyarrow.parquet as pq

def checkMetricsDf():
    expectedColsMetrics = [
            "sharpeEn", "sharpeNetEn", "maxDrawdownNetEn", "turnoverEn", "sharpeXgb",
            "sharpeNetXgb", "maxDrawdownNetXgb", "turnoverXgb", 
            "signalType", "signalStrength", "persistence", "vol", "threshold", "run", "seed"
        ]

    expectedNrowsMetrics = 1

    return expectedColsMetrics, expectedNrowsMetrics


def checkResultsDf(configDict):
    expectedColsResults = [
        "returns", "predEn", "predXgb", "positionsEn", "positionChangeEn", "costEn", "pnlEn", "pnlNetEn" ,
        "cumPnlEn", "cumPnlNetEn", "runningMaxNetEn", "drawdownNetEn", "positionsXgb", "positionChangeXgb",
        "costXgb", "pnlXgb", "pnlNetXgb", "cumPnlXgb", "cumPnlNetXgb", "runningMaxNetXgb", "drawdownNetXgb", 
        "signalType", "signalStrength", "persistence", "vol", "threshold", "run", "seed", "__index_level_0__"
    ]

    simulateRolling = 20-1 #Derived from the rolling(20) found in simulate.py
    expectedNrowsResults = configDict["historicalObs"] - configDict["backtestWindow"] - simulateRolling

    return expectedColsResults, expectedNrowsResults

def checkFiles(fileName, expectedCols, expectedNrows, filePath, valid):

    if not filePath.is_file():
        valid = False
        logging.info(f"Missing file: {fileName}")
        return valid

    try:
        metadata = pq.read_metadata(filePath)

        if (
            metadata.num_rows != expectedNrows
            or set(metadata.schema.names) != set(expectedCols)
        ):
            valid = False
            logging.warning(f"Corrupted file: {fileName}")

    except Exception as e:
        valid = False
        logging.warning(f"Invalid file {fileName}: {e}")

    return valid

def checkpoint(runPath, tasks, configDict):
    missingResults = []
    completedResults = []

    expectedColsResults, expectedNrowsResults = checkResultsDf(configDict)
    expectedColsMetrics, expectedNrowsMetrics = checkMetricsDf()

    for task in tasks:
        signalType, signalStrength, persistence, vol, run, k = task

        baseName = (
            f"{signalType}_"
            f"s{signalStrength}_"
            f"p{persistence}_"
            f"v{vol}_"
            f"k{k}_"
            f"run{run}_"
            f"seed{configDict['seed']}"
        )

        valid = True

        for fileType in ("result", "metrics"):
            fileName = f"{baseName}_{fileType}.parquet"

            if fileType == "result":
                filePath = runPath / "simulationRunData" / "simulationResults" / fileName
                valid = checkFiles(fileName, expectedColsResults, expectedNrowsResults, filePath, valid)
            elif fileType == "metrics":
                filePath = runPath / "simulationRunData" / "simulationMetrics" / fileName
                valid = checkFiles(fileName, expectedColsMetrics, expectedNrowsMetrics, filePath, valid)
        if not valid:
            missingResults.append(task)
        else:
            completedResults.append(task)
    
    return missingResults, completedResults
