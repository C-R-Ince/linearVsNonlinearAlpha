# linearVsNonlinearAlpha

Investigating when linear and nonlinear models diverge under controlled simulation. The findings will be applied to real-world multi-asset forecasting and model selection.

This ongoing project investigates when increased model complexity translates into economically meaningful improvements in financial forecasting.

It focuses on identifying the conditions under which non-linear models provide an advantage over linear models in noisy, non-stationary financial systems, and whether that advantage survives trading costs.

The research uses controlled simulation to distinguish predictive improvements from economically meaningful trading performance, with planned multi-asset backtesting to investigate whether these findings generalise to real-world markets.

## Research Hypothesis

**H₀ (Null Hypothesis):**  
Linear and nonlinear models exhibit no systematic difference in out-of-sample predictive performance or net trading outcomes across the simulated data-generating conditions.

**H₁ (Alternative Hypothesis):**  
The relative predictive and economic performance of linear and nonlinear models depends on the characteristics of the underlying data-generating process.

## Overview

This project builds a multi-model pipeline to evaluate model performance:

- Simulated data is used to replicate key characteristics of financial time series  
- Linear models are implemented using Elastic Net  
- Non-linear models are implemented using XGBoost  
- Models are validated using walk-forward backtesting with PnL simulation  
- Findings will be applied to real-world assets to investigate generalisability and model selection

The goal is to determine under which data conditions linear and non-linear models perform best, and whether differences in predictive performance translate into economically meaningful outcomes.			
					
## Scripts

| Script            | Description                                                         			    	          |
| :---------------- | :---------------------------------------------------------------------------------------------- |
| `main.py`		    | Entry point for running the full pipeline                            			     	          |
| `simulate.py`     | Generates synthetic datasets using configurable parameter grids                                 |
| `model.py`        | Implements Elastic Net and XGBoost on synthetic data                   			         	  |
| `validation.py`   | Constructs model trading positions, calculates transaction costs, PnL and performance metrics   |
| `postProcess.py`  | Aggregates run-level performance metrics                                                        |
| `plot.py`         | Plots various figures related to performance metrics                    		        		  |
| `recovery.py`     | Validates existing Parquet outputs and identifies incomplete tasks for recovery            	  |
| `config.py`       | Handles parameter loading and default parameters if no json or experimental folder is provided  |
| `log.py`          | Handles logging, output saving, and audit file creation                       				  |

## Methods

**Model:** 
Elastic Net (linear baseline) versus XGBoost (nonlinear model)

**Performance and Trading Metrics:**
Per run
* Maximum Drawdown (Net)
* Sharpe Ratio (Gross/Net)
* Turnover (Total)

Observation-level results
* Profit and Loss (Gross/Net)
* Trading costs
* Trading positions and position changes
* Profit and Loss and Drawdown (Cumulative)

## Installation

```bash
pip install -r requirements.txt
```

## Dependencies

```txt
joblib==1.5.3
numpy==2.4.2
pandas==2.2.3
plotly==6.5.2
psutil==7.2.2
pyarrow==23.0.1
scikit-learn==1.8.0
scipy==1.17.1
xgboost==3.2.0
```

## Example Usage

```bash
python main.py
python main.py --configuration path/to/config.json
python main.py --configuration path/to/experimentFolder/YYYYMMDD_HHMMSS_HASH
python main.py --resume path/to/experiment_directory
```

A default execution creates a new experiment using the parameters defined in `config.py`. 
The `--configuration` option creates a new experiment using parameters loaded from a JSON file or an existing experiment directory. 
The `--resume` option instead continues an existing experiment in place, validating previously generated outputs and executing only tasks identified as missing or incomplete.

## Optional Arguments

| Arguments                | Description		                                                                            | Conflicts                             | Defaults   |
| :----------------------- |:-----------------------------------------------------------------------------------------------|:--------------------------------------|:-----------|
| `--configuration` `-c`   | Takes a previous configuration json or an experimental folder to load parameters               | `--resume`                            | `None`     |
| `--output` `-o`          | Output directory for the experiment   		   	                                                | `--resume`                            | `./audit/` |
| `--resume` `-r` 	   	   | Takes a previous experiment folder and checks missingness of outputs and completes if required | `--configuration` `--seed` `--output` | `None`     |
| `--seed` `-s`	   		   | Sets seed for the experiment                       										    | `--resume` `--configuration`          | `42`       |
| `--threads` `-t` 	   	   | Sets the number of parallel workers used during simulation execution                           | `None`                                | `-2`       |

## Output Structure (assuming default file path)
```txt
./audit/
└── YYYYMMDD_HHMMSS_HASH/
    └── simulation/                                  # Folder containing all information after simulation
        ├── config.json                              # JSON file that stores all configurable information at the time of running
        ├── logFile.txt                              # Log file storing run date and time, wall clock time, error messages, and exit status
        ├── logFile_Resume1.txt                      # Iterative logfile produced after `--resume` has been utilised
        ├── figures/                                 # Figures plotted using the metrics of the synthetic data
        ├── simulationRunData/                       # Folder containing outputs from individual simulation runs
        │   ├── simulationMetrics/                   # Metrics of every combination of parameters, per run
        │   └── simulationResults/                   # Raw output of every combination of parameters, per run
        └── simulationSummary/                       # Contains aggregated data from all runs
            └── summaryAgg_seed{seed}.parquet        # Table of aggregated metrics for each parameter combination                                                     
```

## Status

**This is an ongoing project.**

The simulation framework is implemented and has undergone reproducibility and checkpoint-recovery validation. Current work focuses on analysing model behaviour across simulated data-generating processes and extending the evaluation to real-world financial datasets. 

**Next phase: real-data validation, multi-asset backtesting and portfolio-level analysis**

## Recent Updates
### December 2026

The simulation framework has undergone a substantial engineering update to improve experiment reproducibility, fault tolerance and execution management.

Key additions include:

- **Configuration-driven execution:** Experiments can be initiated using default parameters, existing JSON configurations or configuration files recovered automatically from previous experiment directories.
- **Deterministic checkpoint recovery:** Interrupted or incomplete experiments can be resumed without rerunning completed simulations, preserving the original task-specific random states.
- **Parquet integrity validation:** Existing outputs are checked for missing files, expected schemas, row counts and readable metadata before being accepted as complete.
- **Experiment traceability:** SHA-256 configuration hashing, structured output directories and cumulative execution logs provide an auditable history of each experiment.

**Validation:** Recovery was tested by removing outputs associated with 44 tasks from a completed 160-task experiment. The framework successfully regenerated the missing outputs, with all 320 Parquet DataFrames matching an independently completed reference experiment exactly.
