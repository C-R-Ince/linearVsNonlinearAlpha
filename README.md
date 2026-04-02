# linearVsNonlinearAlpha

Investigating when linear and non-linear models diverge using controlled simulation and multi-asset backtesting.

This ongoing project investigates when increased model complexity translates into economically meaningful improvements in financial forecasting.

It focuses on identifying the conditions under which non-linear models provide an advantage over linear models in noisy, non-stationary financial systems, and whether that advantage survives trading costs.

The work combines controlled simulation with multi-asset backtesting to separate statistical improvements from implementable alpha.

---

## Research Hypothesis

**H₀ (Null Hypothesis):**  
There is no difference between linear and non-linear models in their ability to derive relationships from noisy, non-stationary financial systems. 

**H₁ (Alternative Hypothesis):**  
Data characteristics determine model efficacy and influence which model class is appropriate for a given dataset. 

---

## Overview

This project builds a multi-model pipeline to evaluate model performance:

- Simulated data is used to replicate key characteristics of financial time series  
- Linear models are implemented using Elastic Net  
- Non-linear models are implemented using XGBoost  
- Models are validated using walk-forward backtesting with PnL simulation  
- Real-world data is used to assess whether observed effects persist in practice  

The goal is to determine under which data conditions linear and non-linear models perform best, and whether differences in predictive performance translate into economically meaningful outcomes.

---

## Status

**This is an ongoing project.**

Current work is focused on:

- constructing and validating simulation frameworks  
- testing robustness across different data-generating processes  
- establishing baseline behaviour of linear vs non-linear models under controlled conditions  

Real-data backtesting and portfolio-level analysis are being integrated iteratively.
