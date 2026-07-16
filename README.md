# ⚽ FIFA World Cup 2026 Final Simulator

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=flat&logo=numpy&logoColor=white)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org/)

A Python-based predictive analytics engine that leverages Monte Carlo methods and bivariate Poisson distribution modeling to simulate and analyze the FIFA World Cup 2026 Final matchup. 

By calculating team-specific performance index metrics from real-time tournament data, the simulator bypasses media bias to generate stable, data-driven probability distributions over thousands of match iterations.

---

## 🚀 Key Features

* **Poisson Goal Modeling:** Translates offensive and defensive metrics into expected goals ($\lambda$) distributions.
* **Monte Carlo Simulation Loop:** Simulates up to 100,000+ match instances simultaneously to build precise aggregate probability matrices.
* **Knockout Resolution Engine:** Simulates golden goal/extra-time variations using custom tactical balance metrics for penalty shootouts.
* **Rich Data Visualization:** Generates 2x2 analytical dashboards featuring win probabilities, score heatmaps, goal margins, and distribution curves.
* **Dashboard-Ready Exports:** Automatically writes simulation outcomes directly to structured `.csv` and `.json` files.

---

## 📊 The Mathematical Concept

The prediction engine relies on the fact that football scoring events are low-frequency, independent events that conform tightly to a **Poisson Distribution**:

$$P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}$$

### Core Workflow

1. **Calculate Baseline Strength:** Evaluates historical performance ratios:
   * **Attack Strength:** $\text{Goals For per Game} / \text{Finalist Average Goals For per Game}$
   * **Defense Weakness:** $\text{Goals Against per Game} / \text{Finalist Average Goals Against per Game}$
2. **Compute Match Expected Goals ($\lambda$):** Cross-multiplies baseline traits against the opponent:
   $$\lambda_{\text{Team A}} = \text{BASE\_LAMBDA} \times \text{AttackStrength}_{\text{Team A}} \times \text{DefenceWeakness}_{\text{Team B}}$$
3. **Iterative Simulation:** Runs thousands of statistical loops, pulling random discrete outputs from the parameterized Poisson curve.

