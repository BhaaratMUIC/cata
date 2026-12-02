# Analyzing the Theory of Continual Learning with Gradient Descent for Neural Networks

**Course:** CS-412 Machine Learning Project (University of Illinois Chicago)  
**Author:** Bhaarat Mohanta  
**Track:** Theory-Oriented  

## Overview

This repository contains code and implementation in order to both verify and expand upon the ICML 2026 paper:

> **On the Theory of Continual Learning with Gradient Descent for Neural Networks**  
> Hossein Taheri, Avishek Ghosh, and Arya Mazumdar (ICML 2026)

Gradient descent is effective for single-task optimization, but neural networks trained sequentially suffer from **catastrophic forgetting**, where learning a new task overwrites weights critical to earlier tasks. While prior theoretical work focuses primarily on linear models, this project evaluates non-linear continual learning using synthetic 4-dimensional XOR cluster tasks, margin-based Hinge Loss, and parameter regularization.

## Key Features & Experiments

- **4D Synthetic XOR Benchmark:** Non-contradictory sequential tasks where Task 1 relies on features 1–2 and Task 2 relies on features 3–4.
- **Phase 1 (Clean Baseline Verification):** Verifies catastrophic forgetting on a standard MLP (16 hidden units, ReLU, raw logit output, SGD `lr=0.05`) and evaluates static $L_2$ weight anchoring (`BiasControlledNet`).
- **Phase 2 (Noisy Stress Testing):** Evaluates models across 5 random seeds under continuous feature spreads (`[-2.0, 2.0]`), Gaussian noise ($\sigma = 0.8$), and 25% label inversion across six setups:
  1. Static $L_2$ regularization sweep ($\lambda \in [0.0005, 0.5]$)
  2. Elastic Weight Consolidation (EWC) via the Fisher Information Matrix ($\lambda \in [10, 10000]$)
  3. Network capacity scaling (4 to 256 hidden neurons)
  4. Layer freezing
  5. Experience replay ablation (0% to 50% Task 1 buffer)
  6. Architecture comparison (Deep ReLU MLP vs. 2-Layer Quadratic Network)

## Summary of Results

### Phase 1: Clean 4D XOR

| Method | Task 1 Retention | Task 2 Acquisition |
| :--- | :---: | :---: |
| Naive Sequential (No Penalty) | 66.00% | 100.00% |
| Static Bias Control ($\lambda = 0.5$) | 100.00% | 58.00% |
| Static Bias Control ($\lambda = 0.01$) | 83.00% | 100.00% |

### Phase 2: Noisy Stress Tests (5-Seed Mean $\pm$ Std)

- **Naive Sequential (Lower Bound):** `50.90 ± 0.93%` (Task 1) / `62.10 ± 1.37%` (Task 2)
- **Joint Training (Upper Bound):** `59.85 ± 1.27%` (Task 1) / `57.15 ± 0.77%` (Task 2)
- **Static $L_2$ ($\lambda = 0.1$):** `58.00 ± 1.65%` (Task 1) / `57.20 ± 1.07%` (Task 2)
- **Experience Replay (50% Buffer):** `57.05 ± 0.46%` (Task 1) / `58.10–62.70%` (Task 2)
- **Key Takeaways:** Static $L_2$ ($\lambda = 0.1$) and Experience Replay delivered the most consistent retention under heavy noise, EWC showed higher variance across seeds due to noisy gradients, and hidden-layer width showed diminishing returns past 16–32 neurons.

## Repository Structure

```text
.
├── generate_data.py    # Synthetic 4D XOR cluster generation (clean & noisy)
├── model.py            # MLP, BiasControlledNet, EWC, and training/evaluation logic
├── figs/               # Experiment plots generated from Phase 2 evaluations
└── reports/            # LaTeX source files for proposal, intermediate, and final reports
