# CS 412 Continual Learning with Gradient Descent

Verifies and extends Taheri et al. (ICML 2026) on sequential 4D XOR tasks (Task 1 uses features 1–2; Task 2 uses features 3–4) in two phases:
1. **Phase 1 (Clean Baseline):** Verifies catastrophic forgetting and static L2 bias control on clean 4D XOR clusters (`noise_std=0.2`).
2. **Phase 2 (Noisy Stress Test):** Compares naive sequential training, joint training, static L2, EWC, capacity scaling, layer freezing, experience replay, and a 2-layer quadratic network under continuous spreads (`[-2, 2]`), heavy Gaussian noise (`noise_std=0.8`), and 25% label flips.

## Setup

1. Install PyTorch from https://pytorch.org.
2. `pip install numpy pandas scikit-learn matplotlib`

## Run (from the repo root)

```bash
python generate_data.py
python model.py
python run_experiments.py
