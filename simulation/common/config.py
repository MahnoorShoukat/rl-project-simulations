"""
Shared settings so every simulation uses the SAME agents and hyperparameters.
(Reproducibility - paper Section 3, "Encourage peer review".)
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"

SEEDS = [0, 1, 2, 3, 4]
QUICK_SEEDS = [0, 1]

# Gym's classic definition of "solved": the average return over
# 100 consecutive episodes reaches the environment's reward_threshold.
SOLVED_WINDOW = 100

# ---------------------------------------------------------------- agents ---
# Q-learning grid tuned for CartPole: discretise only the region where the
# pole is still alive (|x| <= 2.4, |theta| <= 0.21 rad), and ignore the cart
# position/velocity (1 bin each). Same agent CODE, different hyperparameters.
CARTPOLE_BOUNDS = ([-2.4, -3.0, -0.21, -3.5], [2.4, 3.0, 0.21, 3.5])
Q_CARTPOLE = dict(n_bins=(1, 1, 6, 12), bounds=CARTPOLE_BOUNDS, eps_end=0.01)

# One generic Q-learning configuration used unchanged on EVERY environment
# in Simulation 1 (no environment-specific tuning at all).
Q_GENERIC = dict(n_bins=6, eps_start=0.1, eps_end=0.01)

REINFORCE = dict(lr=0.01)
