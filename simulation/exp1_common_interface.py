"""
SIMULATION 1 - One interface, many environments
================================================
Owner: Member 1
Paper: Introduction ("a diverse collection of tasks ... with a common
       interface"), Section 3 ("Environments, not agents"), Section 4.

Claim being demonstrated
    Gym exposes very different problems through ONE interface
    (reset / step), so the SAME agent code - with the SAME hyperparameters -
    runs on all of them without modification.

What we do
    Run three agent classes (Random, Q-learning, REINFORCE) with one fixed,
    generic configuration on three different classic-control environments.
    Nothing in the agent code knows which environment it is talking to.

What to look for
    * The code runs everywhere unchanged (the interface works).
    * The same algorithm does well on one task and badly on another:
      a common interface is what makes such a comparison of GENERALITY
      possible at all (paper, Introduction: "general algorithms ...
      without problem-specific engineering").
"""

from __future__ import annotations

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.cli import fmt, parse_args
from common.config import Q_GENERIC, QUICK_SEEDS, REINFORCE, RESULTS_DIR
from common.plotting import apply_style, plot_learning_curves, save
from common.runner import Job, run_jobs

OUT = RESULTS_DIR / "exp1_common_interface"

# Episode budget per environment (episodes are of very different lengths).
ENVS = {"CartPole-v1": 500, "Acrobot-v1": 300, "MountainCar-v0": 1000}
AGENTS = {"Random": {}, "Q-learning": Q_GENERIC, "REINFORCE": REINFORCE}
SEEDS = [0, 1, 2]


def describe_envs(env_ids):
    """What Gym's registry and spaces tell us about each environment."""
    rows = []
    for eid in env_ids:
        spec = gym.spec(eid)
        env = gym.make(eid)
        rows.append({
            "environment": eid,
            "observation space": f"Box{env.observation_space.shape}",
            "action space": f"Discrete({env.action_space.n})",
            "max steps / episode": spec.max_episode_steps,
            "solved threshold": spec.reward_threshold,
            "reward signal": {"CartPole-v1": "+1 every step alive (dense)",
                              "Acrobot-v1": "-1 every step until goal (sparse)",
                              "MountainCar-v0": "-1 every step until goal (sparse)"}.get(eid, ""),
        })
        env.close()
    return pd.DataFrame(rows)


def main(quick: bool = False, parallel: bool = True):
    apply_style()
    seeds = QUICK_SEEDS if quick else SEEDS
    budgets = {e: (n // 4 if quick else n) for e, n in ENVS.items()}

    spec_table = describe_envs(ENVS)
    print("\nEnvironments (all accessed through the same reset/step API):")
    print(spec_table.to_string(index=False))

    jobs = [Job(env_id=e, agent=a, n_episodes=budgets[e], seed=s, agent_kwargs=kw)
            for e in ENVS for a, kw in AGENTS.items() for s in seeds]
    results = run_jobs(jobs, parallel=parallel)

    # ---------------------------------------------------------- table ----
    rows = []
    for e in ENVS:
        rand = np.mean([r.final_eval[e][0] for r in results
                        if r.job.env_id == e and r.job.agent == "Random"])
        for a in AGENTS:
            rs = [r for r in results if r.job.env_id == e and r.job.agent == a]
            final = np.array([r.final_eval[e][0] for r in rs])
            rows.append({
                "environment": e,
                "agent": a,
                "final performance (greedy, 100 ep)": fmt(final.mean(), final.std()),
                "improvement over random": "-" if a == "Random" else f"{final.mean() - rand:+.0f}",
                "solved threshold": gym.spec(e).reward_threshold,
                "_final_mean": final.mean(),
            })
    table = pd.DataFrame(rows)

    # --------------------------------------------------------- figure ----
    fig, axes = plt.subplots(1, len(ENVS), figsize=(15, 4.4))
    for ax, e in zip(axes, ENVS):
        curves = {a: [r.returns for r in results if r.job.env_id == e and r.job.agent == a]
                  for a in AGENTS}
        thr = gym.spec(e).reward_threshold
        plot_learning_curves(ax, curves, window=50, thresholds=[(thr, f"solved threshold ({thr:g})")],
                             y_label="Return (50-episode moving average)" if ax is axes[0] else "")
        ax.set_title(e)
    fig.suptitle("Same agent code and settings on three environments",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, -0.04, f"Mean of {len(seeds)} seeds; band = ±1 std across seeds.",
             fontsize=9, color="#666666")
    fig.tight_layout()
    fig_path = save(fig, OUT / "learning_curves.png")

    OUT.mkdir(parents=True, exist_ok=True)
    spec_table.to_csv(OUT / "environments.csv", index=False)
    table.drop(columns="_final_mean").to_csv(OUT / "results.csv", index=False)
    print("\nResults:")
    print(table.drop(columns="_final_mean").to_string(index=False))
    print(f"\nSaved figure -> {fig_path}")
    return dict(spec_table=spec_table, table=table.drop(columns="_final_mean"), figure=fig_path)


if __name__ == "__main__":
    main(**parse_args(__doc__.splitlines()[1]))
