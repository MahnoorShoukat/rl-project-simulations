"""
SIMULATION 2 - Environments, not agents: online vs batch agents
================================================================
Owner: Member 2
Paper: Section 3, "Environments, not agents".

Claim being demonstrated
    Gym only standardises the ENVIRONMENT. Because it imposes no agent
    interface, completely different agent designs plug into the same
    environment. The paper names two styles:
      * "online learning": the agent takes (observation, reward, done) at
        each timestep and updates incrementally      -> Q-learning
      * "batch update": the agent is called with the observation only; the
        reward is collected separately and used later -> REINFORCE

What we do
    Train both agents on the identical CartPole-v1 environment and count
    how they interact with it: how many learning updates each one makes,
    and how often.

What to look for
    * Both agents use exactly the same env.reset() / env.step() calls
      (compare the two run_episode methods in common/agents.py).
    * Online: one update per timestep (tens of thousands).
      Batch: one update per episode (hundreds).
    * Both still learn the task - the environment never had to change.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.cli import fmt, parse_args
from common.config import Q_CARTPOLE, QUICK_SEEDS, REINFORCE, RESULTS_DIR
from common.plotting import INK, apply_style, color_of, direct_labels, plot_learning_curves, save
from common.runner import Job, run_jobs

OUT = RESULTS_DIR / "exp2_online_vs_batch"
ENV = "CartPole-v1"
AGENTS = {"Q-learning": ("online", Q_CARTPOLE), "REINFORCE": ("batch", REINFORCE)}
SEEDS = [0, 1, 2]
N_EPISODES = 1000


def main(quick: bool = False, parallel: bool = True):
    apply_style()
    seeds = QUICK_SEEDS if quick else SEEDS
    n = 250 if quick else N_EPISODES

    jobs = [Job(env_id=ENV, agent=a, n_episodes=n, seed=s, agent_kwargs=kw)
            for a, (_, kw) in AGENTS.items() for s in seeds]
    results = run_jobs(jobs, parallel=parallel)

    rows = []
    for a, (style, _) in AGENTS.items():
        rs = [r for r in results if r.job.agent == a]
        steps = np.array([r.lengths.sum() for r in rs])
        updates = np.array([r.n_updates for r in rs])
        final = np.array([r.final_eval[ENV][0] for r in rs])
        rows.append({
            "agent": a,
            "style (paper, Sec. 3)": style,
            "learns from": "(obs, reward, done) every step" if style == "online"
                           else "whole episode, after it ends",
            "env timesteps used": fmt(steps.mean()),
            "learning updates": fmt(updates.mean()),
            "timesteps per update": fmt((steps / updates).mean(), digits=1),
            "final performance (greedy, 100 ep)": fmt(final.mean(), final.std()),
            "training time (s)": fmt(np.mean([r.train_seconds for r in rs]), digits=1),
        })
    table = pd.DataFrame(rows)

    # --------------------------------------------------------- figure ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4))
    curves = {a: [r.returns for r in results if r.job.agent == a] for a in AGENTS}
    plot_learning_curves(ax1, curves, thresholds=[(475, "solved threshold (475)")])
    ax1.set_title("Learning curves on CartPole-v1")

    ends = {}
    for a, (style, _) in AGENTS.items():
        rs = [r for r in results if r.job.agent == a]
        # Online: one update per timestep. Batch: one update per episode.
        cum = [np.cumsum(r.lengths) if style == "online" else np.arange(1, len(r.lengths) + 1)
               for r in rs]
        mean = np.mean(np.vstack(cum), axis=0)
        x = np.arange(1, len(mean) + 1)
        ax2.plot(x, mean, color=color_of(a), label=f"{a} ({style})")
        ends[f"{a} ({style})"] = (x[-1], mean[-1])
    ax2.set_yscale("log")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Cumulative learning updates (log scale)")
    ax2.set_xlim(left=0)
    ax2.set_title("Number of learning updates")
    direct_labels(ax2, ends)

    fig.suptitle("Q-learning (online) vs REINFORCE (batch) on the same environment",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, -0.04, f"CartPole-v1, mean of {len(seeds)} seeds; band = ±1 std.",
             fontsize=9, color="#666666")
    fig.tight_layout()
    fig_path = save(fig, OUT / "online_vs_batch.png")

    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "results.csv", index=False)
    print("\nResults:")
    print(table.to_string(index=False))
    print(f"\nSaved figure -> {fig_path}")
    return dict(table=table, figure=fig_path)


if __name__ == "__main__":
    main(**parse_args(__doc__.splitlines()[1]))
