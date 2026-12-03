"""
SIMULATION 3 - Sample complexity vs final performance  (main experiment)
=========================================================================
Owner: Member 3
Paper: Section 2 (goal: high performance "in as few episodes as possible")
       and Section 3, "Emphasize sample complexity, not just final
       performance".

Claim being demonstrated
    An RL algorithm should be judged on TWO axes:
      1. final performance  - average reward per episode after learning
      2. sample complexity  - how many episodes it needs before its average
                              performance exceeds a threshold
    Final performance alone can be inflated by spending more computation,
    "making it a comparison of computational resources rather than
    algorithm quality".

What we do
    Random vs Q-learning vs REINFORCE on CartPole-v1, 5 seeds each.
    * Final performance: greedy evaluation over 100 episodes after training.
    * Sample complexity: first episode at which the 100-episode moving
      average reaches the threshold - measured for TWO thresholds
      (195 = CartPole-v0's threshold, 475 = CartPole-v1's threshold),
      because the paper admits the threshold is chosen "in an ad-hoc way".
    * Performance vs training budget: greedy evaluation every 100 episodes,
      showing how more training (compute) changes the "final" number.

What to look for
    * Which agent is "better" depends on which axis you look at.
    * The answer can also depend on the (ad-hoc) threshold.
    * Counting episodes vs counting timesteps gives different pictures
      (CartPole episodes get longer as the agent improves).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.cli import fmt, parse_args
from common.config import Q_CARTPOLE, QUICK_SEEDS, REINFORCE, RESULTS_DIR, SEEDS, SOLVED_WINDOW
from common.metrics import episodes_to_threshold, summarize, timesteps_to_threshold
from common.plotting import (INK_2, LINESTYLES, apply_style, color_of, direct_labels,
                             plot_learning_curves, save)
from common.runner import Job, run_jobs

OUT = RESULTS_DIR / "exp3_sample_complexity"
ENV = "CartPole-v1"
AGENTS = {"Random": {}, "Q-learning": Q_CARTPOLE, "REINFORCE": REINFORCE}
THRESHOLDS = [195, 475]
N_EPISODES = 1000
EVAL_EVERY = 100


def main(quick: bool = False, parallel: bool = True):
    apply_style()
    seeds = QUICK_SEEDS if quick else SEEDS
    n = 300 if quick else N_EPISODES
    eval_every = 50 if quick else EVAL_EVERY

    jobs = [Job(env_id=ENV, agent=a, n_episodes=n, seed=s, agent_kwargs=kw,
                eval_every=eval_every, eval_episodes=20)
            for a, kw in AGENTS.items() for s in seeds]
    results = run_jobs(jobs, parallel=parallel)

    # ---------------------------------------------------------- table ----
    rows = []
    for a in AGENTS:
        rs = [r for r in results if r.job.agent == a]
        final = np.array([r.final_eval[ENV][0] for r in rs])
        row = {"agent": a,
               "final performance (greedy, 100 ep)": fmt(final.mean(), final.std())}
        for thr in THRESHOLDS:
            eps = [episodes_to_threshold(r.returns, thr, SOLVED_WINDOW) for r in rs]
            steps = [timesteps_to_threshold(r.returns, r.lengths, thr, SOLVED_WINDOW) for r in rs]
            m, sd, k = summarize(eps)
            ms, sds, _ = summarize(steps)
            row[f"episodes to {thr}"] = fmt(m, sd)
            row[f"timesteps to {thr}"] = fmt(ms, sds)
            row[f"seeds reaching {thr}"] = f"{k}/{len(rs)}"
        rows.append(row)
    table = pd.DataFrame(rows)

    # ----------------------------------------------- figure 1: curves ----
    fig, ax = plt.subplots(figsize=(9.5, 5))
    curves = {a: [r.returns for r in results if r.job.agent == a] for a in AGENTS}
    plot_learning_curves(ax, curves, window=SOLVED_WINDOW,
                         thresholds=[(195, "threshold A: 195 (CartPole-v0's)"),
                                     (475, "threshold B: 475 (CartPole-v1's)")])
    ax.set_title("Learning curves on CartPole-v1")
    fig.text(0.01, -0.03,
             f"Mean of {len(seeds)} seeds; band = ±1 std across seeds. Sample complexity = "
             f"first episode where this curve crosses a threshold.", fontsize=9, color=INK_2)
    fig.tight_layout()
    fig1 = save(fig, OUT / "learning_curves.png")

    # -------------------------------------- figure 2: training budget ----
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ends = {}
    for a in AGENTS:
        rs = [r for r in results if r.job.agent == a]
        x = np.array([c[0] for c in rs[0].checkpoints])
        y = np.array([[c[1] for c in r.checkpoints] for r in rs])
        mean, std = y.mean(axis=0), y.std(axis=0)
        c = color_of(a)
        ax.plot(x, mean, color=c, ls=LINESTYLES.get(a, "-"), marker="o", ms=5,
                markeredgecolor="white", markeredgewidth=1.5, label=a)
        ax.fill_between(x, mean - std, mean + std, color=c, alpha=0.15, lw=0)
        ends[a] = (x[-1], mean[-1])
    ax.set_xlabel("Training budget (episodes of experience)")
    ax.set_ylabel("Greedy performance (mean of 20 eval episodes)")
    ax.set_xlim(left=0)
    ax.set_title("Greedy performance at different training budgets")
    direct_labels(ax, ends)
    fig.text(0.01, -0.03, "Each point: the policy evaluated without exploration after that many "
             "training episodes. Band = ±1 std across seeds.", fontsize=9, color=INK_2)
    fig.tight_layout()
    fig2 = save(fig, OUT / "performance_vs_budget.png")

    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "results.csv", index=False)
    # Raw per-episode data (used by make_demo_videos.py for the animated race)
    pd.DataFrame([{"agent": r.job.agent, "seed": r.job.seed, "episode": i + 1,
                   "return": ret, "length": int(ln)}
                  for r in results for i, (ret, ln) in enumerate(zip(r.returns, r.lengths))]
                 ).to_csv(OUT / "episodes.csv", index=False)
    pd.DataFrame([{"agent": r.job.agent, "seed": r.job.seed, "episodes_trained": ep,
                   "greedy_return": v} for r in results for ep, v in r.checkpoints]
                 ).to_csv(OUT / "performance_vs_budget.csv", index=False)
    print("\nResults:")
    print(table.to_string(index=False))
    print(f"\nSaved figures -> {fig1}\n                 {fig2}")
    return dict(table=table, figures=[fig1, fig2])


if __name__ == "__main__":
    main(**parse_args(__doc__.splitlines()[1]))
