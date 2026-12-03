"""
SIMULATION 4 - Strict versioning for environments
==================================================
Owner: Member 4
Paper: Section 3, "Strict versioning for environments" (and "Encourage peer
       review" - results must be comparable to be reviewable).

Claim being demonstrated
    "If an environment changes, results before and after the change would
    be incomparable." So every change gets a new version number, e.g.
    CartPole-v0 -> CartPole-v1.

What we do
    Part A - read Gym's registry: what actually differs between v0 and v1?
    Part B - train the same agent (REINFORCE, same seeds, same
             hyperparameters) on each version.
    Part C - cross-evaluate: test every trained policy on BOTH versions.

What to look for
    * v0 and v1 use the same physics code; only the episode limit and
      the "solved" threshold differ - yet scores are not comparable.
    * The SAME policy gets a different score depending on which version
      it is evaluated on. Without the version in the name, a reader could
      not tell which number they are looking at.
"""

from __future__ import annotations

import re
import warnings

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.cli import fmt, parse_args
from common.config import QUICK_SEEDS, REINFORCE, RESULTS_DIR
from common.plotting import INK, INK_2, apply_style, color_of, plot_learning_curves, save
from common.runner import Job, run_jobs

OUT = RESULTS_DIR / "exp4_versioning"
VERSIONS = ["CartPole-v0", "CartPole-v1"]
SEEDS = [0, 1, 2]
N_EPISODES = 1000


def registry_table():
    rows = []
    for v in VERSIONS:
        s = gym.spec(v)
        rows.append({"environment id": v,
                     "entry point (physics code)": s.entry_point,
                     "max steps / episode": s.max_episode_steps,
                     "solved threshold": s.reward_threshold,
                     "max possible return": s.max_episode_steps})
    return pd.DataFrame(rows)


def main(quick: bool = False, parallel: bool = True):
    apply_style()
    seeds = QUICK_SEEDS if quick else SEEDS
    n = 300 if quick else N_EPISODES

    reg = registry_table()
    print("\nPart A - Gym registry:")
    print(reg.to_string(index=False))

    # The library itself enforces the versioning policy: creating an old
    # version triggers a warning that points to the newer one.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gym.make("CartPole-v0").close()
    deprecation = next((str(w.message) for w in caught if "out of date" in str(w.message)), None)
    if deprecation:
        print("\nGymnasium's own warning when creating CartPole-v0:")
        print("  " + re.sub(r"\x1b\[[0-9;]*m", "", deprecation))

    jobs = [Job(env_id=v, agent="REINFORCE", n_episodes=n, seed=s, agent_kwargs=REINFORCE,
                eval_env_ids=VERSIONS)
            for v in VERSIONS for s in seeds]
    results = run_jobs(jobs, parallel=parallel)

    rows = []
    for train_v in VERSIONS:
        rs = [r for r in results if r.job.env_id == train_v]
        for eval_v in VERSIONS:
            scores = np.array([r.final_eval[eval_v][0] for r in rs])
            thr = gym.spec(eval_v).reward_threshold
            rows.append({"trained on": train_v, "evaluated on": eval_v,
                         "score (greedy, 100 ep)": fmt(scores.mean(), scores.std()),
                         "threshold of eval version": thr,
                         "counts as solved?": f"{int((scores >= thr).sum())}/{len(scores)} seeds",
                         "_mean": scores.mean(), "_std": scores.std()})
    cross = pd.DataFrame(rows)

    # --------------------------------------------------------- figure ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    curves = {v: [r.returns for r in results if r.job.env_id == v] for v in VERSIONS}
    plot_learning_curves(ax1, curves, thresholds=[(195, "v0 solved (195)"), (475, "v1 solved (475)")])
    ax1.set_ylim(0, 540)
    ax1.set_title("Training on CartPole-v0 and CartPole-v1")

    width, gap = 0.36, 0.02
    xs = np.arange(len(VERSIONS))
    for k, eval_v in enumerate(VERSIONS):
        sub = cross[cross["evaluated on"] == eval_v]
        pos = xs + (k - 0.5) * (width + gap)
        bars = ax2.bar(pos, sub["_mean"], width, yerr=sub["_std"], color=color_of(eval_v),
                       edgecolor="white", linewidth=2, capsize=3, ecolor=INK_2,
                       label=f"evaluated on {eval_v}")
        for b, m, sd in zip(bars, sub["_mean"], sub["_std"]):
            ax2.annotate(f"{m:.0f}", xy=(b.get_x() + b.get_width() / 2, m + sd), xytext=(0, 4),
                         textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK)
    ax2.set_xticks(xs, [f"trained on\n{v}" for v in VERSIONS])
    ax2.set_ylabel("Greedy score (mean of 100 episodes)")
    ax2.set_ylim(0, 560)
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left")
    ax2.set_title("Each trained policy tested on both versions")

    fig.suptitle("Why environment versions must be explicit",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, -0.04, f"REINFORCE, mean of {len(seeds)} seeds; band / error bar = ±1 std. "
             "v0 and v1 share the same physics; only the time limit and threshold differ.",
             fontsize=9, color=INK_2)
    fig.tight_layout()
    fig_path = save(fig, OUT / "versioning.png")

    OUT.mkdir(parents=True, exist_ok=True)
    reg.to_csv(OUT / "registry.csv", index=False)
    cross_out = cross.drop(columns=["_mean", "_std"])
    cross_out.to_csv(OUT / "cross_evaluation.csv", index=False)
    print("\nPart C - Cross-evaluation:")
    print(cross_out.to_string(index=False))
    print(f"\nSaved figure -> {fig_path}")
    return dict(registry=reg, table=cross_out, figure=fig_path, warning=deprecation)


if __name__ == "__main__":
    main(**parse_args(__doc__.splitlines()[1]))
