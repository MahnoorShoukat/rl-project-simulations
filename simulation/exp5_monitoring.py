"""
SIMULATION 5 - Monitoring: learning curves and videos from the environment
===========================================================================
Owner: Member 5
Paper: Section 3, "Monitoring by default" (and "Encourage peer review":
       videos + learning curves are the evidence shared with others).

Claim being demonstrated
    In the paper, environments came wrapped in a Monitor that records every
    step() and reset(), can record videos periodically, and is "sufficient
    to produce learning curves".

    Modern Gymnasium no longer monitors by default; the same job is done by
    opt-in wrappers:
        RecordEpisodeStatistics  -> return / length / time of every episode
        RecordVideo              -> mp4 videos of chosen episodes

What we do
    Wrap CartPole-v1 with both wrappers, train REINFORCE, and build every
    output ONLY from what the wrappers recorded:
        * monitor.csv          - one row per episode (like the 2016 Monitor)
        * learning_curve.png   - from the wrapper's data, not the agent's
        * videos/*.mp4         - episodes 1, 250, 500 and 1000
        * filmstrip.png        - frames from the first and last video, for
                                 slides and the (printed) report

What to look for
    * The agent code is untouched - monitoring is added around the
      environment, so it works for any agent.
    * The videos show learning: the pole falls within a second in
      episode 1 and stays up in episode 1000.
"""

from __future__ import annotations

import shutil

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gymnasium.wrappers import RecordEpisodeStatistics, RecordVideo

from common.agents import ReinforceAgent
from common.cli import parse_args
from common.config import REINFORCE, RESULTS_DIR
from common.metrics import moving_average
from common.plotting import INK, INK_2, apply_style, color_of, save
from common.runner import train

OUT = RESULTS_DIR / "exp5_monitoring"
ENV = "CartPole-v1"
SEED = 0
N_EPISODES = 1000


def video_path(folder, episode):
    return folder / f"cartpole-episode-{episode}.mp4"


def filmstrip(videos: dict, path, n_frames: int = 5):
    """videos: {title: mp4 path} -> one row of evenly spaced frames per video."""
    from moviepy import VideoFileClip

    fig, axes = plt.subplots(len(videos), n_frames, figsize=(2.6 * n_frames, 2.1 * len(videos)))
    for row, (title, vp) in enumerate(videos.items()):
        with VideoFileClip(str(vp)) as clip:
            times = np.linspace(0, max(clip.duration - 1e-3, 0), n_frames)
            for col, t in enumerate(times):
                ax = axes[row, col]
                ax.imshow(clip.get_frame(t))
                ax.set_xticks([]), ax.set_yticks([])
                ax.grid(False)
                for s in ax.spines.values():
                    s.set_visible(False)
                ax.set_title(f"t = {t:.1f}s", fontsize=8.5, color=INK_2, loc="center",
                             fontweight="normal")
                if col == 0:
                    ax.set_ylabel(title, fontsize=10, color=INK, rotation=0, ha="right",
                                  va="center", labelpad=10)
    fig.suptitle("Frames from videos recorded by the RecordVideo wrapper",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return save(fig, path)


def main(quick: bool = False, parallel: bool = True):  # parallel unused: one run
    apply_style()
    n = 300 if quick else N_EPISODES
    record = sorted({1, n // 4, n // 2, n})

    video_dir = OUT / "videos"
    if video_dir.exists():
        shutil.rmtree(video_dir)

    # ------------------------------------------- the monitored environment
    env = gym.make(ENV, render_mode="rgb_array")
    env = RecordVideo(env, video_folder=str(video_dir), name_prefix="cartpole",
                      episode_trigger=lambda episode_id: episode_id in record)
    env = RecordEpisodeStatistics(env, buffer_length=n)
    env.reset(seed=SEED)            # episode_id 0 (not recorded, not counted)
    env.action_space.seed(SEED)

    agent = ReinforceAgent(env, seed=SEED, **REINFORCE)   # unchanged agent
    returns, lengths, _ = train(env, agent, n)
    times = np.asarray(env.time_queue, dtype=np.float64)
    env.close()                      # finishes the last video

    # ----------------------------------------- monitor.csv (wrapper data)
    monitor = pd.DataFrame({"episode": np.arange(1, n + 1), "return": returns,
                            "length": lengths, "episode_seconds": times,
                            "video_recorded": [e in record for e in range(1, n + 1)]})
    OUT.mkdir(parents=True, exist_ok=True)
    monitor.to_csv(OUT / "monitor.csv", index=False)

    # ------------------------------------------------- learning curve ----
    fig, ax = plt.subplots(figsize=(10, 4.8))
    c = color_of("REINFORCE")
    x = monitor["episode"].to_numpy()
    ax.plot(x, returns, color=c, alpha=0.25, lw=1, label="return of each episode")
    ax.plot(x, moving_average(returns, 100), color=c, lw=2, label="100-episode moving average")
    for e in record:
        ax.plot(e, returns[e - 1], marker="o", ms=9, color=c,
                markeredgecolor="white", markeredgewidth=2, zorder=5)
        ax.annotate(f"video: ep {e}\nreturn {returns[e - 1]:.0f}", xy=(e, returns[e - 1]),
                    xytext=(0, 14), textcoords="offset points", ha="center", fontsize=8.5,
                    color=INK, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d0d0d0", lw=0.8))
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return")
    ax.set_xlim(left=0)
    ax.set_ylim(0, 580)
    ax.legend(loc="upper left")
    ax.set_title("Learning curve built only from RecordEpisodeStatistics data")
    fig.text(0.01, -0.03, f"REINFORCE on {ENV}, seed {SEED}. Large dots = episodes recorded "
             "as video by RecordVideo.", fontsize=9, color=INK_2)
    fig.tight_layout()
    curve_path = save(fig, OUT / "learning_curve.png")

    videos = sorted(video_dir.glob("*.mp4"), key=lambda p: int(p.stem.rsplit("-", 1)[-1]))
    strip = filmstrip({f"Episode {record[0]}\n(untrained)": video_path(video_dir, record[0]),
                       f"Episode {record[-1]}\n(trained)": video_path(video_dir, record[-1])},
                      OUT / "filmstrip.png")

    summary = pd.DataFrame([{"what the wrappers recorded": k, "value": v} for k, v in {
        "episodes logged": len(monitor),
        "total environment steps": int(lengths.sum()),
        "videos saved": len(videos),
        "first-episode return": f"{returns[0]:.0f}",
        "last-100 average return": f"{returns[-100:].mean():.0f}",
    }.items()])
    print("\n" + summary.to_string(index=False))
    print(f"\nSaved -> {OUT / 'monitor.csv'}\n         {curve_path}\n         {strip}")
    for v in videos:
        print(f"         {v}")
    return dict(table=summary, monitor=monitor, figures=[curve_path, strip], videos=videos)


if __name__ == "__main__":
    main(**parse_args(__doc__.splitlines()[1]))
