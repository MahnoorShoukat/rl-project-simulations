"""
SIMULATION 6 - A tour of every environment family in the paper
===============================================================
Owner: Member 1
Paper: Section 4, "Environments" (and Figure 1).

Claim being demonstrated
    "OpenAI Gym contains a collection of Environments (POMDPs)" spanning very
    different kinds of problem - classic control, toy text, algorithmic,
    Atari, board games, 2D/3D robots, and later Box2D and VizDoom - all
    behind the same reset/step interface.

What we do
    One environment per family (10 in total), all created with gym.make()
    and all driven by the SAME RandomAgent code - even though observations
    range from a single integer to images to a 9x9x17 board tensor, and
    actions from 2 discrete buttons to 8 continuous motor torques.
    Where a simple agent can learn cheaply, we also train one:
        * Taxi (toy text)              - tabular Q-learning
        * Copy vs Reverse (algorithmic) - tabular Q-learning: Copy needs no
          memory and is solved; Reverse needs memory and stays at chance.
          This is the paper's "most of these tasks require memory".
    Atari, robots, Go and Doom need deep RL (millions of steps, GPUs) to
    learn, so for those we show the interface and a random baseline only.

Availability today (worth saying in the presentation)
    * Algorithmic tasks and Go were REMOVED from Gym after 2016. We rebuilt
      Copy/Reverse ourselves, and wrapped PettingZoo's Go (multi-agent
      library) back into the single-agent Gym API against a random opponent
      (the Pachi engine is not available).
    * Atari now ships separately (ale-py); MuJoCo became free and open
      source in 2022 (it needed a paid licence in 2016).
    * Version numbers moved on: Taxi-v3 is deprecated for Taxi-v4,
      LunarLander is at v3, MuJoCo robots at v5.

Outputs
    figure1_recreation.png   - one frame per environment (like paper Fig. 1)
    algorithmic_and_toytext.png - learning curves: Taxi, Copy vs Reverse
    environments.csv          - spaces, observation/action types, results
    ../demo_videos/sim6_environment_tour.mp4 - all 10 playing at once
"""

from __future__ import annotations

import warnings

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.agents import QLearningAgent, RandomAgent
from common.cli import fmt, parse_args
from common.config import QUICK_SEEDS, RESULTS_DIR
from common.custom_envs import register_all
from common.plotting import INK, INK_2, apply_style, plot_learning_curves, save
from common.runner import evaluate, make_monitored_env, train

warnings.filterwarnings("ignore")

OUT = RESULTS_DIR / "exp6_environment_tour"
VIDEO = RESULTS_DIR / "demo_videos" / "sim6_environment_tour.mp4"

# family, paper's words, env id today, note on availability, random eval episodes
ENVS = [
    ("Classic control", "small-scale tasks from the RL literature",
     "CartPole-v1", "unchanged since 2016 (now v1)", 20),
    ("Toy text", "small-scale tasks from the RL literature",
     "Taxi-v4", "Taxi-v3 is now deprecated for v4", 20),
    ("Algorithmic", "computations such as reversing sequences; most require memory",
     "AlgorithmicDemo/Copy-v0", "removed from Gym - rebuilt by us", 100),
    ("Algorithmic", "computations such as reversing sequences; most require memory",
     "AlgorithmicDemo/Reverse-v0", "removed from Gym - rebuilt by us", 100),
    ("Atari", "classic Atari games, screen images or RAM as input (ALE)",
     "ALE/Pong-v5", "now a separate package (ale-py)", 3),
    ("Board games", "Go on 9x9 / 19x19, Pachi engine as opponent",
     "BoardGameDemo/Go9x9-v0", "removed from Gym - PettingZoo Go, wrapped by us; random opponent", 20),
    ("2D robots (MuJoCo)", "control a robot in simulation (MuJoCo)",
     "HalfCheetah-v5", "MuJoCo free & open source since 2022", 3),
    ("3D robots (MuJoCo)", "control a robot in simulation (MuJoCo)",
     "Ant-v5", "MuJoCo free & open source since 2022", 3),
    ("Box2D (added later)", "open-source physics engine Box2D",
     "LunarLander-v3", "now v3", 20),
    ("VizDoom (added later)", "Doom game engine via VizDoom",
     "VizdoomBasic-v1", "separate package (vizdoom)", 10),
]

LEARN = {  # env id -> (episodes, Q-learning kwargs)
    "Taxi-v4": (5000, dict(alpha=0.5, eps_decay_episodes=3000)),
    "AlgorithmicDemo/Copy-v0": (1500, dict(eps_decay_episodes=1000)),
    "AlgorithmicDemo/Reverse-v0": (1500, dict(eps_decay_episodes=1000)),
}
SEEDS = [0, 1, 2]


def describe_space(space) -> str:
    if isinstance(space, gym.spaces.Discrete):
        return f"Discrete({space.n})"
    if isinstance(space, gym.spaces.Box):
        return f"Box{space.shape}"
    if isinstance(space, gym.spaces.Dict):
        return "Dict(" + ", ".join(f"{k}: {describe_space(v)}" for k, v in space.spaces.items()) + ")"
    return type(space).__name__


def obs_kind(env_id, space) -> str:
    if isinstance(space, gym.spaces.Discrete):
        return "a single integer (state id / symbol)"
    if "ALE" in env_id:
        return "RGB screen image (or 128-byte RAM)"
    if "Vizdoom" in env_id:
        return "first-person RGB image + game variables"
    if "Go" in env_id:
        return "board planes (stones + history)"
    return "vector of real numbers"


def act_kind(space) -> str:
    if isinstance(space, gym.spaces.Discrete):
        return f"discrete ({space.n} choices)"
    return f"continuous ({space.shape[0]} motor torques)"


def fit_box(frame: np.ndarray, w: int, h: int) -> np.ndarray:
    """Scale a frame to fit inside w x h, centred on white."""
    from PIL import Image

    img = Image.fromarray(frame)
    s = min(w / img.width, h / img.height)
    resample = Image.NEAREST if s > 1.5 else Image.LANCZOS   # keep Atari pixels crisp
    img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), resample)
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    canvas.paste(img, ((w - img.width) // 2, (h - img.height) // 2))
    return np.asarray(canvas)


def snapshot(env_id: str, steps: int = 40, seed: int = 0) -> np.ndarray:
    """Frame after a few random steps (a more interesting picture than step 0)."""
    env = gym.make(env_id, render_mode="rgb_array")
    env.reset(seed=seed)
    env.action_space.seed(seed)
    frame = env.render()
    for _ in range(steps):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            break
        frame = env.render()
    env.close()
    return frame


# ------------------------------------------------------------------ video ---
def tour_video(seconds: float = 10, fps: int = 25):
    """All environments playing at once with a random agent, auto-resetting."""
    from make_demo_videos import hstack, title_band, vstack, with_header, write_mp4

    hold = {"Taxi-v4": 5, "AlgorithmicDemo/Copy-v0": 12, "AlgorithmicDemo/Reverse-v0": 12,
            "BoardGameDemo/Go9x9-v0": 8, "VizdoomBasic-v1": 2}
    cells = []
    for family, _, eid, _, _ in ENVS:
        env = gym.make(eid, render_mode="rgb_array")
        env.reset(seed=0)
        env.action_space.seed(0)
        cells.append(dict(family=family, eid=eid, env=env, frame=env.render(), ep=1, t=0,
                          hold=hold.get(eid, 1)))
    frames = []
    for i in range(int(seconds * fps)):
        tiles = []
        for c in cells:
            if i % c["hold"] == 0 and i > 0:
                _, _, term, trunc, _ = c["env"].step(c["env"].action_space.sample())
                c["t"] += 1
                if term or trunc:
                    c["env"].reset()
                    c["ep"] += 1
                    c["t"] = 0
                c["frame"] = c["env"].render()
            tiles.append(with_header(fit_box(c["frame"], 270, 180), c["family"],
                                     [c["eid"].split("/")[-1], f"episode {c['ep']}   step {c['t']}"],
                                     height=80))
        rows = [hstack(tiles[k:k + 5]) for k in (0, 5)]
        frames.append(title_band(vstack(rows, gap=12),
                                 "One environment from each family in Section 4",
                                 "All 10 use the same RandomAgent code with env.reset() and env.step()."))
    for c in cells:
        c["env"].close()
    return write_mp4(frames, VIDEO, fps=fps)


# ------------------------------------------------------------------- main ---
def main(quick: bool = False, parallel: bool = True):   # parallel unused (sequential)
    apply_style()
    register_all()
    seeds = QUICK_SEEDS if quick else SEEDS

    # 1. random baseline everywhere + table of spaces
    rows = []
    for family, words, eid, note, n_eval in ENVS:
        env = gym.make(eid)
        agent = RandomAgent(env, seed=0)
        mean, std = evaluate(agent, eid, max(2, n_eval // (4 if quick else 1)), seed=0)
        spec = gym.spec(eid)
        rows.append({"family (paper §4)": family, "environment": eid,
                     "observation space": describe_space(env.observation_space),
                     "observation is": obs_kind(eid, env.observation_space),
                     "action space": describe_space(env.action_space),
                     "actions are": act_kind(env.action_space),
                     "random agent return": fmt(mean, std, digits=1),
                     "solved threshold": spec.reward_threshold,
                     "availability today": note})
        env.close()
        print(f"  random agent on {eid}: {mean:.1f}", flush=True)
    table = pd.DataFrame(rows)

    # 2. learning where a simple agent can learn cheaply
    learned = {}
    for eid, (n, kw) in LEARN.items():
        n = n // 4 if quick else n
        runs, finals = [], []
        for s in seeds:
            env = make_monitored_env(eid, n)
            env.reset(seed=s)
            agent = QLearningAgent(env, seed=s, **kw)
            r, _, _ = train(env, agent, n)
            runs.append(r)
            finals.append(evaluate(agent, eid, 100, seed=10_000 + s)[0])
            env.close()
        learned[eid] = (runs, np.array(finals))
        print(f"  Q-learning on {eid}: greedy {np.mean(finals):.2f}", flush=True)
    table["trained Q-learning return"] = [
        fmt(learned[e][1].mean(), learned[e][1].std(), digits=1) if e in learned else
        "- (needs deep RL)" if e not in ("CartPole-v1",) else "see Simulations 1-5"
        for e in table["environment"]]

    # 3. figure: recreation of the paper's Figure 1
    fig, axes = plt.subplots(2, 5, figsize=(17, 7.6))
    for ax, (family, _, eid, _, _), row in zip(axes.flat, ENVS, rows):
        ax.imshow(fit_box(snapshot(eid), 360, 260))
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{family}\n{eid.split('/')[-1]}", fontsize=11)
        ax.set_xlabel(f"obs: {row['observation space']}\nactions: {row['action space']}",
                      fontsize=8.5, color=INK_2)
    fig.suptitle("Our Figure 1: one environment from every family in the paper - all through "
                 "env.reset() / env.step()", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig1 = save(fig, OUT / "figure1_recreation.png")

    # 4. figure: toy text + algorithmic learning
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6))
    runs, finals = learned["Taxi-v4"]
    plot_learning_curves(ax1, {"Q-learning": runs}, window=100,
                         thresholds=[(gym.spec("Taxi-v4").reward_threshold, "solved threshold (8)")])
    ax1.set_ylim(-250, 30)
    ax1.set_title("Toy text: Q-learning on Taxi-v4")
    copy_runs, _ = learned["AlgorithmicDemo/Copy-v0"]
    rev_runs, _ = learned["AlgorithmicDemo/Reverse-v0"]
    plot_learning_curves(ax2, {"Copy (no memory needed)": copy_runs,
                               "Reverse (needs memory)": rev_runs}, window=100,
                         thresholds=[(5, "perfect: all 5 symbols correct")])
    ax2.set_ylim(0, 5.6)
    ax2.set_ylabel("Correct symbols per episode (100-ep avg)")
    ax2.set_title("Algorithmic: Q-learning on Copy and Reverse")
    fig.suptitle("Where a simple tabular agent can (and cannot) learn",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, -0.04, f"Q-learning, mean of {len(seeds)} seeds; band = ±1 std. Reverse: while "
             "writing, the agent sees only blanks, so a memoryless agent stays at chance (1 in 5).",
             fontsize=9, color=INK_2)
    fig.tight_layout()
    fig2 = save(fig, OUT / "algorithmic_and_toytext.png")

    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "environments.csv", index=False)
    print("\n" + table.drop(columns=["observation is", "actions are"]).to_string(index=False))

    print("\nRendering tour video ...", flush=True)
    video = tour_video(seconds=4 if quick else 10)
    print(f"\nSaved -> {fig1}\n         {fig2}\n         {video}")
    return dict(table=table, figures=[fig1, fig2], video=video)


if __name__ == "__main__":
    main(**parse_args(__doc__.splitlines()[1]))
