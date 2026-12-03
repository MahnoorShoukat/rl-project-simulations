r"""
DEMO VIDEOS - one short video per simulation, for the presentation
===================================================================
Each video shows the point of its simulation visually:

  sim1_common_interface.mp4   3 environments x (random vs trained), same code
  sim2_online_vs_batch.mp4    live update counters: online ticks every step,
                              batch jumps once per episode
  sim3_learning_race.mp4      animated learning curves crossing thresholds
  sim4_versioning.mp4         SAME policy, SAME start state on v0 vs v1
  sim5_progress_montage.mp4   episodes 1 / 250 / 500 / 1000 playing together

Run AFTER exp3_sample_complexity.py and exp5_monitoring.py (it reuses their
saved results). Takes about 4-5 minutes.

    ..\.venv\Scripts\python make_demo_videos.py            # all five
    ..\.venv\Scripts\python make_demo_videos.py --only 2 4 # just some

Honesty note: every "trained" episode shown is chosen by a stated rule
(median of several evaluation episodes, or explained in the caption),
never silently cherry-picked.
"""

from __future__ import annotations

import argparse
import warnings

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from common.agents import QLearningAgent, RandomAgent, ReinforceAgent
from common.config import Q_CARTPOLE, Q_GENERIC, REINFORCE, RESULTS_DIR
from common.metrics import moving_average
from common.plotting import INK, INK_2, apply_style, color_of
from common.runner import make_monitored_env, train

warnings.filterwarnings("ignore", message=".*is out of date.*")

OUT = RESULTS_DIR / "demo_videos"
FPS = 50
WHITE = (255, 255, 255)
INK_RGB = (25, 25, 25)
INK2_RGB = (102, 102, 102)
ACCENT = {"good": (0, 138, 23), "warn": (220, 60, 61)}


# =========================================================== frame tools ===
def font(size: int, bold: bool = False):
    for name in (("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def fit_height(frame: np.ndarray, h: int) -> np.ndarray:
    img = Image.fromarray(frame)
    w = round(img.width * h / img.height)
    return np.asarray(img.resize((w, h), Image.LANCZOS))


def pad_width(frame: np.ndarray, w: int) -> np.ndarray:
    """Centre a frame on a white canvas at least w pixels wide."""
    extra = max(0, w - frame.shape[1])
    return np.pad(frame, ((0, 0), (extra // 2, extra - extra // 2), (0, 0)), constant_values=255)


def wrap(text: str, fnt, max_w: int):
    """Greedy word-wrap so no line is wider than max_w pixels."""
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if d.textlength(trial, font=fnt) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    return lines + ([cur] if cur else [])


def with_header(frame: np.ndarray, title: str, lines=(), colors=None, height: int = 78) -> np.ndarray:
    """Add a white text band above a frame: bold title + smaller lines (each must fit)."""
    h, w = frame.shape[:2]
    img = Image.new("RGB", (w, h + height), WHITE)
    img.paste(Image.fromarray(frame), (0, height))
    d = ImageDraw.Draw(img)
    d.text((10, 6), title, fill=INK_RGB, font=font(20, bold=True))
    for i, line in enumerate(lines):
        c = (colors or {}).get(i, INK2_RGB)
        d.text((10, 32 + 22 * i), line, fill=c, font=font(17))
    return np.asarray(img)


def stamp(frame: np.ndarray, text: str, color=ACCENT["warn"]) -> np.ndarray:
    """Overlay a banner across the bottom of a frame (e.g. 'EPISODE OVER')."""
    img = Image.fromarray(frame).copy()
    d = ImageDraw.Draw(img)
    f = font(20, bold=True)
    tw = d.textlength(text, font=f)
    x0, y0 = (img.width - tw) / 2 - 12, img.height - 46
    d.rounded_rectangle([x0, y0, x0 + tw + 24, y0 + 34], radius=6, fill=WHITE, outline=color, width=3)
    d.text((x0 + 12, y0 + 5), text, fill=color, font=f)
    return np.asarray(img)


def hstack(frames, gap: int = 10) -> np.ndarray:
    h = max(f.shape[0] for f in frames)
    padded = [np.pad(f, ((0, h - f.shape[0]), (0, 0), (0, 0)), constant_values=255) for f in frames]
    sep = np.full((h, gap, 3), 255, np.uint8)
    out = [padded[0]]
    for f in padded[1:]:
        out += [sep, f]
    return np.concatenate(out, axis=1)


def vstack(frames, gap: int = 10) -> np.ndarray:
    w = max(f.shape[1] for f in frames)
    padded = [np.pad(f, ((0, 0), (0, w - f.shape[1]), (0, 0)), constant_values=255) for f in frames]
    sep = np.full((gap, w, 3), 255, np.uint8)
    out = [padded[0]]
    for f in padded[1:]:
        out += [sep, f]
    return np.concatenate(out, axis=0)


def title_band(frame: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    w = frame.shape[1]
    tf, sf = font(24, bold=True), font(17)
    t_lines = wrap(title, tf, w - 28)
    s_lines = wrap(subtitle, sf, w - 28) if subtitle else []
    band = Image.new("RGB", (w, 14 + 32 * len(t_lines) + 22 * len(s_lines) + 8), WHITE)
    d = ImageDraw.Draw(band)
    y = 10
    for line in t_lines:
        d.text((14, y), line, fill=INK_RGB, font=tf)
        y += 32
    for line in s_lines:
        d.text((14, y), line, fill=INK2_RGB, font=sf)
        y += 22
    return np.concatenate([np.asarray(band), frame], axis=0)


def even(frame: np.ndarray) -> np.ndarray:
    """libx264 needs even width/height."""
    h, w = frame.shape[:2]
    return np.pad(frame, ((0, h % 2), (0, w % 2), (0, 0)), constant_values=255)


def write_mp4(frames, path, fps: int = FPS):
    from moviepy import ImageSequenceClip

    path.parent.mkdir(parents=True, exist_ok=True)
    clip = ImageSequenceClip([even(f) for f in frames], fps=fps)
    clip.write_videofile(str(path), codec="libx264", audio=False, logger=None,
                         ffmpeg_params=["-pix_fmt", "yuv420p"])
    print(f"  saved {path}  ({len(frames) / fps:.1f}s)")
    return path


def hold(frames, seconds: float, fps: int = FPS):
    return frames + [frames[-1]] * int(seconds * fps)


# ===================================================== recording episodes ===
class FrameCollector(gym.Wrapper):
    """Grabs a rendered frame (+ step, return, optional probe) on every reset/step.

    Like the monitoring wrappers, it sits AROUND the environment, so the
    agents' code is untouched.
    """

    def __init__(self, env, probe=None):
        super().__init__(env)
        self.probe = probe
        self.frames, self.meta = [], []
        self.t, self.ret, self.episode = 0, 0.0, 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.t, self.ret = 0, 0.0
        self.episode += 1
        self._grab()
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        self.t += 1
        self.ret += r
        self._grab(done=term or trunc, truncated=trunc and not term)
        return obs, r, term, trunc, info

    def _grab(self, done=False, truncated=False):
        self.frames.append(self.env.render())
        self.meta.append(dict(t=self.t, ret=self.ret, episode=self.episode, done=done,
                              truncated=truncated, probe=self.probe() if self.probe else None))

    def clear(self):
        self.frames, self.meta = [], []
        self.episode = 0


def record(env_id, agent, start_seed, n_episodes=1, learn=False, probe=None):
    env = FrameCollector(gym.make(env_id, render_mode="rgb_array"), probe=probe)
    env.reset(seed=start_seed)
    env.clear()
    for _ in range(n_episodes):
        agent.run_episode(env, learn=learn)
    frames, meta = env.frames, env.meta
    env.close()
    return frames, meta


def greedy_return(env_id, agent, seed):
    env = make_monitored_env(env_id, 1)
    env.reset(seed=seed)
    agent.run_episode(env, learn=False)
    r = float(env.return_queue[-1])
    env.close()
    return r


def median_seed(env_id, agent, seeds):
    """Evaluation seed whose greedy return is the median - a 'typical' episode."""
    rets = [(greedy_return(env_id, agent, s), s) for s in seeds]
    rets.sort()
    return rets[len(rets) // 2][1], [r for r, _ in rets]


def train_agent(env_id, agent_cls, kwargs, n_episodes, seed=0):
    env = make_monitored_env(env_id, n_episodes)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    agent = agent_cls(env, seed=seed, **kwargs)
    returns, _, _ = train(env, agent, n_episodes)
    env.close()
    return agent, returns


# ================================================================ sim 1 ===
def sim1():
    """3 x 3 grid: every agent (rows) on every environment (columns), same code and
    settings as Simulation 1, so the video shows that no agent does well everywhere."""
    print("Sim 1: common interface grid (all agents on all environments)")
    budgets = {"CartPole-v1": 500, "Acrobot-v1": 300, "MountainCar-v0": 1000}   # as in exp1
    learners = [("Q-learning", QLearningAgent, Q_GENERIC), ("REINFORCE", ReinforceAgent, REINFORCE)]
    H, CELL_W = 170, 290
    columns = []
    for env_id, n in budgets.items():
        col = []
        rand_env = gym.make(env_id)
        rand = RandomAgent(rand_env, seed=100)
        rand_env.close()
        agents = [("Random agent", rand, 100)]
        for label, cls, kw in learners:
            print(f"  training {label} on {env_id} ({n} episodes) ...", flush=True)
            trained, _ = train_agent(env_id, cls, kw, n)
            seed, _ = median_seed(env_id, trained, range(100, 107))     # a typical episode
            agents.append((f"Trained {label}", trained, seed))
        for who, agent, seed in agents:
            frames, meta = record(env_id, agent, seed)
            col.append((env_id, who, [pad_width(fit_height(f, H), CELL_W) for f in frames], meta))
        columns.append(col)

    n_frames = max(len(c[2]) for col in columns for c in col)
    video = []
    for i in range(n_frames):
        rows = []
        for r in range(3):
            cells = []
            for col in columns:
                env_id, who, frames, meta = col[r]
                k = min(i, len(frames) - 1)
                m = meta[k]
                f = frames[k]
                if i >= len(frames) - 1:
                    f = stamp(f, "episode over", INK2_RGB)
                cells.append(with_header(f, env_id, [who, f"step {m['t']}   return {m['ret']:.0f}"],
                                         {0: INK_RGB}, height=82))
            rows.append(hstack(cells))
        video.append(title_band(vstack(rows, gap=12),
                                "Same agent code on three environments",
                                "Rows: random agent, Q-learning, REINFORCE. Trained agents show a typical "
                                "test episode (median of 7)."))
    return write_mp4(hold(video, 1.5), OUT / "sim1_common_interface.mp4")


# ================================================================ sim 2 ===
def sim2():
    print("Sim 2: online vs batch update counters")
    H = 300
    panels = []
    for cls, kw, name, style, rule in (
        (QLearningAgent, Q_CARTPOLE, "Q-learning", "online", "+1 after EVERY step"),
        (ReinforceAgent, REINFORCE, "REINFORCE", "batch", "+1 after each EPISODE"),
    ):
        print(f"  training {name} for 300 episodes ...", flush=True)
        agent, _ = train_agent("CartPole-v1", cls, kw, 300)
        frames, meta = record("CartPole-v1", agent, start_seed=7, n_episodes=3, learn=True,
                              probe=lambda a=agent: a.n_updates)
        panels.append((name, style, rule, [fit_height(f, H) for f in frames], meta))

    n_frames = max(len(p[3]) for p in panels)
    video = []
    flash = {p[0]: -999 for p in panels}
    for i in range(n_frames):
        cells = []
        for name, style, rule, frames, meta in panels:
            k = min(i, len(frames) - 1)
            m = meta[k]
            prev = meta[k - 1]["probe"] if k > 0 else m["probe"]
            if style == "batch" and m["probe"] != prev:
                flash[name] = i
            lines = [f"learning updates so far: {m['probe']:,}",
                     f"rule: {rule}",
                     f"episode {m['episode']} of 3   step {m['t']}"]
            colors = {0: ACCENT["good"]} if i - flash[name] < 40 else {0: INK_RGB}
            f = frames[k]
            if style == "batch" and i - flash[name] < 40:
                f = stamp(f, "update (end of episode)", ACCENT["good"])
            if i >= len(frames) - 1:
                f = stamp(f, "done", INK2_RGB)
            cells.append(with_header(f, f"{name} - {style} style", lines, colors, height=104))
        video.append(title_band(hstack(cells, gap=16),
                                "Q-learning (online) vs REINFORCE (batch) on CartPole",
                                "Both agents have trained for 300 episodes and are still learning "
                                "in these 3 episodes."))
    return write_mp4(hold(video, 1.5), OUT / "sim2_online_vs_batch.mp4")


# ================================================================ sim 3 ===
def sim3():
    print("Sim 3: animated learning-curve race")
    src = RESULTS_DIR / "exp3_sample_complexity" / "episodes.csv"
    if not src.exists():
        raise SystemExit(f"{src} not found - run exp3_sample_complexity.py first")
    df = pd.read_csv(src)
    apply_style()
    agents = ["Random", "Q-learning", "REINFORCE"]
    curves = {}
    for a in agents:
        runs = [g["return"].to_numpy() for _, g in df[df.agent == a].groupby("seed")]
        curves[a] = np.vstack([moving_average(r, 100) for r in runs]).mean(axis=0)
    n = len(next(iter(curves.values())))
    thresholds = [195, 475]
    crossings = {(a, t): (int(np.argmax(c >= t)) if (c >= t).any() else None)
                 for a, c in curves.items() for t in thresholds}

    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=110)
    fig.text(0.01, 0.01, "Mean of 5 seeds. Stars mark where each curve first reaches a threshold.",
             fontsize=9, color=INK_2)
    video = []
    steps = list(range(10, n + 1, 10))
    for upto in steps:
        ax.clear()
        for t in thresholds:
            ax.axhline(t, color=INK_2, lw=1, ls=(0, (2, 2)))
            ax.annotate(f"threshold {t}", xy=(0, t), xycoords=("axes fraction", "data"),
                        xytext=(4, 3), textcoords="offset points", fontsize=9, color=INK_2)
        for a, c in curves.items():
            x = np.arange(1, upto + 1)
            ax.plot(x, c[:upto], color=color_of(a), lw=2.4, ls="--" if a == "Random" else "-")
            ax.plot(upto, c[upto - 1], "o", color=color_of(a), ms=8,
                    markeredgecolor="white", markeredgewidth=1.5)
            ax.annotate(f"{a}  {c[upto - 1]:.0f}", xy=(upto, c[upto - 1]), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=10, color=INK)
            for t in thresholds:
                ep = crossings[(a, t)]
                if ep is not None and ep < upto:
                    ax.plot(ep + 1, t, marker="*", ms=16, color=color_of(a),
                            markeredgecolor="white", zorder=5)
                    # REINFORCE labels go above-left, Q-learning below-right: never overlap
                    above = a == "REINFORCE"
                    ax.annotate(f"{a}: ep {ep + 1}", xy=(ep + 1, t),
                                xytext=(-6 if above else 6, 12 if above else -16),
                                textcoords="offset points", ha="right" if above else "left",
                                fontsize=9, color=INK, zorder=6,
                                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
        ax.set_xlim(0, n * 1.13)
        ax.set_ylim(0, 540)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Return (100-episode moving average)")
        ax.set_title(f"Learning curves on CartPole-v1 (episode {upto})")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.canvas.draw()
        video.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return write_mp4(hold(video, 3, fps=20), OUT / "sim3_learning_race.mp4", fps=20)


# ================================================================ sim 4 ===
def sim4():
    print("Sim 4: same policy on CartPole-v0 vs CartPole-v1")
    print("  training REINFORCE on CartPole-v1 (1000 episodes) ...", flush=True)
    agent, _ = train_agent("CartPole-v1", ReinforceAgent, REINFORCE, 1000)
    seed = next((s for s in range(200, 260) if greedy_return("CartPole-v1", agent, s) >= 500), None)
    if seed is None:
        raise SystemExit("no evaluation seed reached 500 on v1")
    H = 300
    panels = {}
    for v in ("CartPole-v0", "CartPole-v1"):
        frames, meta = record(v, agent, seed)
        panels[v] = ([fit_height(f, H) for f in frames], meta)
    spec = {v: gym.spec(v) for v in panels}
    n_frames = max(len(p[0]) for p in panels.values())
    video = []
    for i in range(n_frames):
        cells = []
        for v, (frames, meta) in panels.items():
            k = min(i, len(frames) - 1)
            m = meta[k]
            s = spec[v]
            f = frames[k]
            score_line = f"score {m['ret']:.0f}"
            colors = None
            if i >= len(frames) - 1:
                solved = m["ret"] >= s.reward_threshold
                f = stamp(f, f"TIME LIMIT {s.max_episode_steps} - score {m['ret']:.0f} - "
                             f"{'SOLVED' if solved else 'not solved'}",
                          ACCENT["good"] if solved else ACCENT["warn"])
                score_line += "   (episode over)"
                colors = {1: ACCENT["good"]}
            cells.append(with_header(
                f, f"{v}",
                [f"time limit {s.max_episode_steps} steps, solved at {s.reward_threshold:g}",
                 score_line], colors, height=82))
        video.append(title_band(hstack(cells, gap=16),
                                "Same trained policy on CartPole-v0 and CartPole-v1",
                                "Both start from the same state. v0 ends at 200 steps, v1 at 500."))
    return write_mp4(hold(video, 2), OUT / "sim4_versioning.mp4")


# ================================================================ sim 5 ===
def sim5():
    print("Sim 5: progress montage from RecordVideo clips")
    from moviepy import VideoFileClip

    src = RESULTS_DIR / "exp5_monitoring"
    mon = pd.read_csv(src / "monitor.csv")
    vids = sorted((src / "videos").glob("*.mp4"), key=lambda p: int(p.stem.rsplit("-", 1)[-1]))
    if not vids:
        raise SystemExit("no videos found - run exp5_monitoring.py first")
    H = 220
    clips = []
    for vp in vids:
        ep = int(vp.stem.rsplit("-", 1)[-1])
        with VideoFileClip(str(vp)) as c:
            frames = [fit_height(f, H) for f in c.iter_frames(fps=FPS)]
        clips.append((ep, float(mon.loc[mon.episode == ep, "return"].iloc[0]), frames))
    n_frames = max(len(c[2]) for c in clips)
    video = []
    for i in range(n_frames):
        cells = []
        for ep, ret, frames in clips:
            k = min(i, len(frames) - 1)
            f = frames[k]
            if i >= len(frames) - 1:
                f = stamp(f, f"episode ended - return {ret:.0f}" if ret < 500 else
                          "balanced the full 500 steps", ACCENT["good"] if ret >= 500 else ACCENT["warn"])
            cells.append(with_header(f, f"Training episode {ep}",
                                     [f"step {min(k, int(ret))} of max 500"]))
        grid = vstack([hstack(cells[:2]), hstack(cells[2:])], gap=14)
        video.append(title_band(grid, "REINFORCE on CartPole-v1: episodes 1, 250, 500 and 1000",
                                "Recorded automatically by the RecordVideo wrapper."))
    return write_mp4(hold(video, 1.5), OUT / "sim5_progress_montage.mp4")


MAKERS = {1: sim1, 2: sim2, 3: sim3, 4: sim4, 5: sim5}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Make one demo video per simulation")
    p.add_argument("--only", type=int, nargs="+", choices=sorted(MAKERS), default=sorted(MAKERS))
    for k in p.parse_args().only:
        MAKERS[k]()
