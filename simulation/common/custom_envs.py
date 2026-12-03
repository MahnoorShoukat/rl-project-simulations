"""
Environments for the two Section-4 families that are no longer part of Gym.

1. ALGORITHMIC (paper: "perform computations such as adding multi-digit numbers
   and reversing sequences. Most of these tasks require memory, and their
   difficulty can be chosen by varying the sequence length.")
   Gym's original algorithmic tasks were removed in later releases, so we
   re-implement two of them ourselves, following the standard Gym Env API:
     * Copy    - see a symbol, write the same symbol.          (no memory needed)
     * Reverse - first read the whole sequence, then write it backwards.
                 While writing, the agent sees only blanks, so it MUST remember
                 the input: a memory task (partial observability / POMDP).
   Our versions are simplified: the read head moves automatically and the
   agent only chooses which symbol to write.

2. BOARD GAMES (paper: "the game of Go on 9x9 and 19x19 boards, where the
   Pachi engine serves as an opponent.")
   Go was removed from Gym; today it lives in PettingZoo, a library whose
   API is built for MULTI-agent games (the paper's first "future direction").
   GoVsRandomEnv wraps PettingZoo's Go back into the single-agent Gym
   interface: we play black, and a built-in opponent plays white. Pachi is
   not available, so the opponent plays uniformly random legal moves.
   As in the original Gym Go environment, an illegal move loses the game.

register_all() also registers the external families (Atari via ale-py,
VizDoom) so that every environment is created with gym.make(...).
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw, ImageFont


def _font(size, bold=False):
    for name in (("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


# ============================================================ algorithmic ===
class TapeEnv(gym.Env):
    """Copy / Reverse a random sequence of symbols 1..base (0 = blank)."""

    metadata = {"render_modes": ["rgb_array", "ansi"], "render_fps": 4}

    def __init__(self, task: str = "copy", length: int = 5, base: int = 5, render_mode=None):
        assert task in ("copy", "reverse")
        self.task, self.length, self.base = task, length, base
        self.render_mode = render_mode
        self.observation_space = spaces.Discrete(base + 1)   # symbol under the read head
        self.action_space = spaces.Discrete(base)            # symbol to write (a -> a + 1)
        self.n_steps = length if task == "copy" else 2 * length

    def _obs(self):
        if self.task == "copy" or self.t < self.length:
            return int(self.input[min(self.t, self.length - 1)])
        return 0                                              # writing phase: blank

    def _target(self):
        if self.task == "copy":
            return int(self.input[self.t])
        if self.t < self.length:
            return None                                       # reading phase: nothing to write
        return int(self.input[2 * self.length - 1 - self.t])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.input = self.np_random.integers(1, self.base + 1, size=self.length)
        self.t = 0
        self.output = []                                      # (symbol, correct)
        return self._obs(), {}

    def step(self, action):
        target = self._target()
        reward, terminated = 0.0, False
        if target is not None:
            symbol = int(action) + 1
            correct = symbol == target
            self.output.append((symbol, correct))
            reward = 1.0 if correct else 0.0
            terminated = not correct                          # a wrong symbol ends the episode
        self.t += 1
        if self.t >= self.n_steps:
            terminated = True
        return self._obs(), reward, terminated, False, {}

    def render(self):
        if self.render_mode == "ansi":
            return f"input {list(self.input)}  output {[s for s, _ in self.output]}"
        if self.render_mode != "rgb_array":
            return None
        W, H, c = 600, 300, 64
        img = Image.new("RGB", (W, H), (255, 255, 255))
        d = ImageDraw.Draw(img)
        f_big, f_small = _font(30, True), _font(18)
        x0 = (W - self.length * c) // 2
        reading = self.task == "copy" or self.t < self.length
        d.text((20, 18), f"{self.task.upper()} task", fill=(25, 25, 25), font=_font(22, True))
        d.text((x0 - 10, 70), "input tape", fill=(102, 102, 102), font=f_small, anchor="rs")
        d.text((x0 - 10, 190), "agent writes", fill=(102, 102, 102), font=f_small, anchor="rs")
        for i, s in enumerate(self.input):
            x = x0 + i * c
            hidden = not reading and self.task == "reverse"
            head = reading and i == min(self.t, self.length - 1)
            d.rectangle([x, 50, x + c - 6, 50 + c - 6], outline=(37, 125, 224) if head else (180, 180, 180),
                        width=4 if head else 2, fill=(235, 235, 235) if hidden else (255, 255, 255))
            d.text((x + (c - 6) / 2, 50 + (c - 6) / 2), "?" if hidden else str(s), anchor="mm",
                   fill=(150, 150, 150) if hidden else (25, 25, 25), font=f_big)
        for i in range(self.length):
            x = x0 + i * c
            d.rectangle([x, 160, x + c - 6, 160 + c - 6], outline=(180, 180, 180), width=2)
            if i < len(self.output):
                s, ok = self.output[i]
                d.text((x + (c - 6) / 2, 160 + (c - 6) / 2), str(s), anchor="mm",
                       fill=(0, 138, 23) if ok else (220, 60, 61), font=f_big)
        note = ("reading... (memorise!)" if self.task == "reverse" and self.t < self.length
                else "input hidden - write it backwards" if self.task == "reverse"
                else "copy each symbol you see")
        d.text((W // 2, 262), note, anchor="mm", fill=(102, 102, 102), font=f_small)
        return np.asarray(img)


# ================================================================== Go ===
class GoVsRandomEnv(gym.Env):
    """Single-agent Gym interface to PettingZoo Go. We are black; white is random."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 2}

    def __init__(self, board_size: int = 9, render_mode=None):
        from pettingzoo.classic import go_v5

        self.N = board_size
        self.render_mode = render_mode
        self.pz = go_v5.env(board_size=board_size, render_mode=render_mode)
        self.observation_space = spaces.Box(0, 1, (board_size, board_size, 17), np.float32)
        self.action_space = spaces.Discrete(board_size * board_size + 1)  # every point + pass
        self.opponent_rng = np.random.default_rng()

    def _obs_and_mask(self):
        o = self.pz.observe("black_0")
        return o["observation"].astype(np.float32), o["action_mask"]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.pz.reset(seed=seed)
        if seed is not None:
            self.opponent_rng = np.random.default_rng(seed + 1)
        obs, mask = self._obs_and_mask()
        return obs, {"action_mask": mask}

    def _game_over(self):
        return self.pz.terminations["black_0"] or self.pz.truncations["black_0"]

    def step(self, action):
        obs, mask = self._obs_and_mask()
        if not mask[int(action)]:                         # illegal move -> lose (as in original Gym Go)
            return obs, -1.0, True, False, {"action_mask": mask, "illegal_move": True}
        self.pz.step(int(action))                         # our (black) move
        if not self._game_over():                         # opponent (white) replies
            legal = np.flatnonzero(self.pz.observe("white_0")["action_mask"])
            self.pz.step(int(self.opponent_rng.choice(legal)))
        done = self._game_over()
        reward = float(self.pz.rewards["black_0"]) if done else 0.0
        obs, mask = self._obs_and_mask()
        return obs, reward, done, False, {"action_mask": mask}

    def render(self):
        return self.pz.render()

    def close(self):
        self.pz.close()


# ========================================================= registration ===
_REGISTERED = False


def register_all():
    """Register every environment used in Simulation 6 (safe to call twice)."""
    global _REGISTERED
    if _REGISTERED:
        return
    import ale_py                         # Atari (Arcade Learning Environment)
    import vizdoom.gymnasium_wrapper      # noqa: F401  (registers Vizdoom*-v1)

    gym.register_envs(ale_py)
    gym.register(id="AlgorithmicDemo/Copy-v0", entry_point=TapeEnv,
                 kwargs=dict(task="copy"), reward_threshold=5.0)
    gym.register(id="AlgorithmicDemo/Reverse-v0", entry_point=TapeEnv,
                 kwargs=dict(task="reverse"), reward_threshold=5.0)
    gym.register(id="BoardGameDemo/Go9x9-v0", entry_point=GoVsRandomEnv,
                 kwargs=dict(board_size=9), max_episode_steps=200)
    _REGISTERED = True
