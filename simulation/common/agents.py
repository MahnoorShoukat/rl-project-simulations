"""
Agents used in the simulations.

IMPORTANT (paper, Section 3 "Environments, not agents"):
OpenAI Gym deliberately provides NO agent class. It only standardises the
environment (reset / step). Everything in this file is therefore *our own*
code, and each agent is free to interact with the environment in its own
style. That freedom is exactly what the paper argues for:

  * QLearningAgent  -> "online learning" style:
        learns from (observation, reward, done) at EVERY timestep.
  * ReinforceAgent  -> "batch update" style:
        only uses the observation to act; rewards are collected separately
        and used for ONE update at the end of the episode.
  * RandomAgent     -> no learning at all (baseline).

All three only ever touch the environment through the same two calls:
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(action)

None of the agents contains environment-specific code: they read the
observation/action spaces from the environment, so the same class works on
CartPole, Acrobot, MountainCar, ... (Simulation 1).
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


def finite_bounds(observation_space, default_limit: float = 3.0):
    """Return finite (low, high) bounds of a Box observation space.

    Some environments (e.g. CartPole velocities) declare infinite bounds;
    those are replaced by +/- default_limit so we can scale / discretise.
    """
    low = np.asarray(observation_space.low, dtype=np.float64)
    high = np.asarray(observation_space.high, dtype=np.float64)
    unbounded_low = ~np.isfinite(low) | (np.abs(low) > 1e6)
    unbounded_high = ~np.isfinite(high) | (np.abs(high) > 1e6)
    low = np.where(unbounded_low, -default_limit, low)
    high = np.where(unbounded_high, default_limit, high)
    return low, high


# --------------------------------------------------------------------------
# Baseline
# --------------------------------------------------------------------------
class RandomAgent:
    """Picks uniformly random actions. Never learns."""

    style = "none"

    def __init__(self, env, seed: int | None = None):
        self.action_space = env.action_space
        self.action_space.seed(seed)
        self.n_updates = 0

    def act(self, obs, greedy: bool = False):
        return self.action_space.sample()

    def run_episode(self, env, learn: bool = True):
        obs, info = env.reset()
        done = False
        while not done:
            action = self.act(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated


# --------------------------------------------------------------------------
# Online style: tabular Q-learning on a discretised observation
# --------------------------------------------------------------------------
class QLearningAgent:
    """Tabular Q-learning with a uniform grid over the observation space.

    Online style: the Q-table is updated after EVERY env.step().
    """

    style = "online"

    def __init__(
        self,
        env,
        n_bins=10,
        bounds=None,
        alpha: float = 0.1,
        gamma: float = 0.99,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_episodes: int = 500,
        default_limit: float = 3.0,
        seed: int | None = None,
    ):
        """
        n_bins : int (same for every dimension) or one int per dimension.
        bounds : optional (low, high) to discretise over instead of the
                 environment's declared observation bounds. This is a
                 hyperparameter, not environment-specific code.
        """
        self.n_actions = env.action_space.n
        # Discrete observation (e.g. Taxi's 500 states): use it directly as the table row.
        self.discrete_obs = isinstance(env.observation_space, gym.spaces.Discrete)
        if self.discrete_obs:
            n_states = int(env.observation_space.n)
        else:
            if bounds is None:
                self.low, self.high = finite_bounds(env.observation_space, default_limit)
            else:
                self.low = np.asarray(bounds[0], dtype=np.float64)
                self.high = np.asarray(bounds[1], dtype=np.float64)
            self.obs_dim = self.low.shape[0]
            self.n_bins = np.broadcast_to(np.asarray(n_bins, dtype=int), (self.obs_dim,)).copy()
            n_states = int(np.prod(self.n_bins))
        self.alpha, self.gamma = alpha, gamma
        self.eps_start, self.eps_end = eps_start, eps_end
        self.eps_decay_episodes = eps_decay_episodes
        self.q = np.zeros((n_states, self.n_actions))
        self.rng = np.random.default_rng(seed)
        self.episodes_done = 0
        self.n_updates = 0

    @property
    def epsilon(self) -> float:
        frac = min(1.0, self.episodes_done / max(1, self.eps_decay_episodes))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def _state(self, obs) -> int:
        if self.discrete_obs:
            return int(obs)
        ratio = (np.clip(obs, self.low, self.high) - self.low) / (self.high - self.low)
        idx = np.minimum((ratio * self.n_bins).astype(int), self.n_bins - 1)
        return int(np.ravel_multi_index(idx, tuple(self.n_bins)))

    def _act_state(self, s: int, greedy: bool) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q[s]))

    def act(self, obs, greedy: bool = False) -> int:
        return self._act_state(self._state(obs), greedy)

    def run_episode(self, env, learn: bool = True):
        obs, info = env.reset()
        s = self._state(obs)
        done = False
        while not done:
            a = self._act_state(s, greedy=not learn)
            obs, reward, terminated, truncated, info = env.step(a)
            s_next = self._state(obs)
            if learn:
                # ONLINE update, every timestep.
                # Bootstrap unless the episode truly TERMINATED. If it was only
                # TRUNCATED (time limit) the future still has value - this is
                # why modern Gymnasium split the paper's `done` into two flags.
                target = reward if terminated else reward + self.gamma * self.q[s_next].max()
                self.q[s, a] += self.alpha * (target - self.q[s, a])
                self.n_updates += 1
            s = s_next
            done = terminated or truncated
        if learn:
            self.episodes_done += 1


# --------------------------------------------------------------------------
# Batch style: REINFORCE (Monte-Carlo policy gradient), linear softmax policy
# --------------------------------------------------------------------------
class ReinforceAgent:
    """REINFORCE with a linear softmax policy over normalised observations.

    Batch style: during the episode the agent only maps observation -> action.
    Rewards are stored separately and used for ONE update after the episode.
    """

    style = "batch"

    def __init__(
        self,
        env,
        lr: float = 0.01,
        gamma: float = 0.99,
        default_limit: float = 3.0,
        seed: int | None = None,
    ):
        self.n_actions = env.action_space.n
        low, high = finite_bounds(env.observation_space, default_limit)
        self.center = (low + high) / 2.0
        self.scale = (high - low) / 2.0
        self.obs_dim = low.shape[0]
        self.lr, self.gamma = lr, gamma
        self.W = np.zeros((self.obs_dim + 1, self.n_actions))
        self.rng = np.random.default_rng(seed)
        self.n_updates = 0

    def _features(self, obs):
        x = (np.asarray(obs, dtype=np.float64) - self.center) / self.scale
        return np.append(x, 1.0)  # bias term

    def _probs(self, phi):
        z = phi @ self.W
        z = z - z.max()
        p = np.exp(z)
        return p / p.sum()

    def act(self, obs, greedy: bool = False) -> int:
        p = self._probs(self._features(obs))
        if greedy:
            return int(np.argmax(p))
        return int(self.rng.choice(self.n_actions, p=p))

    def run_episode(self, env, learn: bool = True):
        obs, info = env.reset()
        feats, probs, actions, rewards = [], [], [], []
        done = False
        while not done:
            phi = self._features(obs)
            p = self._probs(phi)
            a = int(np.argmax(p)) if not learn else int(self.rng.choice(self.n_actions, p=p))
            obs, reward, terminated, truncated, info = env.step(a)
            feats.append(phi)
            probs.append(p)
            actions.append(a)
            rewards.append(reward)  # reward collected separately ...
            done = terminated or truncated
        if learn:
            self._update(feats, probs, actions, rewards)  # ... used once, at the end

    def _update(self, feats, probs, actions, rewards):
        T = len(rewards)
        returns = np.zeros(T)
        g = 0.0
        for t in reversed(range(T)):
            g = rewards[t] + self.gamma * g
            returns[t] = g
        # Normalising the returns acts as a simple baseline (reduces variance).
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        phi = np.asarray(feats)                      # (T, d+1)
        p = np.asarray(probs)                        # (T, nA)
        onehot = np.eye(self.n_actions)[actions]     # (T, nA)
        # grad of log softmax policy = phi^T (onehot - p), weighted by return
        grad = phi.T @ ((onehot - p) * returns[:, None])
        self.W += self.lr * grad
        self.n_updates += 1
