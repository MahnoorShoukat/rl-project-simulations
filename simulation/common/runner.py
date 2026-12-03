"""
Training / evaluation loop shared by all simulations.

Measurement is done by the ENVIRONMENT side, not by the agent: every
environment is wrapped in Gymnasium's RecordEpisodeStatistics, the modern
descendant of the paper's "Monitor" (Section 3, "Monitoring by default").
The agent cannot misreport its own score.
"""

from __future__ import annotations

import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import RecordEpisodeStatistics

from .agents import QLearningAgent, RandomAgent, ReinforceAgent

AGENT_CLASSES = {
    "Random": RandomAgent,
    "Q-learning": QLearningAgent,
    "REINFORCE": ReinforceAgent,
}


@dataclass
class Job:
    """One training run = (environment, agent, hyperparameters, seed)."""

    env_id: str
    agent: str
    n_episodes: int
    seed: int
    agent_kwargs: dict = field(default_factory=dict)
    eval_every: int | None = None      # greedy evaluation during training
    eval_episodes: int = 20            # episodes per in-training evaluation
    final_eval_episodes: int = 100     # episodes for the final evaluation
    eval_env_ids: list | None = None   # evaluate on these envs (default: env_id)
    tag: str = ""                      # free label used by the experiment


@dataclass
class Result:
    job: Job
    returns: np.ndarray        # training return of every episode
    lengths: np.ndarray        # training length (timesteps) of every episode
    checkpoints: list          # [(episodes_trained, mean_greedy_return), ...]
    final_eval: dict           # {env_id: (mean, std)} greedy, after training
    n_updates: int             # how many learning updates the agent made
    train_seconds: float


def make_agent(name: str, env, seed: int, **kwargs):
    return AGENT_CLASSES[name](env, seed=seed, **kwargs)


def make_monitored_env(env_id: str, n_episodes: int, **make_kwargs):
    env = gym.make(env_id, **make_kwargs)
    return RecordEpisodeStatistics(env, buffer_length=n_episodes)


def evaluate(agent, env_id: str, n_episodes: int, seed: int):
    """Greedy evaluation (no learning, no exploration) on a fresh environment."""
    env = make_monitored_env(env_id, n_episodes)
    env.reset(seed=seed)
    for _ in range(n_episodes):
        agent.run_episode(env, learn=False)
    r = np.asarray(env.return_queue, dtype=np.float64)
    env.close()
    return float(r.mean()), float(r.std())


def train(env, agent, n_episodes: int, eval_fn=None, eval_every=None):
    """Run n_episodes of learning. Returns (returns, lengths, checkpoints)."""
    checkpoints = []
    for ep in range(1, n_episodes + 1):
        agent.run_episode(env, learn=True)
        if eval_fn is not None and eval_every and ep % eval_every == 0:
            checkpoints.append((ep, eval_fn(agent)))
    returns = np.asarray(env.return_queue, dtype=np.float64)
    lengths = np.asarray(env.length_queue, dtype=np.int64)
    return returns, lengths, checkpoints


def run_job(job: Job) -> Result:
    # Gymnasium warns when an old version (e.g. CartPole-v0) is created.
    # Simulation 4 reports that warning once itself; silence the repeats here.
    warnings.filterwarnings("ignore", message=".*is out of date.*")
    env = make_monitored_env(job.env_id, job.n_episodes)
    env.reset(seed=job.seed)            # seeds the environment's RNG once
    env.action_space.seed(job.seed)
    agent = make_agent(job.agent, env, job.seed, **job.agent_kwargs)

    eval_seed = 10_000 + job.seed       # evaluation uses different start states
    eval_fn = lambda a: evaluate(a, job.env_id, job.eval_episodes, eval_seed)[0]

    t0 = time.perf_counter()
    returns, lengths, checkpoints = train(env, agent, job.n_episodes, eval_fn, job.eval_every)
    seconds = time.perf_counter() - t0
    env.close()

    final_eval = {
        eid: evaluate(agent, eid, job.final_eval_episodes, eval_seed)
        for eid in (job.eval_env_ids or [job.env_id])
    }
    return Result(job, returns, lengths, checkpoints, final_eval, agent.n_updates, seconds)


def run_jobs(jobs, parallel: bool = True, verbose: bool = True):
    """Run many jobs, in parallel processes when possible (one per CPU core)."""
    if verbose:
        print(f"Running {len(jobs)} training runs "
              f"({'parallel' if parallel else 'sequential'}) ...", flush=True)
    t0 = time.perf_counter()
    if parallel and len(jobs) > 1:
        workers = min(len(jobs), os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_job, jobs))
    else:
        results = [run_job(j) for j in jobs]
    if verbose:
        print(f"  done in {time.perf_counter() - t0:.0f}s", flush=True)
    return results
