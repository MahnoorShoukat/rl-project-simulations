# OpenAI Gym (Brockman et al., 2016) — Simulations

Five small experiments that each demonstrate one claim from the paper
*OpenAI Gym* (arXiv:1606.01540). The paper itself reports no experiments:
it describes a toolkit and the design decisions behind it. These simulations
show those decisions working in practice.

## Setup (once)

From the project folder (`d:\MSAI\RL\Project`):

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r simulation\requirements.txt
```

Python 3.12 was used. Everything is NumPy-only, so no GPU and no PyTorch are needed.

## Running

```powershell
cd simulation
..\.venv\Scripts\python exp3_sample_complexity.py          # one simulation, full length
..\.venv\Scripts\python exp3_sample_complexity.py --quick  # ~1 min smoke test
```

Or run everything from the notebook **`run_all_simulations.ipynb`** (about 10–15 min on 8 cores).
Seeds run in parallel; use `--no-parallel` if multiprocessing causes problems.
All runs are seeded, so the numbers are reproducible.

Outputs go to `results/<simulation>/`: PNG figures (ready for slides), CSV tables (for the report), and for Simulation 5 also MP4 videos.

## The five simulations

| Script | Paper claim | Owner |
|---|---|---|
| `exp1_common_interface.py` | One interface for very different tasks (§1, §3 *Environments, not agents*, §4) | Member 1 |
| `exp2_online_vs_batch.py` | Gym fixes the environment, not the agent: online and batch agents both plug in (§3) | Member 2 |
| `exp3_sample_complexity.py` | Judge algorithms on sample complexity **and** final performance (§2, §3) — **main experiment** | Member 3 |
| `exp4_versioning.py` | Any change to an environment needs a new version number (§3) | Member 4 |
| `exp5_monitoring.py` | Monitoring produces learning curves and videos (§3) | Member 5 |
| `exp6_environment_tour.py` | One environment from **every family in §4** (10 total), same interface | Member 1 |
| `make_demo_videos.py` | One short presentation video per simulation (Sims 1–5; Sim 6 makes its own) | everyone |

Each script's docstring explains the claim, the method and what to look for.

### Simulation 6: environments that no longer exist in Gym
* **Algorithmic** tasks were removed from Gym, so `common/custom_envs.py` re-implements
  simplified **Copy** and **Reverse** tasks in the Gym API.
* **Go** was removed too. It now lives in PettingZoo (a multi-agent library); we wrap it
  back into the single-agent Gym API, playing black against a random opponent
  (the paper's Pachi engine is not available). As in the original, an illegal move loses.

### Demo videos (`results/demo_videos/`)
| Video | Shows |
|---|---|
| `sim1_common_interface.mp4` | 3 environments × (random vs trained), same agent code |
| `sim2_online_vs_batch.mp4` | live update counters: online ticks every step, batch jumps per episode |
| `sim3_learning_race.mp4` | animated learning curves crossing the two thresholds |
| `sim4_versioning.mp4` | the same policy from the same start state on v0 (stops at 200) and v1 (goes to 500) |
| `sim5_progress_montage.mp4` | training episodes 1 / 250 / 500 / 1000 playing in sync |
| `sim6_environment_tour.mp4` | all 10 environment families playing at once |

## Code structure

```
common/
  agents.py    Random, Q-learning (online style), REINFORCE (batch style) — our own code;
               Gym deliberately ships no agent class (paper §3)
  custom_envs.py  Copy/Reverse algorithmic tasks + Go wrapper (families removed from Gym)
  runner.py    training/evaluation loop; measurement via RecordEpisodeStatistics
  metrics.py   final performance, episodes/timesteps-to-threshold
  config.py    shared seeds and hyperparameters (every simulation uses the same ones)
  plotting.py  one consistent chart style; each agent/version keeps its colour across figures
expN_*.py      the five simulations
```

## Notes for the report

* **Gym vs Gymnasium.** The paper's API is `obs = env.reset()` and
  `obs, reward, done, info = env.step(a)`. We use Gymnasium, the maintained
  successor, where `reset()` returns `(obs, info)` and `step()` returns
  `(obs, reward, terminated, truncated, info)`.
* **Q-learning hyperparameters for CartPole.** The Q-learning agent's grid
  covers only the region where the pole is still alive (`config.Q_CARTPOLE`).
  The agent *code* is identical everywhere; only hyperparameters differ.
  Simulation 1 deliberately uses one generic configuration on every
  environment, with no tuning.
* **Final performance** = greedy policy (no exploration) evaluated for
  100 episodes after training. **Sample complexity** = first episode where
  the 100-episode moving average of training returns reaches the threshold
  (Gym's classic definition of "solved").
