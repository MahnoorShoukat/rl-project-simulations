# OpenAI Gym, tested in practice

Simulations that test the claims of the paper
**"OpenAI Gym"** (Brockman et al., OpenAI, 2016, [arXiv:1606.01540](https://arxiv.org/abs/1606.01540)),
made for an MSAI Reinforcement Learning course project.

The paper introduces a toolkit, not an algorithm: a collection of reinforcement learning (RL)
environments behind one simple interface (`reset()` and `step()`), plus five design decisions
meant to make RL results comparable and reproducible. The paper reports no experiments, so we
built six small simulations to check its claims ourselves.

## The six simulations

| # | Paper claim | What we did | What we found |
|---|---|---|---|
| 1 | One interface for very different tasks | Ran the same agent code, with the same settings, on CartPole, Acrobot and MountainCar | It runs everywhere unchanged, but no algorithm does well on every task |
| 2 | Environments, not agents | Put an online agent (Q-learning) and a batch agent (REINFORCE) on the same environment | Both learn; Q-learning made 257,454 updates, REINFORCE 1,000 |
| 3 | Measure sample complexity, not just the final score | Compared agents on final score and on episodes needed to reach two thresholds (5 seeds) | Which agent "wins" depends on the metric, the threshold and when training stops |
| 4 | Strict versioning | Trained on CartPole-v0 and v1 (same physics, different limits) and tested every policy on both | The same policy scores 200 on v0 and 500 on v1, so a score needs its version |
| 5 | Monitoring by default | Recorded learning curves and videos with Gymnasium's wrappers only | Every result comes from the environment side, not from the agent |
| 6 | A diverse collection of environments | One environment from every family in the paper (10 in total), one unchanged random agent | Same code on all 10; Q-learning solves Taxi and Copy but not Reverse, which needs memory |

Peer review, the paper's remaining design decision, is built into all of them: every run is
seeded, results are reported as mean ± standard deviation over several seeds, and all code and
results are here.

## Quick start

Python 3.12 was used. No GPU is needed.

```bash
python -m venv .venv
# Windows:   .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r simulation/requirements.txt

cd simulation
python exp3_sample_complexity.py           # one simulation, full length
python exp3_sample_complexity.py --quick   # about one minute, smoke test only
```

Or open **`simulation/run_all_simulations.ipynb`** to run everything in order
(about 15 minutes on an 8-core laptop). Every run is seeded, so the numbers reproduce exactly.

To browse the results without running anything, open **`simulation/results/gallery.html`**
in a browser: it shows every figure and video.

## Repository layout

```
simulation/
  common/                  shared code
    agents.py              Random, Q-learning (online), REINFORCE (batch), written by us
    runner.py              training loop, seeding, measurement through Gymnasium wrappers
    metrics.py             final performance, episodes/timesteps to a threshold
    custom_envs.py         our Copy/Reverse tasks and a Go wrapper (removed from Gym)
    config.py              seeds and hyperparameters
    plotting.py            figure style
  exp1_common_interface.py ... exp6_environment_tour.py   one script per simulation
  make_demo_videos.py      short videos of each simulation
  run_all_simulations.ipynb
  results/                 figures, CSV tables, videos, gallery.html
  README.md                details of every simulation and how to run it
```

## Notes

- **Gym vs Gymnasium.** OpenAI no longer maintains Gym; we use **Gymnasium 1.4**, its maintained
  successor by the Farama Foundation. The interface is the same idea, with two changes:
  `reset()` takes a seed and returns `(obs, info)`, and `step()` returns
  `terminated` and `truncated` instead of a single `done`.
- **No deep RL.** The agents are small NumPy implementations. The paper is about the toolkit, so
  simple agents are enough to test each claim, and everything runs on a laptop in minutes.
- **Environments no longer in Gym.** The paper's algorithmic tasks and Go were removed from Gym
  after 2016. We wrote our own Copy and Reverse tasks and wrapped PettingZoo's Go into the Gym
  interface, with a random opponent instead of the Pachi engine.
- **Known limitation.** The Q-learning settings for CartPole were tuned by hand; Simulation 1
  shows how much worse the same agent does with generic settings.

## References

- Brockman, G., et al. (2016). *OpenAI Gym*. arXiv:1606.01540.
- Towers, M., et al. *Gymnasium: A standard interface for reinforcement learning environments*. arXiv:2407.17032.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
