# Learning from sparse rewards

How do you learn which moves are useful if the first payoff comes at the end of the route?

This project puts that question in an 8×8 environment. The agent starts with eight units of energy and spends one per move. Each of the three checkpoints restores five units on the first visit. The agent earns the goal reward by visiting all three checkpoints before reaching the exit. In the ordered variant, visiting them in a specific sequence earns an extra reward.

A uniformly random agent succeeds on the standard route about once every 10,000 episodes on average. I calculated that probability from the environment’s transitions. So if the agent only tries random moves, most of its experience tells it how to run out of energy.

## What the agents do

**Double DQN.** When the agent explores, it favors moves into cells it has visited less often. It stores transitions in a replay buffer and samples the ones it currently predicts poorly more often. One network selects the next action and a second network estimates its value for the training target.

**PPO.** The policy gets a novelty bonus for visiting unfamiliar cells. A cell can become interesting again after the agent reaches a new checkpoint. The value network learns from the environment reward, and the novelty bonus only affects the policy update.

**Ordered routes.** Both agents start with Go-Explore. It saves routes to places it has reached, replays a saved route, then tries a few new moves from there. Once it finds an ordered route, DQN keeps those transitions available in replay. PPO uses self-imitation to practice actions from the demonstration and later episodes that turned out better than its value network predicted.

## Run it

Tested with Python 3.13 and TensorFlow 2.21.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python main_DQN.py
python main_PPO.py
python main_ordered_DQN.py
python main_ordered_PPO.py
```

Each script trains one agent, evaluates it using greedy actions, and saves the weights and plots in `save_folder/`. The ordered scripts run route discovery before training. The board and reward rules live in `environment.py`.

## One run on this layout

| Agent | First successful training episode | Training stopped | Successful evaluation episodes |
|---|---:|---:|---:|
| DQN | 110 | 300 | 100 of 100 |
| PPO | 5 | 150 | 50 of 50 |

Both standard agents used seed `6` and took the shortest route in every evaluation episode. This is a single run per agent. DQN records each rollout as an episode, while PPO gathers eight rollouts per training iteration, so the episode counts use different units.
