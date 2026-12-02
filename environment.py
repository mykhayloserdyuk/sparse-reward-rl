"""An 8×8 environment for learning to complete a route with limited energy."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np


BOARD = (
    "S.......",
    "........",
    ".A......",
    "...B....",
    "........",
    "........",
    ".....C..",
    ".......X",
)

SIZE = len(BOARD)
CHECKPOINTS = "ABC"
ORDER = "BAC"
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
START_ENERGY = 8
ENERGY_SCALE = 16
RECHARGE = 5

STEP_COST = 0.1
CHECKPOINT_COST = 5.0
GOAL_REWARD = 50.0
ORDER_REWARD = 50.0
FAILURE_COST = 20.0

# The agents expect these fields in this order when the observation is flattened.
FEATURES = (
    ("agent_position", SIZE * SIZE),
    ("gas_station_grid", SIZE * SIZE),
    ("energy", 1),
    ("visited_gas_stations", len(CHECKPOINTS)),
)


class CheckpointEnvironment(gym.Env):
    def __init__(self, ordered_bonus=False):
        super().__init__()
        self.ordered_bonus = ordered_bonus
        locations = {
            tile: (row, col)
            for row, line in enumerate(BOARD)
            for col, tile in enumerate(line)
            if tile != "."
        }
        self.start_pos = locations["S"]
        self.goal_pos = locations["X"]
        self._checkpoint_at = {
            locations[label]: index for index, label in enumerate(CHECKPOINTS)
        }
        self._checkpoint_map = np.zeros((SIZE, SIZE), dtype=np.float32)
        for cell in self._checkpoint_at:
            self._checkpoint_map[cell] = 1

        self.action_space = spaces.Discrete(len(DIRECTIONS))
        self.observation_space = spaces.Dict({
            name: spaces.Box(0, 1, shape=(length,), dtype=np.float32)
            for name, length in FEATURES
        })
        self._finished = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.agent_pos = self.start_pos
        self.energy = START_ENERGY
        self.visited = np.zeros(len(CHECKPOINTS), dtype=np.float32)
        self._route = []
        self._finished = False
        return self.observe(), {}

    def step(self, action):
        if self._finished:
            raise RuntimeError("Call reset() before taking another step.")

        self.agent_pos = self._destination(action)
        self.energy -= 1
        reward = -STEP_COST

        # A checkpoint can save you on your last unit of energy.
        checkpoint = self._checkpoint_at.get(self.agent_pos)
        if checkpoint is not None and not self.visited[checkpoint]:
            self.visited[checkpoint] = 1
            self._route.append(CHECKPOINTS[checkpoint])
            self.energy += RECHARGE
            reward -= CHECKPOINT_COST

        at_exit = self.agent_pos == self.goal_pos
        self._finished = at_exit or self.energy == 0
        if self._finished:
            reward += self._route_reward(at_exit)
        return self.observe(), reward, self._finished, False, {}

    def _destination(self, action):
        row, col = self.agent_pos
        dr, dc = DIRECTIONS[action]
        return (
            max(0, min(SIZE - 1, row + dr)),
            max(0, min(SIZE - 1, col + dc)),
        )

    def _route_reward(self, at_exit):
        # Getting to the exit only pays off after all three stops.
        if not at_exit or len(self._route) != len(CHECKPOINTS):
            return -FAILURE_COST
        if self.ordered_bonus and "".join(self._route) == ORDER:
            return GOAL_REWARD + ORDER_REWARD
        return GOAL_REWARD

    def observe(self):
        position = np.zeros((SIZE, SIZE), dtype=np.float32)
        position[self.agent_pos] = 1
        return {
            "agent_position": position.ravel(),
            "gas_station_grid": self._checkpoint_map.ravel().copy(),
            "energy": np.array([self.energy / ENERGY_SCALE], dtype=np.float32),
            "visited_gas_stations": self.visited.copy(),
        }

    def show_board(self):
        board = [list(line) for line in BOARD]
        for (row, col), index in self._checkpoint_at.items():
            if self.visited[index]:
                board[row][col] = CHECKPOINTS[index].lower()
        row, col = self.agent_pos
        board[row][col] = "@"
        print("\n".join(" ".join(line) for line in board))
        print(f"Energy {self.energy}    Route {' '.join(self._route)}")

    @staticmethod
    def flatten_obs(observation):
        return np.concatenate([observation[name] for name, _ in FEATURES])

    # The training scripts call these names directly.
    _get_obs = observe
    _render_ascii = show_board


GasStationGridWorld = CheckpointEnvironment
