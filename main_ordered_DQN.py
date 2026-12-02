"""Find an ordered route with Go-Explore, then keep it in DQN replay."""

from keras.models import Model
from keras.layers import Dense, Input
import tensorflow as tf
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from environment import GasStationGridWorld
import numpy as np
import random
import matplotlib.pyplot as plt
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'save_folder')

# Constants and hyperparameters

STATE_SIZE    = 135     # 132 + 3 visit-rank features (see OrderTracker)
NO_OF_ACTIONS = 4
MEM_MAXLEN    = 2000

# Core DQN (same as the base task)
GAMMA         = 0.99
LR            = 5e-4
UNITS         = 128
BATCH_SIZE    = 64
TARGET_SYNC   = 80

# Epsilon-greedy exploration, starting LOWER than the base task: discovery is already
# solved by phase 1, so exploration only needs to cover the demo's neighborhood
EPSILON       = 0.5
EPSILON_MIN   = 0.05
EPSILON_DECAY = 0.995

# Prioritized experience replay
PER_ALPHA     = 0.8
PER_BETA      = 0.2

# Route discovery
GE_MAX_ITERS    = 20000  # archive expansion iterations (usually finds the tour far earlier)
GE_EXPLORE_LEN  = 15     # random steps taken after returning to an archive cell
GE_TARGET       = 75.0   # a return above this can only be an ordered tour -> demo found
DEMO_PRI_FLOOR  = 1.0    # demo transitions never drop below this PER priority
# Reserve part of each batch for the demonstration.
DEMO_BATCH_FRAC = 0.25   # fraction of each minibatch drawn from the demo partition

# Training loop settings (phase 2)
TRAIN_EPISODES = 500
TEST_EPISODES  = 100
EVAL_TARGET    = 75

seed = 0
np.random.seed(seed)
tf.random.set_seed(seed)
random.seed(seed)


# Order-augmented state: appends 3 visit-rank features to the flattened obs (132 -> 135).
#
# Also exposes the visit-order prefix as a tuple, which is the archive key of phase 1.
# A visit is detected when its observation flag turns on.
class OrderTracker:

    def __init__(self, env):
        self.env = env
        self.ranks = np.zeros(3, dtype=np.float32)
        self._prev = np.zeros(3, dtype=np.float32)
        self.order = []

    def reset(self, obs):
        self.ranks[:] = 0.0
        self._prev = obs["visited_gas_stations"].copy()
        self.order = []
        return self._augment(obs)

    def step(self, obs):
        flips = obs["visited_gas_stations"] > self._prev
        for i in np.where(flips)[0]:
            self.order.append(int(i))
            self.ranks[i] = len(self.order) / 3.0
        self._prev = obs["visited_gas_stations"].copy()
        return self._augment(obs)

    def order_prefix(self):
        return tuple(self.order)

    def _augment(self, obs):
        base = self.env.flatten_obs(obs)
        return np.concatenate([base, self.ranks]).reshape(1, STATE_SIZE)


# Go-Explore phase 1: archive-driven discovery of the ordered tour
def go_explore(env, max_iters=GE_MAX_ITERS, explore_len=GE_EXPLORE_LEN, target=GE_TARGET):
    # archive: key -> {'actions': how to get there, 'ret': reward collected so far,
    #                  'selects': how often this cell was chosen as a starting frontier}
    archive = {}
    best_actions, best_return = None, -np.inf

    def agent_cell():
        pos = np.argmax(env._get_obs()["agent_position"])
        return int(pos) // 8, int(pos) % 8

    # Seed the archive with the reset state
    obs, _ = env.reset()
    tracker = OrderTracker(env)
    tracker.reset(obs)
    r0, c0 = agent_cell()
    archive[(r0, c0, ())] = {"actions": [], "ret": 0.0, "selects": 0}

    for it in range(max_iters):
        # Selection: favor rarely-selected cells and longer order-prefixes (deeper frontier)
        keys = list(archive.keys())
        weights = np.array([
            (1.0 + len(k[2])) / np.sqrt(archive[k]["selects"] + 1.0) for k in keys
        ])
        key = keys[np.random.choice(len(keys), p=weights / weights.sum())]
        entry = archive[key]
        entry["selects"] += 1

        # Return: replay the stored action sequence (exact, since the env is deterministic)
        obs, _ = env.reset()
        tracker = OrderTracker(env)
        tracker.reset(obs)
        actions, ret, done = list(entry["actions"]), 0.0, False
        for a in actions:
            obs, reward, done, truncated, _ = env.step(a)
            tracker.step(obs)
            ret += reward
        if done:   # stale entry (shouldn't happen: terminal states are never archived)
            continue

        # Explore: a short random walk from the frontier cell
        for _ in range(explore_len):
            a = random.randrange(4)
            obs, reward, done, truncated, _ = env.step(a)
            tracker.step(obs)
            actions.append(a)
            ret += reward

            if done:
                if ret > best_return:
                    best_return, best_actions = ret, list(actions)
                    print(f"  [go-explore] iter {it}: new best episode, return {ret:.1f}, "
                          f"order {tracker.order_prefix()}")
                break

            r, c = agent_cell()
            k = (r, c, tracker.order_prefix())
            # Archive if new, or if reached with fewer steps (shorter = more energy left)
            if k not in archive or len(actions) < len(archive[k]["actions"]):
                archive[k] = {"actions": list(actions), "ret": ret, "selects": 0}

        if best_return >= target:
            print(f"  [go-explore] ordered tour found after {it + 1} iterations "
                  f"(archive size {len(archive)}, return {best_return:.1f})")
            break

    return best_actions, best_return


class GymEnvironment:
    def __init__(self, save_path, ordered_bonus=True, render=True):
        self.env = GasStationGridWorld(ordered_bonus=ordered_bonus)
        self.save_path = save_path
        self.render = render

    # DQN training
    def trainDQN(self, agent, no_episodes):
        rew = self.runDQN(agent, no_episodes, training=True)
        agent.model.save_weights(os.path.join(self.save_path, "ORD_E_goexplore_DQN.weights.h5"), overwrite=True)
        return rew

    # DQN execution (training or testing)
    def runDQN(self, agent, no_episodes, training=False, evaluation=False):
        rew = np.zeros(no_episodes)
        global_step = 0

        for episode in range(no_episodes):
            obs, info = self.env.reset()
            tracker = OrderTracker(self.env)
            state = tracker.reset(obs)

            done = False
            rwd = 0
            episode_losses = []

            while not done:
                action = agent.select_action(state, training)

                next_obs, reward, done, truncated, _ = self.env.step(action)
                next_state = tracker.step(next_obs)

                if training:
                    agent.record(state, action, reward, next_state, done)
                    loss = agent.update_weights(global_step)
                    if loss is not None:
                        episode_losses.append(loss)
                    global_step += 1
                    r, c = self.env.agent_pos
                    agent.visit_counts[r, c] += 1

                state = next_state
                rwd += reward

            if training:
                agent.update_epsilon()

            rew[episode] = rwd

            if training and (episode + 1) % 50 == 0:
                print("-------------------------------------------")
                print("Evaluation starts:")
                eval_rew = self.runDQN(agent, 10, training=False, evaluation=True)
                eval_mean = np.mean(eval_rew)
                print("Eval mean reward: {:.2f}".format(eval_mean))
                if eval_mean >= EVAL_TARGET:
                    print("Ordered objective reached at episode {} - stopping training.".format(episode + 1))
                    break

            if not evaluation:
                if training:
                    print("episode: {}/{} | score: {:.2f} | e: {:.3f}".format(
                        episode + 1, no_episodes, rwd, agent.epsilon))
                else:
                    print("episode: {}/{} | score: {:.2f}".format(episode + 1, no_episodes, rwd))

        return rew


class DQN_Agent:

    # Build the agent: online + target net, PER buffer with a protected demo partition
    def __init__(self, state_size, no_of_actions, agent_hyperparameters={}, old_model_path=''):
        self.state_size  = state_size
        self.action_size = no_of_actions

        self.gamma            = agent_hyperparameters.get('gamma',             GAMMA)
        self.epsilon          = agent_hyperparameters.get('epsilon',           EPSILON)
        self.epsilon_min      = agent_hyperparameters.get('epsilon_min',       EPSILON_MIN)
        self.epsilon_decay    = agent_hyperparameters.get('epsilon_decay',     EPSILON_DECAY)
        self.batch_size       = agent_hyperparameters.get('batch_size',        BATCH_SIZE)
        self.units            = agent_hyperparameters.get('units',             UNITS)
        self.target_model_time= agent_hyperparameters.get('target_model_time', TARGET_SYNC)
        self.lr               = agent_hyperparameters.get('lr',                LR)
        self.per_alpha        = agent_hyperparameters.get('per_alpha',         PER_ALPHA)
        self.per_beta         = agent_hyperparameters.get('per_beta',          PER_BETA)

        self.model        = self.nn_model(state_size, no_of_actions, self.units, old_model_path)
        self.target_model = self.nn_model(state_size, no_of_actions, self.units)
        self.target_model.set_weights(self.model.get_weights())

        self.memory         = []
        self.mem_priorities = np.zeros(MEM_MAXLEN, dtype=np.float32)
        self.mem_maxlen     = MEM_MAXLEN
        # Protected demo partition: slots [0, demo_size) are never overwritten;
        # the ring pointer cycles through [demo_size, maxlen) only.
        self.demo_size = 0
        self.mem_pos   = 0

        self.visit_counts = np.zeros((8, 8), dtype=np.float32)

    # Build a simple 3-layer MLP (shared by online and target net)
    def nn_model(self, state_size, action_size, units, old_model_path=''):
        inputs  = Input(shape=(state_size,))
        x       = Dense(units, activation='relu')(inputs)
        x       = Dense(units // 2, activation='relu')(x)
        outputs = Dense(action_size, activation='linear')(x)
        model   = Model(inputs=inputs, outputs=outputs)
        model.compile(loss='huber', optimizer=tf.keras.optimizers.Adam(learning_rate=self.lr))
        if old_model_path:
            model.load_weights(old_model_path)
        return model

    # Load the phase-1 demo trajectory into the protected buffer partition
    def load_demo(self, demo_actions, env):
        obs, _ = env.reset()
        tracker = OrderTracker(env)
        state = tracker.reset(obs)
        for a in demo_actions:
            next_obs, reward, done, truncated, _ = env.step(a)
            next_state = tracker.step(next_obs)
            self.memory.append((state, a, reward, next_state, done))
            self.mem_priorities[len(self.memory) - 1] = DEMO_PRI_FLOOR
            state = next_state
            if done:
                break
        self.demo_size = len(self.memory)
        self.mem_pos   = self.demo_size
        print(f"  [demo] loaded {self.demo_size} protected transitions into the replay buffer")

    def _next_pos(self, r, c, a):
        if a == 0: return (max(r - 1, 0), c)
        if a == 1: return (min(r + 1, 7), c)
        if a == 2: return (r, max(c - 1, 0))
        return (r, min(c + 1, 7))

    # Count-biased epsilon-greedy action selection (as base)
    def select_action(self, state, training=True):
        if training and np.random.rand() <= self.epsilon:
            pos = int(np.argmax(state[0, :64]))
            r, c = pos // 8, pos % 8
            next_cells = [self._next_pos(r, c, a) for a in range(4)]
            inv   = np.array([1.0 / (1.0 + self.visit_counts[p]) for p in next_cells])
            probs = inv / inv.sum()
            return int(np.random.choice(4, p=probs))
        q = self.model(state, training=False).numpy()[0]
        return int(np.argmax(q))

    # Store a new transition; the ring pointer skips the protected demo partition
    def record(self, state, action, reward, next_state, done):
        max_pri = self.mem_priorities[:len(self.memory)].max() if self.memory else 1.0
        if len(self.memory) < self.mem_maxlen:
            self.memory.append((state, action, reward, next_state, done))
            self.mem_priorities[len(self.memory) - 1] = max_pri
        else:
            self.memory[self.mem_pos] = (state, action, reward, next_state, done)
            self.mem_priorities[self.mem_pos] = max_pri
            self.mem_pos += 1
            if self.mem_pos >= self.mem_maxlen:
                self.mem_pos = self.demo_size   # wrap into the unprotected region only

    # Multiplicative epsilon decay, called once per episode
    def update_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    # One gradient step (Double DQN + PER); demo priorities never drop below the floor
    def update_weights(self, t):
        if len(self.memory) < self.batch_size:
            return None

        pri     = self.mem_priorities[:len(self.memory)] ** self.per_alpha
        probs   = pri / pri.sum()
        idx     = np.random.choice(len(self.memory), self.batch_size, p=probs)
        # Reserve the first slots for samples from the demonstration.
        if self.demo_size > 0:
            n_demo = max(1, int(self.batch_size * DEMO_BATCH_FRAC))
            idx[:n_demo] = np.random.randint(0, self.demo_size, n_demo)
        w       = (len(self.memory) * probs[idx]) ** (-self.per_beta)
        weights = (w / w.max()).astype(np.float32)

        minibatch   = [self.memory[i] for i in idx]
        states      = np.vstack([exp[0] for exp in minibatch])
        actions     = [exp[1] for exp in minibatch]
        rewards     = [exp[2] for exp in minibatch]
        next_states = np.vstack([exp[3] for exp in minibatch])
        dones       = [exp[4] for exp in minibatch]

        targets       = self.model(tf.constant(states), training=False).numpy()
        online_next_q = self.model(tf.constant(next_states), training=False).numpy()
        target_next_q = self.target_model(tf.constant(next_states), training=False).numpy()

        td_errors = np.zeros(self.batch_size, dtype=np.float32)
        for i in range(self.batch_size):
            if dones[i]:
                td_target = rewards[i]
            else:
                best_a    = np.argmax(online_next_q[i])
                td_target = rewards[i] + self.gamma * target_next_q[i][best_a]
            td_errors[i]           = td_target - targets[i][actions[i]]
            targets[i][actions[i]] = td_target

        loss = self.model.train_on_batch(states, targets, sample_weight=weights)
        new_pri = np.abs(td_errors) + 1e-3
        # Demo transitions keep a priority floor so PER never starves them
        is_demo = idx < self.demo_size
        new_pri[is_demo] = np.maximum(new_pri[is_demo], DEMO_PRI_FLOOR)
        self.mem_priorities[idx] = new_pri

        if t % self.target_model_time == 0:
            self.target_model.set_weights(self.model.get_weights())

        return loss


if __name__ == "__main__":

    os.makedirs(SAVE_DIR, exist_ok=True)

    ordered_bonus  = True
    state_size     = STATE_SIZE
    no_of_actions  = NO_OF_ACTIONS
    old_model_path = ''

    agent_hyperparameters = {
        'gamma':             GAMMA,
        'epsilon':           EPSILON,
        'epsilon_min':       EPSILON_MIN,
        'epsilon_decay':     EPSILON_DECAY,
        'batch_size':        BATCH_SIZE,
        'units':             UNITS,
        'target_model_time': TARGET_SYNC,
        'lr':                LR,
        'per_alpha':         PER_ALPHA,
        'per_beta':          PER_BETA,
    }

    # ---- Phase 1: Go-Explore discovery (no neural network) ----
    print("Phase 1: Go-Explore archive expansion...")
    ge_env = GasStationGridWorld(ordered_bonus=ordered_bonus)
    demo_actions, demo_return = go_explore(ge_env)
    if demo_actions is None or demo_return < GE_TARGET:
        print(f"WARNING: no ordered tour found (best return {demo_return:.1f}). "
              f"Training continues with the best trajectory found anyway.")

    # Phase 2: Train DQN with the discovered route in replay.
    print("Phase 2: DQN training with protected demo transitions...")
    environment = GymEnvironment(SAVE_DIR, ordered_bonus=ordered_bonus)
    agent = DQN_Agent(state_size, no_of_actions, agent_hyperparameters, old_model_path)
    if demo_actions:
        agent.load_demo(demo_actions, GasStationGridWorld(ordered_bonus=ordered_bonus))

    rew_train = environment.trainDQN(agent, TRAIN_EPISODES)
    rew_test  = environment.runDQN(agent, TEST_EPISODES, evaluation=False)

    last = np.max(np.nonzero(rew_train)) + 1 if np.any(rew_train) else len(rew_train)
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(rew_train[:last])
    plt.title('Training rewards')
    plt.xlabel('Episode')
    plt.ylabel('Total reward')
    plt.subplot(1, 2, 2)
    plt.plot(rew_test)
    plt.title('Test rewards')
    plt.xlabel('Episode')
    plt.ylabel('Total reward')
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'ORD_E_goexplore_DQN_results.png'))
    plt.show()
