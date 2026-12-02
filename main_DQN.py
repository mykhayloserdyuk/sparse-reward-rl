"""Train Double DQN with visit counts and prioritized replay."""

from keras.models import Model
from keras.layers import Dense, Input
import tensorflow as tf
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from environment import GasStationGridWorld
import numpy as np
import random
import matplotlib.pyplot as plt

save_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'save_folder') + os.sep

# Constants and hyperparameters

# Observation and action sizes
STATE_SIZE    = 132     # 64 agent_pos + 64 gas_grid + 1 energy + 3 visited flags
NO_OF_ACTIONS = 4       # up / down / left / right
MEM_MAXLEN    = 2000    # replay buffer capacity


# Core DQN
GAMMA           = 0.99  # discount factor
LR              = 5e-4  # Adam learning rate
UNITS           = 128   # hidden layer width (second layer is UNITS // 2)
BATCH_SIZE      = 64    # minibatch size for each gradient step
TARGET_SYNC     = 160   # hard-copy target net every N global steps

# Epsilon-greedy exploration
EPSILON         = 1.0   # initial exploration rate
EPSILON_MIN     = 0.05  # floor
EPSILON_DECAY   = 0.995 # per-episode decay until epsilon reaches its floor

# Prioritized experience replay
PER_ALPHA       = 0.8   # priority exponent (0 = uniform, 1 = fully proportional)
PER_BETA        = 0.2   # IS-correction weight (fixed: the buffer is too small to need annealing)

# Training loop settings
TRAIN_EPISODES  = 700
TEST_EPISODES   = 100

# Set the NumPy, TensorFlow, and Python seeds.
seed = 6
np.random.seed(seed)
tf.random.set_seed(seed)
random.seed(seed)


class GymEnvironment:
    def __init__(self, save_path, ordered_bonus=False, render=True):
        self.env = GasStationGridWorld(ordered_bonus=ordered_bonus)
        self.save_path = save_path
        self.render = render

    # DQN training
    def trainDQN(self, agent, no_episodes):
        rew = self.runDQN(agent, no_episodes, training=True)
        agent.model.save_weights(self.save_path + "CBNPR_DQN.weights.h5", overwrite=True)
        return rew

    # DQN execution (training or testing)
    def runDQN(self, agent, no_episodes, training=False, evaluation=False):
        rew = np.zeros(no_episodes)
        global_step = 0

        for episode in range(no_episodes):
            state, info = self.env.reset()
            state = self.env.flatten_obs(state).reshape(1, agent.state_size)

            done = False
            rwd = 0
            episode_losses = []

            while not done:
                action = agent.select_action(state, training)

                next_state, reward, done, truncated, _ = self.env.step(action)
                next_state = self.env.flatten_obs(next_state).reshape(1, agent.state_size)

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

            if training and (episode + 1) % 100 == 0:
                print("-------------------------------------------")
                print("Evaluation starts:")
                eval_rew = self.runDQN(agent, 10, training=False, evaluation=True)
                eval_mean = np.mean(eval_rew)
                print("Eval mean reward: {:.2f}".format(eval_mean))
                # Exploration diagnostic: where the count-based bonus sent the agent
                fig, ax = plt.subplots(figsize=(5, 5))
                im = ax.imshow(agent.visit_counts, cmap='hot')
                ax.set_title(f'Visit counts (ep {episode + 1})')
                plt.colorbar(im, ax=ax)
                plt.savefig(save_folder + f'DQN_visit_counts_ep{episode + 1}.png')
                plt.close(fig)
                if eval_mean >= 30:
                    print("Objective reached at episode {} - stopping training.".format(episode + 1))
                    break

            if not evaluation:
                if training:
                    print("episode: {}/{} | score: {:.2f} | e: {:.3f}".format(
                        episode + 1, no_episodes, rwd, agent.epsilon))
                else:
                    print("episode: {}/{} | score: {:.2f}".format(episode + 1, no_episodes, rwd))

        return rew


class DQN_Agent:

    # Build the DQN agent: online + target network, PER buffer, count-based visit table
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

        # Online network (trained every step) and frozen target (synced every TARGET_SYNC steps)
        self.model        = self.nn_model(state_size, no_of_actions, self.units, old_model_path)
        self.target_model = self.nn_model(state_size, no_of_actions, self.units)
        self.target_model.set_weights(self.model.get_weights())

        # PER replay buffer: flat list + parallel priority array
        self.memory        = []
        self.mem_priorities = np.zeros(MEM_MAXLEN, dtype=np.float32)
        self.mem_pos       = 0
        self.mem_maxlen    = MEM_MAXLEN

        # Count-based exploration: tracks how often each grid cell was visited across all episodes
        self.visit_counts = np.zeros((8, 8), dtype=np.float32)

    # Build a simple 3-layer MLP (shared by online and target net)
    def nn_model(self, state_size, action_size, units, old_model_path=''):
        inputs  = Input(shape=(state_size,))
        x       = Dense(units, activation='relu')(inputs)
        x       = Dense(units // 2, activation='relu')(x)
        outputs = Dense(action_size, activation='linear')(x)
        model   = Model(inputs=inputs, outputs=outputs)
        # Huber loss instead of MSE: clips gradients for large TD errors so PER's
        # over-sampling of high-error transitions cannot inflate the update magnitude
        model.compile(loss='huber', optimizer=tf.keras.optimizers.Adam(learning_rate=self.lr))
        if old_model_path:
            model.load_weights(old_model_path)
        return model

    # Determine where the agent lands after action a from (r, c)
    def _next_pos(self, r, c, a):
        if a == 0: return (max(r - 1, 0), c)
        if a == 1: return (min(r + 1, 7), c)
        if a == 2: return (r, max(c - 1, 0))
        return (r, min(c + 1, 7))

    # Count-biased epsilon-greedy action selection
    #
    # During exploration we weight the random action toward the neighbors the agent has
    # visited least, which carries it past the deceptive refuel costs without altering rewards.
    def select_action(self, state, training=True):
        if training and np.random.rand() <= self.epsilon:
            pos = int(np.argmax(state[0, :64]))
            r, c = pos // 8, pos % 8
            next_cells = [self._next_pos(r, c, a) for a in range(4)]
            inv   = np.array([1.0 / (1.0 + self.visit_counts[p]) for p in next_cells])
            probs = inv / inv.sum()
            return np.random.choice(4, p=probs)
        q = self.model(state, training=False).numpy()[0]
        return int(np.argmax(q))

    # Store a new transition in the PER buffer
    def record(self, state, action, reward, next_state, done):
        max_pri = self.mem_priorities[:len(self.memory)].max() if self.memory else 1.0
        if len(self.memory) < self.mem_maxlen:
            self.memory.append((state, action, reward, next_state, done))
        else:
            self.memory[self.mem_pos] = (state, action, reward, next_state, done)
        self.mem_priorities[self.mem_pos] = max_pri
        self.mem_pos = (self.mem_pos + 1) % self.mem_maxlen

    # Multiplicative epsilon decay, called once per episode
    def update_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    # One gradient step on the online network, with Double DQN targets and IS weighting
    def update_weights(self, t):
        if len(self.memory) < self.batch_size:
            return None

        # PER: sample proportionally to priority^alpha, compute IS-correction weights
        pri     = self.mem_priorities[:len(self.memory)] ** self.per_alpha
        probs   = pri / pri.sum()
        idx     = np.random.choice(len(self.memory), self.batch_size, p=probs)
        w       = (len(self.memory) * probs[idx]) ** (-self.per_beta)
        weights = (w / w.max()).astype(np.float32)

        minibatch   = [self.memory[i] for i in idx]
        states      = np.vstack([exp[0] for exp in minibatch])
        actions     = [exp[1] for exp in minibatch]
        rewards     = [exp[2] for exp in minibatch]
        next_states = np.vstack([exp[3] for exp in minibatch])
        dones       = [exp[4] for exp in minibatch]

        # Full Q-vectors from both networks: online for action selection, target for scoring
        targets       = self.model.predict(states, verbose=0)
        online_next_q = self.model.predict(next_states, verbose=0)
        target_next_q = self.target_model.predict(next_states, verbose=0)

        td_errors = np.zeros(self.batch_size, dtype=np.float32)
        for i in range(self.batch_size):
            if dones[i]:
                td_target = rewards[i]
            else:
                # The online network picks the next action. The target network scores it.
                best_a    = np.argmax(online_next_q[i])
                td_target = rewards[i] + self.gamma * target_next_q[i][best_a]
            td_errors[i]          = td_target - targets[i][actions[i]]
            targets[i][actions[i]] = td_target

        # IS-weighted gradient step; update priorities with fresh |TD error|
        history = self.model.fit(states, targets, epochs=1, verbose=0, sample_weight=weights)
        self.mem_priorities[idx] = np.abs(td_errors) + 1e-3

        if t % self.target_model_time == 0:
            self.target_model.set_weights(self.model.get_weights())

        return history.history['loss'][0]


if __name__ == "__main__":

    os.makedirs(save_folder, exist_ok=True)

    ordered_bonus  = False
    state_size     = STATE_SIZE
    no_of_actions  = NO_OF_ACTIONS
    old_model_path = ''

    # Values default to the module-level constants but stay in this dict so they
    # can be overridden by sweeps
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

    environment = GymEnvironment(save_folder, ordered_bonus=ordered_bonus)
    agent = DQN_Agent(state_size, no_of_actions, agent_hyperparameters, old_model_path)

    # Train agent
    rew_train = environment.trainDQN(agent, TRAIN_EPISODES)

    # Test agent
    rew_test = environment.runDQN(agent, TEST_EPISODES, evaluation=False)

    # Visualize/plot the agent's performance over training and testing episodes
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
    plt.savefig(save_folder + 'DQN_results.png')
    plt.show()

    # Reload the saved weights and replay one episode.
    visualize_agent_afterwards = True
    if visualize_agent_afterwards:
        import time
        env   = GasStationGridWorld(ordered_bonus=ordered_bonus)
        agent = DQN_Agent(
            state_size, no_of_actions, agent_hyperparameters,
            save_folder + "CBNPR_DQN.weights.h5"
        )
        obs, info = env.reset()
        state   = env.flatten_obs(obs).reshape(1, agent.state_size)
        actions = []
        done    = False
        while not done:
            action = agent.select_action(state, training=False)
            next_obs, reward, done, truncated, _ = env.step(action)
            state = env.flatten_obs(next_obs).reshape(1, agent.state_size)
            actions.append(action)
            if done:
                print("Episode finished")
                break
        print("Actions taken by the agent:", actions)
