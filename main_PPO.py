"""Train PPO with a novelty bonus for exploration."""

import scipy.signal
import tensorflow as tf
from keras.layers import Dense, Input
from keras.models import Model
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from environment import GasStationGridWorld
import matplotlib.pyplot as plt
import random
import gymnasium as gym
import numpy as np

save_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'save_folder') + os.sep

# Constants and hyperparameters

# Observation and action sizes
STATE_SIZE = 132        # 64 agent_pos + 64 gas_grid + 1 energy + 3 visited flags
NO_OF_ACTIONS = 4       # up / down / left / right
MAX_TIMESTEPS = 100_000    # hard cap on steps per rollout


# Agent hyperparameters
GAMMA = 0.995            # discount factor
LAMBDA = 0.95           # GAE lambda
CLIP_RATIO = 0.15       # PPO clipping
ACTORS = 8              # parallel actors per training episode
ACTOR_LR = 3e-4       # policy network learning rate
CRITIC_LR = 5e-4        # value network learning rate

# Exploration hyperparameters (entropy bonus + count-based intrinsic reward)
ENTROPY_BETA = 0.005       # entropy bonus start coefficient (annealed -> ENTROPY_BETA_MIN)
ENTROPY_BETA_MIN = 0.001   # entropy bonus floor
ANNEAL_RATE = 0.997        # slow per-episode decay of the entropy coefficient
BETA_INT = 1.0             # intrinsic reward scale: bonus = BETA_INT / sqrt(visit_count + 1)
INT_ADV_COEF = 8.0         # weight of the intrinsic advantage in the policy advantage

# Other training-loop settings
TRAIN_POLICY_EPOCHS = 25   # policy update iterations per episode
TRAIN_VALUE_EPOCHS = 25    # value update iterations per episode
TRAIN_EPISODES = 700       # number of training episodes
TEST_EPISODES = 50         # number of evaluation episodes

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

    # PPO training

    def trainPPO(self, agent, no_episodes):
        # run the PPO algorithm and collect rewards and episode counts
        rew,total_episodes = self.runPPO(agent, no_episodes,training = True)

        agent.actor.save_weights(self.save_path + "PPO" + "_" + str(ordered_bonus) + ".weights.h5", overwrite=True)
        return rew,total_episodes


    # PPO execution (training or testing)

    def runPPO(self, agent, no_episodes,training = False):
        rew = np.zeros((agent.actors,no_episodes))
        episode = 0

        for episode in range(no_episodes):
            agent.initialize_buffers()

            for n in range(0,agent.actors):
                tot_rew = 0
                state = self.env.reset() # Reset environment for each actor
                state, info = state # Gymnasium reset() returns (obs, info); keep the obs dict
                state = self.env.flatten_obs(state).reshape(1, agent.state_size) # turn the state into a vector for the NN input

                for t in range(MAX_TIMESTEPS):
                    # During testing act greedily; during training sample to keep exploring
                    logit, action = agent.select_action(state, deterministic=not training)
                    action_int = int(action[0].numpy())

                    # Get new transition
                    next_state, reward, done, truncated, _ = self.env.step(action_int)
                    next_state = self.env.flatten_obs(next_state).reshape(1, agent.state_size)

                    if training:
                        # store relevant transition information, needed in the advantage calculation later
                        # Count-based intrinsic reward, keyed on (position, visited-mask): a cell
                        # becomes "novel again" after a station is visited, so the bonus keeps
                        # steering exploration toward the next leg of the tour.
                        r2, c2 = self.env.agent_pos
                        mask2 = tuple(int(v) for v in self.env.visited)
                        key = (r2, c2, mask2)
                        n_visits = agent.visit_counts.get(key, 0)
                        agent.visit_counts[key] = n_visits + 1
                        # Env reward (critic target + main advantage) is kept separate from the
                        # intrinsic exploration reward (only added to the policy advantage).
                        int_reward = agent.beta_int / np.sqrt(n_visits + 1)
                        value = float(agent.critic(state).numpy()[0][0])
                        agent.record(n, state, action_int, reward, int_reward, value, logit)

                    tot_rew += reward # true env reward only, for logging / early-stop
                    state = next_state

                    # Finish trajectory if reached to a terminal state
                    if done:
                        # Call function for calculation and storage of advantages
                        # Store targets for the value function update
                        if training:
                            agent.calc_advantage(n)
                        break
                rew[n,episode] = tot_rew

            if training:

                # Flatten the per-actor buffers into one batch for the updates
                all_obs     = np.vstack([s for n in range(agent.actors) for s in agent.obs_buf[n]])
                all_acts    = np.array([a for n in range(agent.actors) for a in agent.act_buf[n]])
                all_adv     = np.concatenate([agent.adv_buf[n] for n in range(agent.actors)])
                all_adv_int = np.concatenate([agent.adv_int_buf[n] for n in range(agent.actors)])
                all_ret     = np.concatenate([agent.ret_buf[n] for n in range(agent.actors)])
                all_logits  = np.vstack([l for n in range(agent.actors) for l in agent.logit_buf[n]])

                # Give the intrinsic advantage its own baseline: centering it per-batch makes it
                # zero-mean (no longer all-positive), so it reshapes exploration pressure toward
                # the more-novel actions instead of adding a constant positive bias everywhere.
                all_adv_int = all_adv_int - np.mean(all_adv_int)
                all_adv = all_adv + agent.int_adv_coef * all_adv_int

                # Standard PPO advantage normalization (mean-center + scale)
                all_adv = (all_adv - np.mean(all_adv)) / (np.std(all_adv) + 1e-8)

                obs_t       = tf.cast(all_obs, tf.float32)
                acts_t      = tf.cast(all_acts, tf.int32)
                adv_t       = tf.cast(all_adv, tf.float32)
                ret_t       = tf.cast(all_ret, tf.float32)
                logprob_old = logprobabilities(tf.cast(all_logits, tf.float32), acts_t)

                # If training, call function to update policy function weights using clipping
                policy_losses = []
                for _ in range(agent.train_policy_epochs):
                    policy_losses.append(float(agent.train_policy(obs_t, acts_t, adv_t, logprob_old).numpy()))
                # If training, call function to update value function weights
                value_losses = []
                for _ in range(agent.train_value_function_epochs):
                    value_losses.append(float(agent.train_value_function(obs_t, ret_t).numpy()))

                # Slowly anneal the entropy bonus each episode (0.005 -> 0.001)
                agent.anneal_beta()

                # Check the average reward over the last 50 training iterations.
                if (episode + 1) % 50 == 0:
                    recent_mean = float(np.mean(rew[:, max(0, episode - 49):episode + 1]))
                    print(f"  -> Recent 50-ep mean: {recent_mean:.2f}")
                    if recent_mean >= 30:
                        print(f"Objective reached at episode {episode + 1}!")
                        return rew[:, :episode + 1], episode

            actor_rews = rew[:, episode]
            print("episode: {}/{} | avg: {:.2f} | max: {:.2f} | beta: {:.4f}".format(
                episode + 1, no_episodes, np.mean(actor_rews), np.max(actor_rews),
                float(agent.beta.numpy())))

            if training:
                print("  policy loss: {:.4f} | value loss: {:.4f}".format(
                    float(np.mean(policy_losses)), float(np.mean(value_losses))))
        return rew[:,:episode+1],episode



# Compute the log-probabilities of taking actions a from the actor NN outputs (numerically stable)
def logprobabilities(logit, a):
        # Compute probabilities of taking actions a from the actor NN outputs (the logits)
        logprob_all = tf.nn.log_softmax(logit)
        logprobability = tf.reduce_sum(
            tf.one_hot(a, logit.shape[-1]) * logprob_all, axis=1
        )
        return logprobability

# Discounted cumulative sums of a vector (sum of discounted rewards and advantage estimates)
def discounted_cumulative_sums(x, discount):
    return scipy.signal.lfilter([1], [1, float(-discount)], x[::-1], axis=0)[::-1]

class PPO_Agent:

    # Build the PPO agent: actor and critic networks, exploration settings, optimizers
    def __init__(self, agent_hyperparameters, old_model_path=''):

        # set hyperparameters
        self.state_size = agent_hyperparameters["state_size"]
        self.action_size = agent_hyperparameters["no_of_actions"]
        self.gamma = agent_hyperparameters["gamma"]
        self.lam = agent_hyperparameters["lam"]
        self.clip_ratio = agent_hyperparameters["clip_ratio"]
        self.actors = agent_hyperparameters["actors"]
        self.actor_lr = agent_hyperparameters["actor_lr"]
        self.critic_lr = agent_hyperparameters["critic_lr"]

        # Actor: small final-layer init keeps the initial policy near-uniform (better exploration)
        self.actor = self.nn_model((self.state_size,), self.action_size, units=[64, 64], old_model_path=old_model_path,
                                   output_init=tf.keras.initializers.Orthogonal(gain=0.01)) # Create actor network
        self.train_policy_epochs = TRAIN_POLICY_EPOCHS  # epochs for policy weight updates within one episode
        self.critic = self.nn_model((self.state_size,), 1, units=[64, 64]) # Create critic network (same size as actor, but output is a single value)
        self.train_value_function_epochs = TRAIN_VALUE_EPOCHS  # epochs for value weight updates within one episode

        # Exploration: annealed entropy bonus + count-based intrinsic reward
        self.beta = tf.Variable(agent_hyperparameters.get("entropy_beta", ENTROPY_BETA), dtype=tf.float32, trainable=False)
        self.beta_min = agent_hyperparameters.get("entropy_beta_min", ENTROPY_BETA_MIN)
        self.anneal_rate = agent_hyperparameters.get("anneal_rate", ANNEAL_RATE)
        self.beta_int = agent_hyperparameters.get("beta_int", BETA_INT)
        self.int_adv_coef = agent_hyperparameters.get("int_adv_coef", INT_ADV_COEF)
        self.visit_counts = {}

        self.policy_optimizer = tf.keras.optimizers.Adam(learning_rate=self.actor_lr )
        self.value_optimizer = tf.keras.optimizers.Adam(learning_rate=self.critic_lr)

    # Allocate fresh per-actor rollout buffers at the start of every episode
    def initialize_buffers(self):
        self.obs_buf     = [[] for _ in range(self.actors)]
        self.act_buf     = [[] for _ in range(self.actors)]
        self.env_rew_buf = [[] for _ in range(self.actors)]  # true env reward (critic target)
        self.int_rew_buf = [[] for _ in range(self.actors)]  # intrinsic exploration reward
        self.val_buf     = [[] for _ in range(self.actors)]
        self.logit_buf   = [[] for _ in range(self.actors)]
        self.adv_buf     = [None] * self.actors  # extrinsic GAE advantage
        self.adv_int_buf = [None] * self.actors  # intrinsic (novelty) advantage, combined per-batch
        self.ret_buf     = [None] * self.actors

    # Sample an action from the policy pi
    def select_action(self, state, deterministic=False):
        # Action selection: sample an action from policy pi
        logit = self.actor(state)
        if deterministic:
            action = tf.argmax(logit, axis=1)
        else:
            action = tf.squeeze(tf.random.categorical(logit, 1), axis=1)
        return logit, action

    # Calculate advantages (lambda-return for the policy update) and discounted-reward targets (value update)
    def calc_advantage(self, n):
        # Calculate the advantage, e.g., using TD-lambda or eligibility traces
        env_rewards = np.array(self.env_rew_buf[n])
        int_rewards = np.array(self.int_rew_buf[n])
        values      = np.array(self.val_buf[n])
        vals_ext    = np.append(values, 0.0)

        # Extrinsic GAE advantage + lambda-return. The critic learns ONLY the env return,
        # so its value estimates stay a valid baseline for the env-reward deltas.
        deltas_env = env_rewards + self.gamma * vals_ext[1:] - vals_ext[:-1]
        adv_env    = discounted_cumulative_sums(deltas_env, self.gamma * self.lam)
        ret_env    = discounted_cumulative_sums(env_rewards, self.gamma)

        # Intrinsic advantage: discounted novelty bonuses, kept out of the critic target so the
        # non-stationary bonus only acts as exploration pressure on the policy.
        adv_int = discounted_cumulative_sums(int_rewards, self.gamma * self.lam)

        # Env-only critic split: value target = env return only. The extrinsic advantage and the
        # raw intrinsic advantage are kept separate here; they are combined per-batch in the
        # training loop, where the intrinsic part is centered to give it its own baseline.
        self.adv_buf[n]     = adv_env
        self.adv_int_buf[n] = adv_int
        self.ret_buf[n]     = ret_env

    # Slowly decay the entropy coefficient toward its floor
    def anneal_beta(self):
        self.beta.assign(max(self.beta_min, float(self.beta) * self.anneal_rate))

    # Store newly observed transitions in the buffer, for each actor and time step
    def record(self, n, state, action, env_reward, int_reward, value, logit):
        # Store the observed transition in the buffer
        self.obs_buf[n].append(state)
        self.act_buf[n].append(action)
        self.env_rew_buf[n].append(env_reward)
        self.int_rew_buf[n].append(int_reward)
        self.val_buf[n].append(value)
        self.logit_buf[n].append(logit.numpy())

    # Define a neural network (shared MLP body used by both actor and critic)
    def nn_model(self, input_shape, output_size, units=[128, 64], old_model_path='', output_init=None):
        # Define the neural network; account for the different requirements of the value
        # function and policy function approximation in the in- and outputs.
        # It also supports loading old NN model weights
        inputs  = Input(shape=input_shape)
        x       = Dense(units[0], activation='relu')(inputs)
        x       = Dense(units[1], activation='relu')(x)
        outputs = Dense(output_size, kernel_initializer=output_init)(x) if output_init else Dense(output_size)(x)
        model   = Model(inputs=inputs, outputs=outputs)
        if old_model_path:
            model.load_weights(old_model_path)
        return model

    # Policy network's weight update (clipped PPO objective)
    @tf.function
    def train_policy(self, obs, act, adv, logprob_old):

        # Setup of policy loss function
        with tf.GradientTape() as tape:
            # Use the advantages and policy ratio to compute the clipping function and the loss function
            logit       = self.actor(obs)
            ratio       = tf.exp(logprobabilities(logit, act) - logprob_old)
            clipped     = tf.clip_by_value(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio)
            # Entropy bonus keeps the policy stochastic, so it can still happen upon a tour
            entropy     = -tf.reduce_mean(tf.reduce_sum(
                tf.nn.softmax(logit) * tf.nn.log_softmax(logit), axis=1))
            # clipped-ratio PPO loss: maximize the minimum of the unclipped and clipped objectives (plus the entropy bonus)
            policy_loss = -tf.reduce_mean(tf.minimum(ratio * adv, clipped * adv)) - self.beta * entropy

        # Use gradient based optimizer to optimize loss function and update weights
        policy_grads = tape.gradient(policy_loss, self.actor.trainable_variables)
        self.policy_optimizer.apply_gradients(zip(policy_grads, self.actor.trainable_variables))
        return policy_loss

    # Update value network's weights (regression onto the discounted returns)
    @tf.function
    def train_value_function(self, obs, ret):

        # Setup value network's loss function
        with tf.GradientTape() as tape:
            # Use the return targets and critic predictions to compute the loss function
            value_loss = tf.reduce_mean((ret - tf.squeeze(self.critic(obs))) ** 2)

        # Use gradient based optimizer to optimize loss function and update weights
        value_grads = tape.gradient(value_loss, self.critic.trainable_variables)
        self.value_optimizer.apply_gradients(zip(value_grads, self.critic.trainable_variables))
        return value_loss

if __name__ == "__main__":

    os.makedirs(save_folder, exist_ok=True)

    ordered_bonus=False

    state_size = STATE_SIZE
    no_of_actions = NO_OF_ACTIONS

    # Define parameters and create train environment
    train_episodes = TRAIN_EPISODES
    environment = GymEnvironment(save_folder, ordered_bonus=ordered_bonus)

    # Define agent hyperparameters and create agent.
    # Values default to the module-level constants but stay in this dict so they
    # can be overridden by sweeps.
    agent_hyperparameters = {
        "state_size": state_size,
        "no_of_actions": no_of_actions,
        "gamma": GAMMA,  # Discount factor
        "lam": LAMBDA,  # Lambda for TD-lambda / GAE
        "clip_ratio": CLIP_RATIO,  # PPO clipping
        "actors": ACTORS,  # Number of actors
        "actor_lr": ACTOR_LR,  # Learning rate for actor network
        "critic_lr": CRITIC_LR,  # Learning rate for critic network
        "entropy_beta": ENTROPY_BETA,  # Entropy bonus start (annealed -> entropy_beta_min)
        "entropy_beta_min": ENTROPY_BETA_MIN,  # Entropy bonus floor
        "anneal_rate": ANNEAL_RATE,  # Slow entropy decay per episode
        "beta_int": BETA_INT,  # Intrinsic reward scale: bonus = beta_int / sqrt(visit_count + 1)
        "int_adv_coef": INT_ADV_COEF,  # Weight of the intrinsic advantage in the policy advantage
    }

    agent = PPO_Agent(agent_hyperparameters)

    # Train agent
    rew_train, episodes_train = environment.trainPPO(agent, train_episodes)

    # Define parameters and create test environment
    test_episodes = TEST_EPISODES  # more episodes for better evaluation
    agent.actors = 1  # This is set to one here as multiple actors are only required for training
    test_render = True  # Set to True to render the GUI

    # Test agent
    rew_test, episodes_test = environment.runPPO(agent, test_episodes)

    # Visualize/plot, e.g., the agent's performance over the number of training episodes
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(np.mean(rew_train, axis=0))
    plt.title('Train Rewards (avg over actors)')
    plt.xlabel('Episode')
    plt.subplot(1, 2, 2)
    plt.plot(rew_test[0])
    plt.title('Test Rewards')
    plt.xlabel('Episode')
    plt.tight_layout()
    plt.savefig(save_folder + 'PPO_results.png')
    plt.show()

    # Reload the saved weights and replay one episode.
    visualize_agent_afterwards = True
    if visualize_agent_afterwards == True:

        env = GasStationGridWorld(ordered_bonus=ordered_bonus)
        old_model_path = save_folder + "PPO" + "_" + str(ordered_bonus) + ".weights.h5"

        agent = PPO_Agent(agent_hyperparameters, old_model_path)
        obs, info = env.reset()
        state = env.flatten_obs(obs).reshape(1, agent.state_size)
        for _ in range(1000):
            env._render_ascii()
            logit, action = agent.select_action(state, deterministic=True)
            next_state, reward, done, truncated, _ = env.step(int(action[0].numpy()))
            next_state = env.flatten_obs(next_state).reshape(1, agent.state_size)

            state = next_state
            if done:
                print("Episode finished")
                break
        import time
        wait = 2
        time.sleep(wait)
        env.close()
