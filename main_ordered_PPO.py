"""Find an ordered route with Go-Explore, then learn from it with PPO and self-imitation."""

import scipy.signal
import tensorflow as tf
from keras.layers import Dense, Input
from keras.models import Model
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from environment import GasStationGridWorld
import matplotlib.pyplot as plt
import random
import numpy as np
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'save_folder')

# Constants and hyperparameters

STATE_SIZE    = 135
NO_OF_ACTIONS = 4
MAX_TIMESTEPS = 100_000

# Agent hyperparameters (same as the base task)
GAMMA      = 0.995
LAMBDA     = 0.95
CLIP_RATIO = 0.15
ACTORS     = 8
ACTOR_LR   = 3e-4
CRITIC_LR  = 5e-4

# Exploration hyperparameters (entropy bonus + count-based intrinsic reward, as base)
ENTROPY_BETA     = 0.02
ENTROPY_BETA_MIN = 0.001
ANNEAL_RATE      = 0.997
BETA_INT         = 1.0
INT_ADV_COEF     = 4.0

# Route discovery
GE_MAX_ITERS   = 20000
GE_EXPLORE_LEN = 15
GE_TARGET      = 75.0

# Self-imitation updates
SIL_EPOCHS       = 10     # SIL minibatch updates per training episode
SIL_BATCH        = 64
SIL_BUFFER_MAX   = 4000   # transitions; holds the demo + later high-return episodes
SIL_ADD_THRESHOLD = 40.0  # episodes with return above this feed the SIL buffer

# Other training-loop settings
TRAIN_POLICY_EPOCHS = 50
TRAIN_VALUE_EPOCHS  = 50
TRAIN_EPISODES      = 700
TEST_EPISODES       = 50
RECENT_TARGET       = 75

seed = 0
np.random.seed(seed)
tf.random.set_seed(seed)
random.seed(seed)


# Order-augmented state (132 -> 135) + visit-order prefix, inferred from obs flips.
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


# Go-Explore phase 1: archive-driven discovery of the ordered tour (identical to DQN variant)
def go_explore(env, max_iters=GE_MAX_ITERS, explore_len=GE_EXPLORE_LEN, target=GE_TARGET):
    archive = {}
    best_actions, best_return = None, -np.inf

    def agent_cell():
        pos = np.argmax(env._get_obs()["agent_position"])
        return int(pos) // 8, int(pos) % 8

    obs, _ = env.reset()
    tracker = OrderTracker(env)
    tracker.reset(obs)
    r0, c0 = agent_cell()
    archive[(r0, c0, ())] = {"actions": [], "ret": 0.0, "selects": 0}

    for it in range(max_iters):
        keys = list(archive.keys())
        weights = np.array([
            (1.0 + len(k[2])) / np.sqrt(archive[k]["selects"] + 1.0) for k in keys
        ])
        key = keys[np.random.choice(len(keys), p=weights / weights.sum())]
        entry = archive[key]
        entry["selects"] += 1

        obs, _ = env.reset()
        tracker = OrderTracker(env)
        tracker.reset(obs)
        actions, ret, done = list(entry["actions"]), 0.0, False
        for a in actions:
            obs, reward, done, truncated, _ = env.step(a)
            tracker.step(obs)
            ret += reward
        if done:
            continue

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

    # PPO training
    def trainPPO(self, agent, no_episodes):
        rew, total_episodes = self.runPPO(agent, no_episodes, training=True)
        agent.actor.save_weights(os.path.join(self.save_path, "ORD_E_goexplore_PPO.weights.h5"), overwrite=True)
        return rew, total_episodes

    # PPO execution (training or testing)
    def runPPO(self, agent, no_episodes, training=False):
        rew = np.zeros((agent.actors, no_episodes))
        episode = 0

        for episode in range(no_episodes):
            agent.initialize_buffers()

            for n in range(0, agent.actors):
                tot_rew = 0
                obs, info = self.env.reset()
                tracker = OrderTracker(self.env)
                state = tracker.reset(obs)

                for t in range(MAX_TIMESTEPS):
                    logit, action = agent.select_action(state, deterministic=not training)
                    action_int = int(action[0].numpy())

                    next_obs, reward, done, truncated, _ = self.env.step(action_int)
                    next_state = tracker.step(next_obs)

                    if training:
                        r2, c2 = self.env.agent_pos
                        mask2 = tuple(int(v) for v in self.env.visited)
                        key = (r2, c2, mask2)
                        n_visits = agent.visit_counts.get(key, 0)
                        agent.visit_counts[key] = n_visits + 1
                        int_reward = agent.beta_int / np.sqrt(n_visits + 1)
                        value = float(agent.critic(state).numpy()[0][0])
                        agent.record(n, state, action_int, reward, int_reward, value, logit)

                    tot_rew += reward
                    state = next_state

                    if done:
                        if training:
                            agent.calc_advantage(n)
                            # Feed high-return episodes to the SIL buffer as they appear
                            if tot_rew >= SIL_ADD_THRESHOLD:
                                agent.sil_add_episode(agent.obs_buf[n], agent.act_buf[n],
                                                      agent.env_rew_buf[n])
                        break
                rew[n, episode] = tot_rew

            if training:
                all_obs     = np.vstack([s for n in range(agent.actors) for s in agent.obs_buf[n]])
                all_acts    = np.array([a for n in range(agent.actors) for a in agent.act_buf[n]])
                all_adv     = np.concatenate([agent.adv_buf[n] for n in range(agent.actors)])
                all_adv_int = np.concatenate([agent.adv_int_buf[n] for n in range(agent.actors)])
                all_ret     = np.concatenate([agent.ret_buf[n] for n in range(agent.actors)])
                all_logits  = np.vstack([l for n in range(agent.actors) for l in agent.logit_buf[n]])

                all_adv_int = all_adv_int - np.mean(all_adv_int)
                all_adv = all_adv + agent.int_adv_coef * all_adv_int
                all_adv = (all_adv - np.mean(all_adv)) / (np.std(all_adv) + 1e-8)

                obs_t       = tf.cast(all_obs, tf.float32)
                acts_t      = tf.cast(all_acts, tf.int32)
                adv_t       = tf.cast(all_adv, tf.float32)
                ret_t       = tf.cast(all_ret, tf.float32)
                logprob_old = logprobabilities(tf.cast(all_logits, tf.float32), acts_t)

                policy_losses = []
                for _ in range(agent.train_policy_epochs):
                    policy_losses.append(float(agent.train_policy(obs_t, acts_t, adv_t, logprob_old).numpy()))
                value_losses = []
                for _ in range(agent.train_value_function_epochs):
                    value_losses.append(float(agent.train_value_function(obs_t, ret_t).numpy()))

                # SIL phase: imitate buffered better-than-expected transitions
                sil_losses = agent.sil_train()

                agent.anneal_beta()

                if (episode + 1) % 50 == 0:
                    recent_mean = float(np.mean(rew[:, max(0, episode - 49):episode + 1]))
                    print(f"  -> Recent 50-ep mean: {recent_mean:.2f}")
                    if recent_mean >= RECENT_TARGET:
                        print(f"Ordered objective reached at episode {episode + 1}!")
                        return rew[:, :episode + 1], episode

            actor_rews = rew[:, episode]
            print("episode: {}/{} | avg: {:.2f} | max: {:.2f} | sil_buf: {}".format(
                episode + 1, no_episodes, np.mean(actor_rews), np.max(actor_rews),
                len(agent.sil_states)))

            if training:
                print("  policy loss: {:.4f} | value loss: {:.4f} | sil loss: {:.4f}".format(
                    float(np.mean(policy_losses)), float(np.mean(value_losses)),
                    float(np.mean(sil_losses)) if sil_losses else 0.0))
        return rew[:, :episode + 1], episode


# Compute the log-probabilities of taking actions a from the actor NN outputs
def logprobabilities(logit, a):
    logprob_all = tf.nn.log_softmax(logit)
    logprobability = tf.reduce_sum(
        tf.one_hot(a, logit.shape[-1]) * logprob_all, axis=1
    )
    return logprobability


# Discounted cumulative sums of a vector
def discounted_cumulative_sums(x, discount):
    return scipy.signal.lfilter([1], [1, float(-discount)], x[::-1], axis=0)[::-1]


class PPO_Agent:

    # Build the agent: actor, critic, SIL buffer, optimizers
    def __init__(self, agent_hyperparameters, old_model_path=''):
        self.state_size  = agent_hyperparameters["state_size"]
        self.action_size = agent_hyperparameters["no_of_actions"]
        self.gamma       = agent_hyperparameters["gamma"]
        self.lam         = agent_hyperparameters["lam"]
        self.clip_ratio  = agent_hyperparameters["clip_ratio"]
        self.actors      = agent_hyperparameters["actors"]
        self.actor_lr    = agent_hyperparameters["actor_lr"]
        self.critic_lr   = agent_hyperparameters["critic_lr"]

        self.actor = self.nn_model((self.state_size,), self.action_size, units=[64, 64],
                                   old_model_path=old_model_path,
                                   output_init=tf.keras.initializers.Orthogonal(gain=0.01))
        self.train_policy_epochs = TRAIN_POLICY_EPOCHS
        self.critic = self.nn_model((self.state_size,), 1, units=[64, 64])
        self.train_value_function_epochs = TRAIN_VALUE_EPOCHS

        self.beta = tf.Variable(agent_hyperparameters.get("entropy_beta", ENTROPY_BETA), dtype=tf.float32, trainable=False)
        self.beta_min = agent_hyperparameters.get("entropy_beta_min", ENTROPY_BETA_MIN)
        self.anneal_rate = agent_hyperparameters.get("anneal_rate", ANNEAL_RATE)
        self.beta_int = agent_hyperparameters.get("beta_int", BETA_INT)
        self.int_adv_coef = agent_hyperparameters.get("int_adv_coef", INT_ADV_COEF)
        self.visit_counts = {}

        # SIL buffer: flat lists of (state, action, discounted return-to-go)
        self.sil_states  = []
        self.sil_actions = []
        self.sil_returns = []

        self.policy_optimizer = tf.keras.optimizers.Adam(learning_rate=self.actor_lr)
        self.value_optimizer  = tf.keras.optimizers.Adam(learning_rate=self.critic_lr)
        # SIL updates actor+critic jointly; Keras 3 optimizers are locked to the
        # variable set they were first built with, so SIL needs its own optimizer
        self.sil_optimizer    = tf.keras.optimizers.Adam(learning_rate=self.actor_lr)

    # Allocate fresh per-actor rollout buffers at the start of every episode
    def initialize_buffers(self):
        self.obs_buf     = [[] for _ in range(self.actors)]
        self.act_buf     = [[] for _ in range(self.actors)]
        self.env_rew_buf = [[] for _ in range(self.actors)]
        self.int_rew_buf = [[] for _ in range(self.actors)]
        self.val_buf     = [[] for _ in range(self.actors)]
        self.logit_buf   = [[] for _ in range(self.actors)]
        self.adv_buf     = [None] * self.actors
        self.adv_int_buf = [None] * self.actors
        self.ret_buf     = [None] * self.actors

    # Sample an action from the policy pi
    def select_action(self, state, deterministic=False):
        logit = self.actor(state)
        if deterministic:
            action = tf.argmax(logit, axis=1)
        else:
            action = tf.squeeze(tf.random.categorical(logit, 1), axis=1)
        return logit, action

    # Calculate advantages (GAE) and discounted-reward targets, as base
    def calc_advantage(self, n):
        env_rewards = np.array(self.env_rew_buf[n])
        int_rewards = np.array(self.int_rew_buf[n])
        values      = np.array(self.val_buf[n])
        vals_ext    = np.append(values, 0.0)

        deltas_env = env_rewards + self.gamma * vals_ext[1:] - vals_ext[:-1]
        adv_env    = discounted_cumulative_sums(deltas_env, self.gamma * self.lam)
        ret_env    = discounted_cumulative_sums(env_rewards, self.gamma)
        adv_int    = discounted_cumulative_sums(int_rewards, self.gamma * self.lam)

        self.adv_buf[n]     = adv_env
        self.adv_int_buf[n] = adv_int
        self.ret_buf[n]     = ret_env

    # Slowly decay the entropy coefficient toward its floor
    def anneal_beta(self):
        self.beta.assign(max(self.beta_min, float(self.beta) * self.anneal_rate))

    # Store newly observed transitions in the buffer, for each actor and time step
    def record(self, n, state, action, env_reward, int_reward, value, logit):
        self.obs_buf[n].append(state)
        self.act_buf[n].append(action)
        self.env_rew_buf[n].append(env_reward)
        self.int_rew_buf[n].append(int_reward)
        self.val_buf[n].append(value)
        self.logit_buf[n].append(logit.numpy())

    # Add a full episode (states, actions, env rewards) to the SIL buffer
    def sil_add_episode(self, states, actions, rewards):
        rets = discounted_cumulative_sums(np.array(rewards, dtype=np.float64), self.gamma)
        for s, a, R in zip(states, actions, rets):
            self.sil_states.append(np.asarray(s, dtype=np.float32).reshape(self.state_size))
            self.sil_actions.append(int(a))
            self.sil_returns.append(float(R))
        # Trim oldest transitions beyond capacity (demo added first stays only if refreshed;
        # in practice high-return episodes keep re-filling the buffer)
        excess = len(self.sil_states) - SIL_BUFFER_MAX
        if excess > 0:
            self.sil_states  = self.sil_states[excess:]
            self.sil_actions = self.sil_actions[excess:]
            self.sil_returns = self.sil_returns[excess:]

    # Imitate actions whose returns beat the critic’s estimate.
    @tf.function
    def _sil_step(self, obs, act, ret):
        variables = self.actor.trainable_variables + self.critic.trainable_variables
        with tf.GradientTape() as tape:
            logit  = self.actor(obs)
            logp   = logprobabilities(logit, act)
            v      = tf.squeeze(self.critic(obs))
            gap    = tf.nn.relu(ret - v)                       # only positive surprises imitate
            sil_pi = -tf.reduce_mean(logp * tf.stop_gradient(gap))
            sil_v  = 0.5 * tf.reduce_mean(gap ** 2)
            loss   = sil_pi + sil_v
        grads = tape.gradient(loss, variables)
        self.sil_optimizer.apply_gradients(zip(grads, variables))
        return loss

    # Run SIL_EPOCHS minibatch SIL updates from the buffer (no-op while buffer is small).
    # A single demonstration can start imitation.
    # Draw with replacement when the buffer is small.
    def sil_train(self):
        if len(self.sil_states) < 16:
            return []
        losses = []
        for _ in range(SIL_EPOCHS):
            idx = np.random.randint(0, len(self.sil_states), SIL_BATCH)
            obs = tf.constant(np.stack([self.sil_states[i] for i in idx]), dtype=tf.float32)
            act = tf.constant([self.sil_actions[i] for i in idx], dtype=tf.int32)
            ret = tf.constant([self.sil_returns[i] for i in idx], dtype=tf.float32)
            losses.append(float(self._sil_step(obs, act, ret).numpy()))
        return losses

    # Define a neural network (shared MLP body used by actor and critic)
    def nn_model(self, input_shape, output_size, units=[128, 64], old_model_path='', output_init=None):
        inputs  = Input(shape=input_shape)
        x       = Dense(units[0], activation='relu')(inputs)
        x       = Dense(units[1], activation='relu')(x)
        outputs = Dense(output_size, kernel_initializer=output_init)(x) if output_init else Dense(output_size)(x)
        model   = Model(inputs=inputs, outputs=outputs)
        if old_model_path:
            model.load_weights(old_model_path)
        return model

    # Policy network's weight update (clipped PPO objective), as base
    @tf.function
    def train_policy(self, obs, act, adv, logprob_old):
        with tf.GradientTape() as tape:
            logit       = self.actor(obs)
            ratio       = tf.exp(logprobabilities(logit, act) - logprob_old)
            clipped     = tf.clip_by_value(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio)
            entropy     = -tf.reduce_mean(tf.reduce_sum(
                tf.nn.softmax(logit) * tf.nn.log_softmax(logit), axis=1))
            policy_loss = -tf.reduce_mean(tf.minimum(ratio * adv, clipped * adv)) - self.beta * entropy

        policy_grads = tape.gradient(policy_loss, self.actor.trainable_variables)
        self.policy_optimizer.apply_gradients(zip(policy_grads, self.actor.trainable_variables))
        return policy_loss

    # Update value network's weights (regression onto the discounted returns), as base
    @tf.function
    def train_value_function(self, obs, ret):
        with tf.GradientTape() as tape:
            value_loss = tf.reduce_mean((ret - tf.squeeze(self.critic(obs))) ** 2)

        value_grads = tape.gradient(value_loss, self.critic.trainable_variables)
        self.value_optimizer.apply_gradients(zip(value_grads, self.critic.trainable_variables))
        return value_loss


if __name__ == "__main__":

    os.makedirs(SAVE_DIR, exist_ok=True)

    ordered_bonus = True
    agent_hyperparameters = {
        "state_size": STATE_SIZE,
        "no_of_actions": NO_OF_ACTIONS,
        "gamma": GAMMA,
        "lam": LAMBDA,
        "clip_ratio": CLIP_RATIO,
        "actors": ACTORS,
        "actor_lr": ACTOR_LR,
        "critic_lr": CRITIC_LR,
        "entropy_beta": ENTROPY_BETA,
        "entropy_beta_min": ENTROPY_BETA_MIN,
        "anneal_rate": ANNEAL_RATE,
        "beta_int": BETA_INT,
        "int_adv_coef": INT_ADV_COEF,
    }

    # ---- Phase 1: Go-Explore discovery (no neural network) ----
    print("Phase 1: Go-Explore archive expansion...")
    ge_env = GasStationGridWorld(ordered_bonus=ordered_bonus)
    demo_actions, demo_return = go_explore(ge_env)
    if demo_actions is None or demo_return < GE_TARGET:
        print(f"WARNING: no ordered tour found (best return {demo_return:.1f}). "
              f"Training continues with the best trajectory found anyway.")

    # Phase 2: Train PPO and replay promising actions.
    print("Phase 2: PPO training with self-imitation on the demo...")
    environment = GymEnvironment(SAVE_DIR, ordered_bonus=ordered_bonus)
    agent = PPO_Agent(agent_hyperparameters)

    # Seed the SIL buffer by replaying the demo once and collecting 135-dim states
    if demo_actions:
        demo_env = GasStationGridWorld(ordered_bonus=ordered_bonus)
        obs, _ = demo_env.reset()
        tracker = OrderTracker(demo_env)
        s = tracker.reset(obs)
        d_states, d_actions, d_rewards = [], [], []
        for a in demo_actions:
            next_obs, reward, done, truncated, _ = demo_env.step(a)
            d_states.append(s)
            d_actions.append(a)
            d_rewards.append(reward)
            s = tracker.step(next_obs)
            if done:
                break
        agent.sil_add_episode(d_states, d_actions, d_rewards)
        print(f"  [demo] seeded SIL buffer with {len(d_states)} transitions")

    rew_train, episodes_train = environment.trainPPO(agent, TRAIN_EPISODES)

    agent.actors = 1
    rew_test, episodes_test = environment.runPPO(agent, TEST_EPISODES)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(np.mean(rew_train, axis=0))
    plt.title('Training rewards')
    plt.xlabel('Episode')
    plt.subplot(1, 2, 2)
    plt.plot(rew_test[0])
    plt.title('Test Rewards')
    plt.xlabel('Episode')
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'ORD_E_goexplore_PPO_results.png'))
    plt.show()
