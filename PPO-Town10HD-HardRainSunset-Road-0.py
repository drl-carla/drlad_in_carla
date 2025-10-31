'''
This is an example script to train a DQN agent in the Carla environment using the stable-baselines3 library.

This is just a simple example to show that it is possible to train an agent using the stable-baselines3 library.

If you want to train an agent for a more real-life problem, you should consider using more complex models and hyperparameters; or even using other RL libraries compatible with the gym interface.
'''
# viewing the logs in Tensorboard:
# tensorboard --logdir logs/custom_metrics

import time
import os
import numpy as np
from src.env.environment import CarlaEnv # It is mandatory to import the environment even if it is not used in this script
from stable_baselines3 import DQN, PPO
import gymnasium as gym
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage
import torch
from torch.utils.tensorboard import SummaryWriter

models_dir = "models/PPO-Town10HD-HardRainSunset-Road-0"
logs_dir = "logs"

if not os.path.exists(models_dir):
    os.makedirs(models_dir)
if not os.path.exists(logs_dir):
    os.makedirs(logs_dir)


class FixedScenarioWrapper(gym.Wrapper):
    def __init__(self, env, scenario_name):
        super().__init__(env)
        self.scenario_name = scenario_name

    def reset(self, **kwargs):
        # Always pass the fixed scenario name to env.reset
        return self.env.reset(options={"scenario_name": self.scenario_name})

    def step(self, action):
        return self.env.step(action)

def make_env():
    # Use Town01, Clear Noon, straight road, no traffic
    scenario_name = "Town10HD-HardRainSunset-Road-0"  # This scenario has low traffic and is a straight road
    def _env():
        base_env = gym.make(
            'carla-rl-gym-v0',
            time_limit=30,
            initialize_server=False,
            random_weather=False,
            synchronous_mode=True,
            continuous=False,
            show_sensor_data=False,
            has_traffic=False,  # No traffic
            verbose=False
        )
        return FixedScenarioWrapper(base_env, scenario_name)
    env = DummyVecEnv([_env])
    env = VecTransposeImage(env)
    env.reset()
    return env

def main():
    writer = SummaryWriter(log_dir=logs_dir + "/custom_metrics/PPO-Town10HD-HardRainSunset-Road-0")
    try:
        env = make_env()
        env.reset()

        model = PPO("MultiInputPolicy", env, verbose=1, tensorboard_log=logs_dir)
        TIMESTEPS = 10000
        global_step = 0
        prev_avg_reward = 0.0
        for i in range(1, 30):
            episode_rewards = []
            episode_lengths = []
            episode_collisions = []
            episode_discounted_rewards = []
            episode_successes = []
            obs = env.reset()
            done = False
            ep_reward = 0
            ep_length = 0
            ep_discounted_reward = 0
            ep_collision = 0
            ep_success = 0
            gamma = 0.99
            discount = 1.0
            while not done:
                action, _states = model.predict(obs, deterministic=False)
                obs, reward, done, info = env.step(action)
                ep_reward += reward[0] if isinstance(reward, (list, tuple, np.ndarray)) else reward
                ep_length += 1
                ep_discounted_reward += discount * (reward[0] if isinstance(reward, (list, tuple, np.ndarray)) else reward)
                discount *= gamma
                # Collision tracking (requires info dict to have 'collision' key)
                if 'collision' in info:
                    ep_collision += int(info['collision'])
                # Success tracking (requires info dict to have 'success' key)
                if 'success' in info:
                    ep_success += int(info['success'])
            episode_rewards.append(ep_reward)
            episode_lengths.append(ep_length)
            episode_collisions.append(ep_collision)
            episode_discounted_rewards.append(ep_discounted_reward)
            episode_successes.append(ep_success)
            # Policy entropy (from model)
            if hasattr(model, 'logger') and 'train/entropy' in model.logger.name_to_value:
                policy_entropy = model.logger.name_to_value['train/entropy']
            else:
                policy_entropy = None
            # Log metrics to TensorBoard
            writer.add_scalar('Cumulative_Reward', ep_reward, global_step)
            avg_reward = np.mean(episode_rewards)
            writer.add_scalar('Average_Reward', avg_reward, global_step)
            writer.add_scalar('Episode_Length', ep_length, global_step)
            writer.add_scalar('Collision_Rate', ep_collision / max(ep_length, 1), global_step)
            writer.add_scalar('Discounted_Reward', ep_discounted_reward, global_step)
            writer.add_scalar('Success_Rate', ep_success, global_step)
            if policy_entropy is not None:
                writer.add_scalar('Policy_Entropy', policy_entropy, global_step)
            # Convergence Rate: change in average reward
            if global_step > 0:
                convergence_rate = avg_reward - prev_avg_reward
                writer.add_scalar('Convergence_Rate', convergence_rate, global_step)
            prev_avg_reward = avg_reward
            global_step += 1
            # Continue SB3 training
            model.learn(total_timesteps=TIMESTEPS, reset_num_timesteps=False, tb_log_name="PPO-Town10HD-HardRainSunset-Road-0")
            model.save(f"{models_dir}/{TIMESTEPS*i}")
    except Exception as e:
        print(f"Error during training: {e}")
    finally:
        writer.close()
        try:
            env.close()
        except Exception:
            pass
        time.sleep(5)  # Allow Carla to release resources before next run

if __name__ == '__main__':
    main()