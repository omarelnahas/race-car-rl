import gymnasium as gym
import os
import sys

local_path = os.path.abspath(os.path.dirname(__file__))
sys.path.append(os.path.join(local_path, '..', '..'))

from envs.car_racing_env import CarRacingPacejkaEnv
from envs.test.pure_pursuit import PurePursuitController
from config.gym_env_config import get_gym_env_config
import numpy as np

gym_env_config = get_gym_env_config(os.path.join(local_path, "..", "..", "config", "gym_env_config.yaml"))
env = CarRacingPacejkaEnv(config=gym_env_config, track_yaml=os.path.join(local_path, "..", "..", "tracks", "FREIBURG_FULL_TRACK.yaml"), render_mode='human')
pp_controller = PurePursuitController(track=env.track, vehicle=env.vehicle)

obs, info = env.reset()
total_reward = 0.0
last_lateral_error = 0.

for step in range(2000):
    # Simple P-Controller to follow the track
    progress = info['progress']
    heading_error = info['heading_error']
    lateral_error = info['lateral_error']
    
    state=env.state
    action = pp_controller.get_action(state)
    normalized_action = env.normalize_action(action)
    
    obs, reward, terminated, truncated, info = env.step(normalized_action)
    total_reward += reward[0]

    print(f"Step: {step}. lateral_error={lateral_error}. Action: Steer={normalized_action[0]:.2f}, Throttle={normalized_action[1]:.2f}. Progress: {progress:.1f}m. Total Reward: {total_reward:.2f}")
    
    if terminated or truncated:
        print(f"Finished at step {step}! Total Reward: {total_reward:.2f}, Progress: {info['progress']:.1f}m")
        break

env.close()
