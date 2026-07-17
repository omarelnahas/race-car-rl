from collections import defaultdict

import matplotlib.pyplot as plt
import torch
from tensordict.nn import TensorDictModule
from tensordict.nn.distributions import NormalParamExtractor
from torch import nn

from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.envs.transforms import ObservationNorm, InitTracker
from torchrl.envs import GymWrapper, TransformedEnv, StepCounter, Compose
from torchrl.envs import default_info_dict_reader

from torchrl.collectors import Collector
from torchrl.envs.libs.gym import GymEnv
from torchrl.envs.utils import check_env_specs, ExplorationType, set_exploration_type
from torchrl.modules import ProbabilisticActor, TanhNormal, ValueOperator
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE
from tqdm import tqdm

import os
import sys
local_path = os.path.abspath(os.path.dirname(__file__))
sys.path.append(os.path.join(local_path, '..'))
from config import gym_env_config
from config.gym_env_config import get_gym_env_config
from envs.car_racing_env import CarRacingPacejkaEnv

import random
from datetime import datetime

def train():
    random.seed(datetime.now().timestamp())
    train_random_idx = random.randint(0, 100000)

    device = (
        torch.device(0)
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    num_cells = 256  # number of cells in each layer i.e. output dim.
    lr = 3e-4
    max_grad_norm = 1.0

    frames_per_batch = 4096
    total_frames = 4096000
    sub_batch_size = 64  # cardinality of the sub-samples gathered from the current data in the inner loop
    num_epochs = 10  # optimization steps per batch of data collected
    clip_epsilon = (
        0.2  # clip value for PPO loss: see the equation in the intro for more context.
    )
    gamma = 0.99
    lmbda = 0.95
    entropy_eps = 5e-3

    # Create the environment
    gym_env_config = get_gym_env_config(os.path.join(local_path, "..", "config", "gym_env_config.yaml"))
    env_race_car = CarRacingPacejkaEnv(config=gym_env_config, track_yaml=os.path.join(local_path, "..", "tracks", "FREIBURG_FULL_TRACK.yaml"))
    env_torchrl = GymWrapper(env_race_car, device=device)
    env_torchrl.set_info_dict_reader(
        default_info_dict_reader(["lateral_error", "heading_error", "progress"])
    )

    norm_transform = ObservationNorm(in_keys=["observation"])
    env = TransformedEnv(env_torchrl, Compose(InitTracker(), norm_transform, StepCounter(max_steps=1500)))
    norm_transform.init_stats(num_iter=1000, reduce_dim=0)
    print("Obs norm mean:", norm_transform.loc)
    print("Obs norm std: ", norm_transform.scale)

    actor_net = nn.Sequential(
        nn.LazyLinear(num_cells, device=device),
        nn.Tanh(),
        nn.LazyLinear(num_cells, device=device),
        nn.Tanh(),
        nn.LazyLinear(num_cells, device=device),
        nn.Tanh(),
        nn.LazyLinear(2 * env_race_car.action_space.shape[-1], device=device),
        NormalParamExtractor(),
    )

    policy_module = TensorDictModule(
        actor_net, in_keys=["observation"], out_keys=["loc", "scale"]
    )

    policy_module_actor = ProbabilisticActor(
        module=policy_module,
        in_keys=["loc", "scale"],
        distribution_class=TanhNormal,
        distribution_kwargs={
            "low": env_race_car.action_space.low,
            "high": env_race_car.action_space.high,
        },
        return_log_prob=True,
    )

    value_net = nn.Sequential(
        nn.LazyLinear(num_cells, device=device),
        nn.Tanh(),
        nn.LazyLinear(num_cells, device=device),
        nn.Tanh(),
        nn.LazyLinear(num_cells, device=device),
        nn.Tanh(),
        nn.LazyLinear(1, device=device),
    )

    value_module = ValueOperator(
        module=value_net,
        in_keys=["observation"],
    )

    collector = Collector(
        env,
        policy_module_actor,
        frames_per_batch=frames_per_batch,
        total_frames=total_frames,
        split_trajs=False,
        device=device,
    )

    replay_buffer = ReplayBuffer(
            storage=LazyTensorStorage(max_size=frames_per_batch),
            sampler=SamplerWithoutReplacement(),
        )

    advantage_module = GAE(
        gamma=gamma, lmbda=lmbda, value_network=value_module, average_gae=True
    )

    loss_module = ClipPPOLoss(
        actor_network=policy_module_actor,
        critic_network=value_module,
        clip_epsilon=clip_epsilon,
        entropy_bonus=bool(entropy_eps),
        entropy_coeff=entropy_eps,
        # these keys match by default but we set this for completeness
        critic_coeff=1.0,
        loss_critic_type="smooth_l1",
    )

    optim = torch.optim.Adam(loss_module.parameters(), lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, total_frames // frames_per_batch, 0.0
    )

    best_eval_reward = float("-inf")

    td_sample = env.reset()
    with torch.no_grad():
        policy_module_actor(td_sample)
        value_module(td_sample)

    logs = defaultdict(list)
    pbar = tqdm(total=total_frames)
    eval_str = ""

    # We iterate over the collector until it reaches the total number of frames it was
    # designed to collect:
    for i, tensordict_data in enumerate(collector):
        # we now have a batch of data to work with. Let's learn something from it.
        for _ in range(num_epochs):
            # We'll need an "advantage" signal to make PPO work.
            # We re-compute it at each epoch as its value depends on the value
            # network which is updated in the inner loop.
            advantage_module(tensordict_data)
            data_view = tensordict_data.reshape(-1)
            replay_buffer.extend(data_view.cpu())
            for _ in range(frames_per_batch // sub_batch_size):
                subdata = replay_buffer.sample(sub_batch_size)
                loss_vals = loss_module(subdata.to(device))
                loss_value = (
                    loss_vals["loss_objective"]
                    + loss_vals["loss_critic"]
                    + loss_vals["loss_entropy"]
                )

                # Optimization: backward, grad clipping and optimization step
                loss_value.backward()
                # this is not strictly mandatory but it's good practice to keep
                # your gradient norm bounded
                torch.nn.utils.clip_grad_norm_(loss_module.parameters(), max_grad_norm)
                optim.step()
                optim.zero_grad()

        logs["reward"].append(tensordict_data["next", "reward"].mean().item())
        pbar.update(tensordict_data.numel())
        cum_reward_str = (
            f"average reward={logs['reward'][-1]: 4.4f} (init={logs['reward'][0]: 4.4f})"
        )
        logs["step_count"].append(tensordict_data["step_count"].max().item())
        stepcount_str = f"step count (max): {logs['step_count'][-1]}"
        logs["lr"].append(optim.param_groups[0]["lr"])
        lr_str = f"lr policy: {logs['lr'][-1]: 4.4f}"

        pbar.set_description(", ".join([eval_str, cum_reward_str, stepcount_str, lr_str]))

        # We're also using a learning rate scheduler. Like the gradient clipping,
        # this is a nice-to-have but nothing necessary for PPO to work.
        scheduler.step()

        if i % 10 == 0:
            with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
                eval_rollout = env.rollout(1000, policy_module_actor)
                logs["eval reward"].append(eval_rollout["next", "reward"].mean().item())
                logs["eval reward (sum)"].append(
                    eval_rollout["next", "reward"].sum().item()
                )
                logs["eval step_count"].append(eval_rollout["step_count"].max().item())

                # Log tracking quality metrics from info dict
                lat_err = eval_rollout["next", "lateral_error"].abs().mean().item()
                head_err = eval_rollout["next", "heading_error"].abs().mean().item()
                logs["eval lat_err"].append(lat_err)
                logs["eval head_err"].append(head_err)

                eval_str = (
                    f"eval cumulative reward: {logs['eval reward (sum)'][-1]: 4.4f} "
                    f"(init: {logs['eval reward (sum)'][0]: 4.4f}), "
                    f"eval step-count: {logs['eval step_count'][-1]}, "
                    f"lat_err: {lat_err:.3f}m, head_err: {head_err:.3f}rad"
                )
                del eval_rollout

            current_eval_reward = logs["eval reward (sum)"][-1]
            if current_eval_reward > best_eval_reward:
                best_eval_reward = current_eval_reward
                torch.save({
                    'actor_state_dict': policy_module_actor.state_dict(),
                    'critic_state_dict': value_module.state_dict(),
                    'norm_transform_state_dict': norm_transform.state_dict(),
                    'optim_state_dict': optim.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_eval_reward': best_eval_reward,
                    'step': i,
                }, os.path.join(local_path, "models", f"best_ppo_model_{train_random_idx}_step{i}.pth"))
                print(f"★ Step {i}: New best eval reward {best_eval_reward:.4f}. Model saved.")

        collector.update_policy_weights_()

    collector.shutdown()
    env.close()


if __name__ == "__main__":
    train()
