import os
import sys
import glob
import argparse

import torch
from tensordict.nn import TensorDictModule
from tensordict.nn.distributions import NormalParamExtractor
from torch import nn

from torchrl.envs.transforms import ObservationNorm, InitTracker
from torchrl.envs import GymWrapper, TransformedEnv, StepCounter, Compose
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import ProbabilisticActor, TanhNormal, ValueOperator

local_path = os.path.abspath(os.path.dirname(__file__))
sys.path.append(os.path.join(local_path, '..'))
from config.gym_env_config import get_gym_env_config
from envs.car_racing_env import CarRacingPacejkaEnv


def pick_checkpoint(models_dir: str) -> str:
    checkpoints = sorted(glob.glob(os.path.join(models_dir, "*.pth")))
    if not checkpoints:
        raise FileNotFoundError(f"No .pth files found in {models_dir}")
    if len(checkpoints) == 1:
        return checkpoints[0]
    print("Available checkpoints:")
    for idx, path in enumerate(checkpoints):
        print(f"  [{idx}] {os.path.basename(path)}")
    choice = int(input("Select checkpoint index: "))
    return checkpoints[choice]


def test(checkpoint_path: str | None = None, max_steps: int = 1500):
    device = torch.device("cpu")
    num_cells = 256

    gym_env_config = get_gym_env_config(
        os.path.join(local_path, "..", "config", "gym_env_config.yaml")
    )
    env_race_car = CarRacingPacejkaEnv(
        config=gym_env_config,
        track_yaml=os.path.join(local_path, "..", "tracks", "FREIBURG_FULL_TRACK.yaml"),
        render_mode="human",
    )
    env_torchrl = GymWrapper(env_race_car, device=device)

    norm_transform = ObservationNorm(in_keys=["observation"])
    env = TransformedEnv(
        env_torchrl,
        Compose(InitTracker(), norm_transform, StepCounter(max_steps=max_steps)),
    )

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
        return_log_prob=False,
    )

    if checkpoint_path is None:
        checkpoint_path = pick_checkpoint(os.path.join(local_path, "models"))
    print(f"Loading checkpoint: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)

    norm_state = ckpt["norm_transform_state_dict"]
    norm_transform.register_buffer("loc", norm_state["loc"])
    norm_transform.register_buffer("scale", norm_state["scale"])

    norm_loc = norm_transform.loc.cpu().numpy()
    norm_scale = norm_transform.scale.cpu().numpy()

    # Trigger lazy layer initialization, then load trained weights
    td_sample = env.reset()
    with torch.no_grad():
        policy_module_actor(td_sample)
    policy_module_actor.load_state_dict(ckpt["actor_state_dict"])
    best_reward = ckpt.get("best_eval_reward", float("nan"))
    step = ckpt.get("step", "?")
    print(f"Checkpoint: step={step}, best eval reward={best_reward:.4f}")

    policy_module_actor.eval()

    print("Running episode (close the plot window or press Ctrl-C to stop)...")
    total_reward = 0.0
    n_steps = 0

    td = env.reset()
    with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
        while True:
            # print(f"Step: {n_steps} | obs: {(td['observation'].cpu().numpy() - norm_loc) / norm_scale}")
            td = policy_module_actor(td)
            td = env.step(td)
            reward = td["next", "reward"].item()
            total_reward += reward
            n_steps += 1

            terminated = td["next", "terminated"].any().item()
            truncated = td["next", "truncated"].any().item()

            if terminated or truncated:
                reason = "terminated (off-track or goal)" if terminated else "truncated (step limit)"
                print(f"Episode ended after {n_steps} steps | reason: {reason} | total reward: {total_reward:.2f}")
                break

            td = td["next"]

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to .pth checkpoint")
    parser.add_argument("--max-steps", type=int, default=1500, help="Max steps per episode")
    args = parser.parse_args()
    test(checkpoint_path=args.checkpoint, max_steps=args.max_steps)
