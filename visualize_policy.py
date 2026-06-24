import os, sys, torch, numpy as np
import matplotlib
matplotlib.use("Agg")  # no display needed — renders to file
import matplotlib.pyplot as plt
import matplotlib.patches as patches

sys.path.insert(0, os.path.abspath("."))

from torchrl.envs.utils import set_exploration_type, ExplorationType
from envs.car_racing_env import CarRacingPacejkaEnv
from config.gym_env_config import get_gym_env_config
from torchrl.envs import GymWrapper, TransformedEnv, ObservationNorm
from torchrl.modules import ProbabilisticActor, TanhNormal
from tensordict.nn import TensorDictModule
import torch.nn as nn

# --- load env ---
config = get_gym_env_config("config/gym_env_config.yaml")
raw_env = CarRacingPacejkaEnv(config=config, track_yaml="tracks/FREIBURG_FULL_TRACK.yaml", render_mode=None)

from torchrl.envs import default_info_dict_reader
env_wrapped = GymWrapper(raw_env)
env_wrapped.set_info_dict_reader(default_info_dict_reader(["lateral_error", "heading_error", "progress"]))
norm_transform = ObservationNorm(in_keys=["observation"])
env = TransformedEnv(env_wrapped, norm_transform)

# --- load checkpoint ---
import glob
checkpoints = sorted(glob.glob("ppo/models/*.pth"), key=os.path.getmtime)
checkpoint_path = checkpoints[-1]
print(f"Loading: {checkpoint_path}")
ckpt = torch.load(checkpoint_path, map_location="cpu")

norm_state = ckpt["norm_transform_state_dict"]
norm_transform.register_buffer("loc", norm_state["loc"])
norm_transform.register_buffer("scale", norm_state["scale"])

# --- rebuild policy (must match train.py architecture exactly) ---
from tensordict.nn.distributions import NormalParamExtractor

num_cells = 256
actor_net = nn.Sequential(
    nn.LazyLinear(num_cells),
    nn.Tanh(),
    nn.LazyLinear(num_cells),
    nn.Tanh(),
    nn.LazyLinear(num_cells),
    nn.Tanh(),
    nn.LazyLinear(2 * raw_env.action_space.shape[-1]),
    NormalParamExtractor(),
)
policy_module = TensorDictModule(actor_net, in_keys=["observation"], out_keys=["loc", "scale"])
policy_actor = ProbabilisticActor(
    module=policy_module,
    in_keys=["loc", "scale"],
    distribution_class=TanhNormal,
    distribution_kwargs={
        "low": raw_env.action_space.low,
        "high": raw_env.action_space.high,
    },
    return_log_prob=False,
)
# Trigger LazyLinear shape inference first, then load weights
td_sample = env.reset()
with torch.no_grad():
    policy_actor(td_sample)
policy_actor.load_state_dict(ckpt["actor_state_dict"])
policy_actor.eval()

# --- run episode and record trajectory ---
td = env.reset()
xs, ys, lat_errs, head_errs, rewards = [], [], [], [], []

with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
    for _ in range(1500):
        td = policy_actor(td)
        td = env.step(td)
        state = raw_env.state
        xs.append(state[0])
        ys.append(state[1])
        lat_errs.append(td["next", "lateral_error"].item())
        head_errs.append(td["next", "heading_error"].item())
        rewards.append(td["next", "reward"].item())
        terminated = td["next", "terminated"].any().item()
        truncated  = td["next", "truncated"].any().item()
        td = td["next"]
        if terminated or truncated:
            print(f"Episode ended: terminated={terminated}, truncated={truncated}")
            break

print(f"Steps: {len(xs)}, Total reward: {sum(rewards):.2f}")
print(f"Mean lat_err: {np.mean(np.abs(lat_errs)):.4f}m, mean head_err: {np.mean(np.abs(head_errs)):.4f}rad")

# --- plot ---
track_coords = raw_env.track.trajectory_coordinates
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Plot 1: trajectory vs track
axes[0].plot(track_coords[:, 0], track_coords[:, 1], 'k--', linewidth=1, label='centerline')
sc = axes[0].scatter(xs, ys, c=range(len(xs)), cmap='plasma', s=2, label='car path')
plt.colorbar(sc, ax=axes[0], label='timestep')
axes[0].set_title('Trajectory (color = time)')
axes[0].set_aspect('equal')
axes[0].legend()

# Plot 2: lateral error over time
axes[1].plot(np.abs(lat_errs), color='steelblue')
axes[1].axhline(np.mean(np.abs(lat_errs)), color='red', linestyle='--', label=f'mean={np.mean(np.abs(lat_errs)):.3f}m')
axes[1].set_title('Lateral Error over time')
axes[1].set_xlabel('step')
axes[1].set_ylabel('|lat_err| (m)')
axes[1].legend()

# Plot 3: reward over time
axes[2].plot(rewards, color='green')
axes[2].axhline(np.mean(rewards), color='red', linestyle='--', label=f'mean={np.mean(rewards):.4f}')
axes[2].set_title('Reward per step')
axes[2].set_xlabel('step')
axes[2].set_ylabel('reward')
axes[2].legend()

plt.tight_layout()
plt.savefig("policy_visualization.png", dpi=150)
print("Saved: policy_visualization.png")

# Also save trajectory as numpy for MPCC reference
np.save("reference_trajectory.npy", np.column_stack([xs, ys]))
print("Saved: reference_trajectory.npy")
