# RL Race Car — PPO with Pacejka Dynamics

Trains a PPO agent to drive a miniature race car around the FREIBURG_FULL_TRACK using a custom Gymnasium environment that simulates a vehicle dynamics with the Pacejka tire model.

## Project Structure

```
rl_basics/
├── config/
│   ├── gym_env_config.py       # Config dataclass + loader
│   └── gym_env_config.yaml     # Vehicle parameters (mass, tire coefficients, limits)
├── envs/
│   ├── car_racing_env.py       # Gymnasium env: PacejkaVehicle, Track, CarRacingPacejkaEnv
│   └── test/
│       ├── pure_pursuit.py     # Pure-pursuit baseline controller
│       └── test_car_racing_env.py  # Test the env with pure pursuit
├── ppo/
│   ├── train.py                # PPO training loop (TorchRL)
│   ├── test.py                 # Load a checkpoint and visualize an episode
│   ├── exportPPO.py            # Export actor to TorchScript (.pt) for C++ / ROS
│   └── models/                 # Saved checkpoints (.pth) and exported models (.pt)
├── tracks/
│   ├── FREIBURG_FULL_TRACK.yaml
└── environment.yml             # Conda environment
```

## Environment

### Vehicle Model (`PacejkaVehicle`)

6-DOF dynamic bicycle model with Pacejka Magic Formula lateral tire forces, integrated with RK4 at **40 Hz** (`dt = 0.025 s`).

State: `[x, y, yaw, vx_body, vy_body, yaw_rate]`

### Observation Space (13-D)

| Indices | Signal |
|---------|--------|
| 0–2 | `vx`, `vy`, `yaw_rate` (body frame) |
| 3–4 | `lateral_error`, `heading_error` to track centerline |
| 5–12 | 5 lookahead centerline points expressed in the car's body frame (`x_body`, `y_body` × 5, step size = 10 indices of the track) |

Observations are normalized online using TorchRL's `ObservationNorm` (mean/std computed from 1 000 random steps at startup).

### Action Space (2-D, continuous `[-1, 1]`)

| Index | Signal | Mapping |
|-------|--------|---------|
| 0 | Steering | `[-1, 1]` → `[-δ_max, δ_max]` (0.3 rad) |
| 1 | Throttle | `[-1, 1]` → `[0, T_max]` (1.0) |

### Reward

```
reward = progress_reward   (Δarc_length × 0.5)
       + speed_reward      (vx × 0.1)
       - heading_penalty   (|heading_error| × 0.05)
       - boundary_penalty  (quadratic beyond 30 % of track half-width × 0.2)
       - 20.0              (if car leaves the track)
```

Episodes terminate when the car exits the track boundary or when the step counter exceeds the configured limit (default 1 500 in training and testing).

## Setup

```bash
conda env create -f environment.yml
conda activate env_race_car_RL
```

## Usage

### Training

```bash
python ppo/train.py
```

Checkpoints are saved to `ppo/models/best_ppo_model_<run_id>_step<N>.pth` whenever a new best evaluation reward is found (checked every 10 batches).

**Hyperparameters (in `train.py`):**

| Parameter | Value |
|-----------|-------|
| Network | 3 × 256 Tanh hidden layers |
| Learning rate | 3e-4 (cosine annealed → 0) |
| Frames per batch | 4 096 |
| Total frames | 4 096 000 |
| PPO epochs per batch | 10 |
| Sub-batch size | 64 |
| Clip ε | 0.2 |
| γ / λ (GAE) | 0.99 / 0.95 |
| Entropy coeff | 5e-3 |

### Baseline: Pure Pursuit

```bash
python envs/test/test_car_racing_env.py
```

### Test the trained  (with visualization)

```bash
python ppo/test.py --checkpoint ppo/models/best_ppo_model_<run_id>_step<N>.pth
```

Runs a pure-pursuit geometric controller on the track to sanity-check the environment.

### Export for C++ / ROS Inference

```bash
python ppo/exportPPO.py \
    --checkpoint ppo/models/best_ppo_model_<run_id>_step<N>.pth \
    --output ppo/models/ppo_actor4ros_<run_id>.pt
```

Produces a TorchScript `.pt` file that bakes in observation normalization and outputs `[steer, throttle]` in `[-1, 1]` directly from raw vehicle state. The exported model is loadable via `torch::jit::load` in C++.

**Interface:**

| | Shape | Type | Description |
|-|-------|------|-------------|
| Input | `[batch, 13]` | `float32` | Raw (unnormalized) observation |
| Output | `[batch, 2]` | `float32` | `[steer, throttle]` in `[-1, 1]` |

## Tracks

Track YAML files store the centerline as dense `(x, y)` coordinate arrays plus precomputed `tangentAngle`, `arcLength`, and unit-normal rates used for lateral-error calculation and lookahead. Both the Freiburg circle track and the full Freiburg track are included.
