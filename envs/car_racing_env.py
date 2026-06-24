import gymnasium as gym
from gymnasium import spaces
from tensordict import TensorDict
from torch import Tensor
import torch
import numpy as np
import matplotlib.pyplot as plt
import math
from enum import IntEnum

from config.gym_env_config import GymEnvConfig


class PacejkaVehicleState(IntEnum):
    X = 0
    Y = 1
    YAW = 2
    VX_B = 3
    VY_B = 4
    YAW_RATE = 5


class PacejkaVehicle:
    """6-DOF Dynamic Vehicle Model with Pacejka Tire Model (Bicycle Model approximation)"""
    def __init__(self, config: GymEnvConfig):
        self._param_lr = config.lr
        self._param_eps = config.eps
        self._param_Cm1 = config.Cm1
        self._param_Cm2 = config.Cm2
        self._param_Cd0 = config.Cd0
        self._param_Cd1 = config.Cd1
        self._param_Cd2 = config.Cd2
        self._param_Bf = config.Bf
        self._param_Cf = config.Cf
        self._param_Df = config.Df
        self._param_Br = config.Br
        self._param_Cr = config.Cr
        self._param_Dr = config.Dr
        self._param_lf = config.lf
        self._param_m = config.m
        self._param_I = config.I

        self._param_max_steer = config.delta_max
        self._param_max_throttle = config.T_max
        self._param_vx_max = config.vx_max
        self._param_vy_min = config.vy_min
        self._param_vy_max = config.vy_max
        self._param_dyaw_min = config.dyaw_min
        self._param_dyaw_max = config.dyaw_max

        self._param_gamma = config.gamma
        self._param_dt = config.dt

    def pacejka(self, alpha, B, C, D, E):
        """Calculate lateral tire force using Pacejka Magic Formula"""
        return D * np.sin(C * np.arctan(B * alpha - E * (B * alpha - np.arctan(B * alpha))))

    def ode(self, state, action):
        """Calculate state derivatives"""
        px, py, yaw, vx_b, vy_b, yaw_rate = state
        steer, throttle = action

        #   Slip Angles
        #   Approximation of arctan(w/x) with a polynomial of degree 3
        #   to overcome the discontinuity at x=0. This is needed to avoid
        #   numerical problems with the atan function. The approximation
        #   is applied for x < eps and has the same value and derivative at
        #   x=eps as the atan function.
        w_r = -vy_b + self._param_lr * yaw_rate
        b_r = 0.5 * w_r / (self._param_eps * self._param_eps + w_r * w_r) + 3 / (2 * self._param_eps) * np.arctan(w_r / self._param_eps)
        c_r = -1 / (2 * self._param_eps * self._param_eps * self._param_eps) * np.arctan(w_r / self._param_eps) - w_r / (2 * self._param_eps * self._param_eps) * 1 / (
            w_r * w_r + self._param_eps * self._param_eps
        )
        g_r = b_r * vx_b + c_r * vx_b * vx_b * vx_b

        w_f = -vy_b - self._param_lf * yaw_rate
        b_f = 0.5 * w_f / (self._param_eps * self._param_eps + w_f * w_f) + 3 / (2 * self._param_eps) * np.arctan(w_f / self._param_eps)
        c_f = -1 / (2 * self._param_eps * self._param_eps * self._param_eps) * np.arctan(w_f / self._param_eps) - w_f / (2 * self._param_eps * self._param_eps) * 1 / (
            w_f * w_f + self._param_eps * self._param_eps
        )
        g_f = b_f * vx_b + c_f * vx_b * vx_b * vx_b

        ar = g_r if vx_b < self._param_eps else math.atan2(-vy_b + self._param_lr * yaw_rate, vx_b)
        af = g_f if vx_b < self._param_eps else steer + math.atan2(-vy_b - self._param_lf * yaw_rate, vx_b)

        # forces on the wheels
        Fm = (self._param_Cm1 - self._param_Cm2 * vx_b) * throttle  # motor force
        Ffriction = np.sign(vx_b) * (-self._param_Cd0 - self._param_Cd1 * vx_b - self._param_Cd2 * vx_b * vx_b)  # friction force

        Fx_f = Fm * (1 - self._param_gamma)  # front wheel force, x component
        Fx_r = Fm * self._param_gamma  # rear wheel force, x component

        Fy_f = self._param_Df * np.sin(self._param_Cf * np.arctan(self._param_Bf * af))  # front wheel force, y component
        Fy_r = self._param_Dr * np.sin(self._param_Cr * np.arctan(self._param_Br * ar))  # rear wheel force, y component

        # dynamics including apparent forces
        Fx = Fx_r + Fx_f * np.cos(steer) - Fy_f * np.sin(steer) + self._param_m * vy_b * yaw_rate + Ffriction
        Fy = Fy_r + Fx_f * np.sin(steer) + Fy_f * np.cos(steer) - self._param_m * vx_b * yaw_rate
        Mz = Fy_f * self._param_lf * np.cos(steer) + Fx_f * self._param_lf * np.sin(steer) - Fy_r * self._param_lr

        # Equations of Motion
        dx = vx_b * np.cos(yaw) - vy_b * np.sin(yaw)
        dy = vx_b * np.sin(yaw) + vy_b * np.cos(yaw)
        dyaw = yaw_rate
        dvx = Fx / self._param_m
        dvy = Fy / self._param_m
        dyaw_rate = Mz / self._param_I

        return np.array([dx, dy, dyaw, dvx, dvy, dyaw_rate])

    @property
    def max_steer(self):
        return self._param_max_steer
    
    @property
    def max_throttle(self):
        return self._param_max_throttle

    @property
    def car_length(self):
        return self._param_lf + self._param_lr


    def step_dynamics(self, state, action):
        """RK4 Integration"""
        action = np.clip(action, [-self._param_max_steer, 0.], [self._param_max_steer, self._param_max_throttle])
        dt = self._param_dt

        k1 = self.ode(state, action)
        k2 = self.ode(state + 0.5 * dt * k1, action)
        k3 = self.ode(state + 0.5 * dt * k2, action)
        k4 = self.ode(state + dt * k3, action)
        new_state = state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

        new_state[PacejkaVehicleState.VX_B.value] = np.clip(new_state[PacejkaVehicleState.VX_B.value], 0, self._param_vx_max)  # vx
        new_state[PacejkaVehicleState.VY_B.value] = np.clip(new_state[PacejkaVehicleState.VY_B.value], self._param_vy_min, self._param_vy_max)  # vy
        new_state[PacejkaVehicleState.YAW_RATE.value] = np.clip(new_state[PacejkaVehicleState.YAW_RATE.value], self._param_dyaw_min, self._param_dyaw_max)  # yaw_rate

        return new_state


class Track:
    """Loads track from YAML and handles spatial queries"""
    def __init__(self, yaml_path):
        import yaml
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
            track_config = data.get('track', {})
            if track_config is None:
                raise ValueError(f"Track configuration is missing in {yaml_path}")

            self._track_width = track_config.get('trackWidth', 0.85)
            self._track_length = track_config.get('trackLength', 10.0)
            xCoords = np.array(track_config.get('xCoords', []))
            yCoords = np.array(track_config.get('yCoords', []))
            self._trajectory_coordinates = np.column_stack((xCoords, yCoords))
            self._x_rate = np.array(track_config.get('xRate', []))
            self._y_rate = np.array(track_config.get('yRate', []))
            self._tangent_angle = self.unwrap_yaw_angle(np.array(track_config.get('tangentAngle', [])))
            self._arc_length = np.array(track_config.get('arcLength', []))


    def unwrap_yaw_angle(self, tangent_angle):
        tangent_angle_unwrapped = [0] * 2 * len(tangent_angle)
        for i in range(len(tangent_angle)):
            tangent_angle_unwrapped[i] = tangent_angle[i]
            tan_ang = tangent_angle[i]
            if i == 0:
                tangent_angle_unwrapped[i] = tan_ang
            else:
                diff = tan_ang - tangent_angle_unwrapped[i - 1]
                if abs(diff) < 1.0:
                    tangent_angle_unwrapped[i] = tan_ang
                else:
                    tangent_angle_unwrapped[i] = math.pi + (math.pi + tan_ang)

        for i in range(len(tangent_angle), len(tangent_angle_unwrapped)):
            tangent_angle_unwrapped[i] = (
                tangent_angle_unwrapped[i - len(tangent_angle)] + 2.0 * math.pi
            )

        return tangent_angle_unwrapped

    def get_closest_track_point_idx(self, query_point: np.ndarray):
        dist = np.linalg.norm(self._trajectory_coordinates - query_point, axis=1)
        dist_min = np.argmin(dist)
        return dist_min, dist[dist_min]

    def get_closest_trajectory_point(self, query_point):
        point_idx, best_distance = self.get_closest_track_point_idx(query_point)
        return self._trajectory_coordinates[point_idx, :], best_distance

    def get_info(self, state: np.ndarray):
        track_point_idx, lateral_error = self.get_closest_track_point_idx(state[:PacejkaVehicleState.Y.value + 1])
        tangent_angle = self._tangent_angle[track_point_idx]
        heading_error = (tangent_angle - state[PacejkaVehicleState.YAW.value] + math.pi) % (2 * math.pi) - math.pi
        return self._arc_length[track_point_idx], lateral_error, heading_error
    
    def get_lookahead_centerline_points(self, current_idx: int, n_lookahead: int, lookahead_step: int) -> np.ndarray:
        """Returns n_lookahead centerline points ahead of current_idx, each spaced lookahead_step indices apart."""
        n_pts = self._trajectory_coordinates.shape[0]
        indices = [(current_idx + (i + 1) * lookahead_step) % n_pts for i in range(n_lookahead)]
        return self._trajectory_coordinates[indices, :]

    def get_track_error(self, state: np.ndarray):
        track_idx, _ = self.get_closest_track_point_idx(state[:PacejkaVehicleState.Y.value + 1])

        closest_pt = self._trajectory_coordinates[track_idx, :]
        next_idx = (track_idx + 1) % self._trajectory_coordinates.shape[0] # Roll over
        next_pt = self._trajectory_coordinates[next_idx, :]  # Operator Handles roll over

        # Calculate Side
        # -1 if car on the left of the track, +1 if car on the right of track
        side = (((next_pt[0] - closest_pt[0]) * (state[PacejkaVehicleState.Y.value] - closest_pt[1]) -
                 (next_pt[1] - closest_pt[1]) * (state[PacejkaVehicleState.X.value] - closest_pt[0])) > 0) * (-2.0) + 1.0

        # Calculate lateral error
        err_num = np.abs((next_pt[1] - closest_pt[1]) * state[PacejkaVehicleState.X.value] - (next_pt[0] - closest_pt[0]) * state[PacejkaVehicleState.Y.value] \
                            + next_pt[0] * closest_pt[1] - next_pt[1] * closest_pt[0])
        err_den = np.linalg.norm(next_pt - closest_pt)
        # print(f"Track Error Calculation: num={err_num:.4f}, den={err_den:.4f}, side={side}, lat_error={err_num / err_den:.4f}")
        lat_error = err_num / err_den
        return track_idx, side, lat_error


    @property
    def trajectory_coordinates(self):
        return self._trajectory_coordinates
    
    @property
    def tangent_angle(self):
        return self._tangent_angle

    @property
    def x_rate(self):
        return self._x_rate

    @property
    def y_rate(self):
        return self._y_rate
    
    @property
    def track_width(self):
        return self._track_width

    @property
    def track_length(self):
        return self._track_length


class CarRacingPacejkaEnv(gym.Env):
    metadata = {'render_modes': ['human']}

    def __init__(self, config:GymEnvConfig, track_yaml: str, render_mode=None):
        super().__init__()
        self.vehicle = PacejkaVehicle(config)
        self.track = Track(track_yaml)
        self.render_mode = render_mode
        self.dt = config.dt
        self._succeed_travel_distance = self.track.track_length * 2.0 # HARDCODED
        self._n_lookahead = config.n_lookahead
        self._lookahead_step = config.lookahead_step

        # Action: [Steering angle, Throttle]
        # Steering: -1 to 1 (mapped to -max_steer to max_steer)
        # Throttle: -1 to 1 (0 to Throttle)
        self.action_space = spaces.Box(
            low=np.array([np.float32(-1.0), np.float32(-1.0)]),
            high=np.array([np.float32(1.0), np.float32(1.0)]),
            dtype=np.float32
        )

        # Observation: State + lateral/heading errors + lookahead centerline points (body frame)
        obs_dim = 3 + 2 + 2 * self._n_lookahead
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self.device = (
            torch.device(0)
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        
        # State: [x, y, yaw, vx, vy, r]
        self.state = None
        self.prev_progress = 0
        self.num_laps = 0
        self.sim_step_counter = 0
        self.fig, self.ax = None, None


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Start at the first centerline point, facing the right direction
        start_idx = np.random.randint(0, self.track.trajectory_coordinates.shape[0])
        x, y = self.track.trajectory_coordinates[start_idx, :]
        yaw = self.track.tangent_angle[start_idx]

        x += np.random.uniform(-0.25, 0.25)
        y += np.random.uniform(-0.25, 0.25)
        yaw += np.random.uniform(-0.3, 0.3)
        vx_b = np.random.uniform(0.0, 0.5)
        vy_b = np.random.uniform(-0.1, 0.1)
        yaw_rate = np.random.uniform(-0.1, 0.1)
        
        self.state = np.array([x, y, yaw, vx_b, vy_b, yaw_rate], dtype=np.float64)

        obs = self._get_obs()
        progress, lateral_error, heading_error = self.track.get_info(self.state)
        self.prev_progress = progress
        self.start_progress = progress
        self.num_laps = 0
        self.sim_step_counter = 0
        
        return obs, {
            'progress': progress,
            'lateral_error': lateral_error,
            'heading_error': heading_error
        }


    def _get_obs(self):
        track_idx, lateral_error = self.track.get_closest_track_point_idx(self.state[:2])
        tangent_angle = self.track.tangent_angle[track_idx]
        heading_error = (tangent_angle - self.state[PacejkaVehicleState.YAW] + math.pi) % (2 * math.pi) - math.pi

        lookahead_pts = self.track.get_lookahead_centerline_points(track_idx, self._n_lookahead, self._lookahead_step)
        x, y, yaw = self.state[0], self.state[1], self.state[2]
        dx = lookahead_pts[:, 0] - x
        dy = lookahead_pts[:, 1] - y
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        x_body = dx * cos_yaw + dy * sin_yaw   # forward axis
        y_body = -dx * sin_yaw + dy * cos_yaw  # left axis
        lookahead_flat = np.stack([x_body, y_body], axis=1).flatten()

        return np.concatenate((self.state[PacejkaVehicleState.VX_B:], [lateral_error, heading_error], lookahead_flat), dtype=np.float32)


    def normalize_action(self, action: np.ndarray):
         # Map to [-1, 1]
        normalized_steer = action[0] / self.vehicle.max_steer
        normalized_throttle = action[1] / self.vehicle.max_throttle * 2.0 - 1.0
        return np.array([normalized_steer, normalized_throttle])


    def map_normalized_action_to_vehicle_action(self, action: np.ndarray):
        # Map normalized action to vehicle limits
        steer = action[0] * self.vehicle.max_steer # Map [-1, 1] to [-max_steer, max_steer]
        throttle = (action[1] + 1) / 2 * self.vehicle.max_throttle  # Map [-1, 1] to [0, max_throttle]
        return np.array([steer, throttle])


    def step(self, normalized_action: np.ndarray):
        vehicle_action = self.map_normalized_action_to_vehicle_action(normalized_action)
        self.state = self.vehicle.step_dynamics(self.state, vehicle_action)
        self.state[PacejkaVehicleState.VX_B] += np.random.normal(0, 0.01)
        self.state[PacejkaVehicleState.VY_B] += np.random.normal(0, 0.002)
        self.state[PacejkaVehicleState.YAW_RATE] += np.random.normal(0, 0.01)
        self.sim_step_counter += 1

        # Get track info
        progress, lateral_error, heading_error = self.track.get_info(self.state)
        # Handle lap counting and progress wrapping [HARD CODED PARAMETERS]
        if self.prev_progress >= (self.num_laps + 0.95) * self.track.track_length and progress < 0.05 * self.track.track_length:
            self.num_laps += 1
            # print(f"Lap Completed! Total Laps: {self.num_laps}")
        progress += self.num_laps * self.track.track_length

        # ---- speed-focused reward ----
        # Primary signal: progress along the track = forward speed in the racing direction.
        # (Do NOT swap this for raw vx_b — that rewards sideways/off-line speed.)
        progress_reward = (progress - self.prev_progress) * 20.0

        # Small bootstrap so the policy learns early that throttle pays — helps it
        # escape the slow-but-safe local optimum the old reward converged to.
        speed_reward = 0.10 * self.state[PacejkaVehicleState.VX_B]

        # Stay on track, but ONLY penalize near the edge so the car can use the full
        # track width (apex-cutting) instead of timidly hugging the centerline.
        boundary_fraction = abs(lateral_error) / self.track.track_width * 2.0
        boundary_penalty  = -max(0.0, boundary_fraction - 0.6) ** 2 * 1.0

        # Heading penalty REMOVED: forcing tangent alignment forbids true racing lines.
        # If the car becomes unstable/spins in training, add back a tiny term:
        #   heading_penalty = -abs(heading_error) * 0.02  (and add it to `reward`)

        reward = progress_reward + speed_reward + boundary_penalty

        # Check Termination
        terminated = False
        if abs(lateral_error) > (self.track.track_width / 2.0):
            terminated = True
            reward -= 5.0   # modest: leaving the track already kills all future progress reward

        # NOTE: In train.py, the max_step termination is set. One episode simply runs until the car leaves the track or hits the specified number of steps.

        # Truncation (Time limit)
        truncated = False
        
        self.prev_progress = progress
        
        if self.render_mode == "human":
            self.render(vehicle_action)

        info = {
            'progress': progress,
            'lateral_error': lateral_error,
            'heading_error': heading_error
        }
            
        return self._get_obs(), np.array([reward], dtype=np.float32), np.array([terminated]), np.array([truncated]), info

    def render(self, vehicle_action=None):
        if self.fig is None:
            plt.ion()
            self.fig, self.ax = plt.subplots(figsize=(8, 8))
        
        self.ax.clear()
        
        # Draw Track
        self.ax.plot(self.track.trajectory_coordinates[:, 0], self.track.trajectory_coordinates[:, 1], 'k--', alpha=0.5)
        self.ax.plot(
            self.track.trajectory_coordinates[:, 0] + self.track.y_rate * self.track.track_width / 2,
            self.track.trajectory_coordinates[:, 1] - self.track.x_rate * self.track.track_width / 2,
            markersize=1,
        )
        self.ax.plot(
            self.track.trajectory_coordinates[:, 0] - self.track.y_rate * self.track.track_width / 2,
            self.track.trajectory_coordinates[:, 1] + self.track.x_rate * self.track.track_width / 2,
            markersize=1,
        )
        
        # Draw Car
        x, y, yaw, vx, _, _ = self.state
        dx = 1.5 * self.vehicle.car_length * np.cos(yaw)
        dy = 1.5 * self.vehicle.car_length * np.sin(yaw)
        self.ax.plot([x - dx, x + dx], [y - dy, y + dy], color="tab:blue", linewidth=2) # Heading arrow
        self.ax.plot(x, y, color="tab:blue", marker="o", markersize=6) # Car center

        if vehicle_action is not None:
            steer, _ = vehicle_action
            dx_steer = 1.5 * self.vehicle.car_length *  np.cos(yaw + steer)
            dy_steer = 1.5 * self.vehicle.car_length *  np.sin(yaw + steer)
            self.ax.plot([x, x + dx_steer], [y, y + dy_steer], color="tab:orange", linewidth=2) # Steering direction

        self.ax.set_aspect('equal')
        self.ax.set_title(f"Speed: {vx:.1f} m/s")
        
        plt.pause(0.01)

    def close(self):
        if self.fig is not None:
            plt.close()
            self.fig, self.ax = None, None
