import numpy as np
import math

class PurePursuitController:
    def __init__(self, track, vehicle):
        self.track = track
        self.vehicle = vehicle

        # Pure Pursuit Hyperparameters
        self.min_lookahead = 0.3    # Minimum lookahead distance (m)
        self.k_dd = 0.5             # Lookahead distance gain (m / (m/s))
        self.max_lookahead = 0.6   # Maximum lookahead distance (m)
        
        # Speed Control Hyperparameters
        self.target_speed = 2.0    # Target cruising speed (m/s)

    def find_lookahead_point(self, x, y, vx_b):
        """Find the target point on the centerline based on lookahead distance"""
        # Calculate dynamic lookahead distance based on current forward speed
        lookahead_dist = self.min_lookahead + self.k_dd * vx_b
        lookahead_dist = np.clip(lookahead_dist, self.min_lookahead, self.max_lookahead)
        
        # Find the closest point on the track
        closest_idx, _  = self.track.get_closest_track_point_idx(np.array([x, y]))
        
        # Search forward from the closest point to find the lookahead point
        lookahead_idx = closest_idx
        num_points = self.track.trajectory_coordinates.shape[0]
        
        for i in range(1, num_points):
            idx = (closest_idx + i) % num_points # Wrap around for closed loop
            tmp = self.track.trajectory_coordinates[idx]
            dist = np.linalg.norm(tmp - np.array([x, y]))
            
            if dist >= lookahead_dist:
                lookahead_idx = idx
                break
                
        # Return the coordinates of the lookahead point
        return self.track.trajectory_coordinates[lookahead_idx]

    def compute_steering(self, x, y, yaw, lookahead_point):
        """Calculate the steering angle using the Pure Pursuit geometry"""
        
        # Transform lookahead point to vehicle's coordinate frame (rear-axis/CG)
        # We use the vehicle's heading (yaw) to rotate the point
        dx = lookahead_point[0] - x
        dy = lookahead_point[1] - y
        
        # Angle to the lookahead point relative to the vehicle's heading
        # Note: In standard global frame, yaw=0 points along +X axis.
        alpha = math.atan2(dy, dx) - yaw
        
        # Normalize alpha to [-pi, pi]
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
        
        # Distance to the lookahead point
        L_d = math.hypot(dx, dy)
        
        # Pure Pursuit Steering Formula
        # steer = arctan(2 * L * sin(alpha) / L_d)
        # L is the wheelbase of the vehicle
        steer = math.atan2(2.0 * self.vehicle.car_length * math.sin(alpha), L_d)
        
        return steer

    def compute_throttle(self, vx_b, steering_angle):
        """Simple proportional speed controller with curve-speed reduction"""
        # Reduce target speed in sharp turns to prevent understeer/spinning
        curvature_factor = 1.0 - 0.8 * abs(steering_angle) / self.vehicle.max_steer
        current_target_speed = self.target_speed * curvature_factor
        current_target_speed = max(current_target_speed, 0.2) # Minimum speed
        
        # Proportional throttle/brake control
        speed_error = current_target_speed - vx_b
        throttle = speed_error * 0.5  # P-gain for speed

        return throttle

    def get_action(self, state):
        """Compute the normalized Gym action given the vehicle state"""
        x, y, yaw, vx_b, _, _ = state
        
        lookahead_point = self.find_lookahead_point(x, y, vx_b)
        
        steer = self.compute_steering(x, y, yaw, lookahead_point)
        
        throttle = self.compute_throttle(vx_b, steer)
        
        return np.array([steer, throttle], dtype=np.float32)
