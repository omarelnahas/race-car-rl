from dataclasses import dataclass

@dataclass
class GymEnvConfig:
    # Default Car Parameters  
    lr: 0.04866242
    lf: 0.04448988
    m: 0.24200000
    I: 0.00165671
  
    Df: 0.61455780
    Cf: 1.48495800
    Bf: 5.19600518
    Dr: 0.98898878
    Cr: 1.44614978
    Br: 8.49942885
  
    Cm1: 0.97511470
    Cm2: 0.02578073
    Cd0: 0.02477582
    Cd1: 0.03031928
    Cd2: 0.08473512
  
    vx_min: 0.0
    vx_max: 3.2
    vy_min: -2.0
    vy_max: 2.0
    dyaw_min: -4.0
    dyaw_max: 4.0
  
    delta_max: 0.3
    T_max: 1.0
  
    gamma: 1.0

    eps: 0.2

    dt: 0.025
    n_lookahead: 5
    lookahead_step: 10
    vx_noise_std: 0.01
    vy_noise_std: 0.002
    yaw_rate_noise_std: 0.01


def get_gym_env_config(yaml_path):
    import yaml
    with open(yaml_path, 'r') as f:
        config_dict = yaml.safe_load(f)
        return GymEnvConfig(**config_dict)
    
    return GymEnvConfig()
