import os
import sys
import argparse
import torch
from torch import nn
from tensordict.nn import TensorDictModule
from tensordict.nn.distributions import NormalParamExtractor
from torchrl.modules import ProbabilisticActor, TanhNormal

local_path = os.path.abspath(os.path.dirname(__file__))
sys.path.append(os.path.join(local_path, '..'))
from config.gym_env_config import get_gym_env_config
from envs.car_racing_env import CarRacingPacejkaEnv


class ActorInferenceModule(nn.Module):
    """
    Self-contained TorchScript-exportable module.
    Bakes obs normalisation and deterministic TanhNormal mean into one forward pass.
    Input:  raw state tensor [batch, obs_dim]  (float32)
    Output: action tensor    [batch, action_dim] in [-1, 1] (float32)
    """

    def __init__(self, net: nn.Sequential, loc: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.net = net
        self.register_buffer('loc', loc)
        self.register_buffer('scale', scale)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs_norm = obs * self.scale + self.loc
        raw = self.net(obs_norm)                 # [batch, 2 * action_dim]
        mean = raw[..., :raw.shape[-1] // 2]     # first half = loc (NormalParamExtractor convention)
        return torch.tanh(mean)                  # deterministic TanhNormal mean for bounds [-1, 1]


def build_actor_net(num_cells: int, action_dim: int, device: torch.device) -> nn.Sequential:
    return nn.Sequential(
        nn.LazyLinear(num_cells, device=device),
        nn.Tanh(),
        nn.LazyLinear(num_cells, device=device),
        nn.Tanh(),
        nn.LazyLinear(num_cells, device=device),
        nn.Tanh(),
        nn.LazyLinear(2 * action_dim, device=device),
        NormalParamExtractor(),
    )


def export(checkpoint_path: str, output_path: str) -> None:
    device = torch.device('cpu')
    num_cells = 256

    gym_env_config = get_gym_env_config(
        os.path.join(local_path, '..', 'config', 'gym_env_config.yaml')
    )
    env = CarRacingPacejkaEnv(
        config=gym_env_config,
        track_yaml=os.path.join(local_path, '..', 'tracks', 'FREIBURG_FULL_TRACK.yaml'),
    )
    action_dim = env.action_space.shape[-1]

    actor_net = build_actor_net(num_cells, action_dim, device)
    policy_module = TensorDictModule(
        actor_net, in_keys=['observation'], out_keys=['loc', 'scale']
    )
    policy_module_actor = ProbabilisticActor(
        module=policy_module,
        in_keys=['loc', 'scale'],
        distribution_class=TanhNormal,
        distribution_kwargs={'low': env.action_space.low, 'high': env.action_space.high},
        return_log_prob=False,
    )

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    obs_dim = ckpt['norm_transform_state_dict']['loc'].shape[0]

    # Trigger LazyLinear shape inference before loading weights
    with torch.no_grad():
        actor_net(torch.zeros(1, obs_dim))

    policy_module_actor.load_state_dict(ckpt['actor_state_dict'])
    policy_module_actor.eval()

    norm_loc   = ckpt['norm_transform_state_dict']['loc']
    norm_scale = ckpt['norm_transform_state_dict']['scale']

    # actor_net is already the nn.Sequential with loaded weights.
    # Drop the last layer (NormalParamExtractor) — the wrapper splits the output manually.
    net_no_extractor = nn.Sequential(*list(actor_net.children())[:-1])

    wrapper = ActorInferenceModule(net_no_extractor, norm_loc, norm_scale)
    wrapper.eval()

    with torch.no_grad():
        traced = torch.jit.trace(wrapper, torch.zeros(1, obs_dim))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    traced.save(output_path)
    print(f'Saved TorchScript model → {output_path}')
    print(f'  Input  shape : [batch, {obs_dim}]    (float32, raw vehicle state)')
    print(f'  Output shape : [batch, {action_dim}]     (float32, [steer, throttle] in [-1, 1])')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True, help='Path to .pth training checkpoint')
    parser.add_argument(
        '--output',
        default=os.path.join(local_path, 'models', 'actor_inference.pt'),
        help='Path for the exported TorchScript .pt file',
    )
    args = parser.parse_args()
    export(args.checkpoint, args.output)
