
"""
   ___ _                 _      __ _      _ _   _          
  / __| |__ _ ______  __| |___ / _(_)_ _ (_) |_(_)___ _ _  
 | (__| / _` (_-<_-< / _` / -_)  _| | ' \| |  _| / _ \ ' \ 
  \___|_\__,_/__/__/ \__,_\___|_| |_|_||_|_|\__|_\___/_||_|
                                                           
"""

import torch
from math import pi
from torch import Tensor
from torch.special import expm1
from typing import Tuple

class BetaSchedule:
    def __init__(self, timesteps: int):
        self.timesteps = timesteps

    def get_schedule(self) -> Tensor:
        raise NotImplementedError("Subclasses should implement this method.")

class LinearBetaSchedule(BetaSchedule):
    def __init__(self, timesteps: int):
        super().__init__(timesteps)
        self.scale = 1000 / timesteps

    def get_schedule(self) -> Tensor:
        beta_start, beta_end = self.scale * 0.0001, self.scale * 0.02
        return torch.linspace(beta_start, beta_end, self.timesteps, dtype=torch.float64)

class CosineBetaSchedule(BetaSchedule):
    def __init__(self, timesteps: int, s: float = 0.008):
        super().__init__(timesteps)
        self.s = s

    def get_schedule(self) -> Tensor:
        t = torch.linspace(0, 1, self.timesteps + 1, dtype=torch.float64)
        alphas_cumprod = (torch.cos((t + self.s) / (1 + self.s) * pi * 0.5) ** 2) / (torch.cos(self.s / (1 + self.s) * pi * 0.5) ** 2)
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clamp(betas, 0, 0.999)

class SigmoidBetaSchedule(BetaSchedule):
    def __init__(self, timesteps: int, start: int = -3, end: int = 3, tau: int = 1, clamp_min: float = 0):
        super().__init__(timesteps)
        self.start = start
        self.end = end
        self.tau = tau
        self.clamp_min = clamp_min

    def get_schedule(self) -> Tensor:
        t = torch.linspace(0, 1, self.timesteps + 1, dtype=torch.float64)
        v_start, v_end = torch.sigmoid(torch.tensor(self.start / self.tau)), torch.sigmoid(torch.tensor(self.end / self.tau))
        alphas_cumprod = (-torch.sigmoid((t * (self.end - self.start) + self.start) / self.tau) + v_end) / (v_end - v_start)
        alphas_cumprod /= alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clamp(betas, self.clamp_min, 0.999)

def build_beta_schedule(timesteps: int, kind: str, **kwargs) -> BetaSchedule:
    schedules = {
        'linear': LinearBetaSchedule,
        'cosine': CosineBetaSchedule,
        'sigmoid': SigmoidBetaSchedule
    }
    if kind in schedules:
        return schedules[kind](timesteps, **kwargs).get_schedule()
    else:
        raise ValueError(f'Unknown beta schedule: {kind}')

# Example usage in training:
# beta_schedule = build_beta_schedule(1000, 'cosine', s=0.008)