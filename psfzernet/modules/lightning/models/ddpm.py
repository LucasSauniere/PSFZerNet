import torch
import torch.nn as nn

class DDPM(nn.Module):
    def __init__(self, model, timesteps=1000):
        super(DDPM, self).__init__()
        self.model = model
        self.timesteps = timesteps

    def forward(self, x, t):
        return self.model(x, t)

    def loss(self, x, t, noise):
        predicted_noise = self.forward(x, t)
        return nn.MSELoss()(predicted_noise, noise)

        import torch
