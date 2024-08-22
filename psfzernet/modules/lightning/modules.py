import pytorch_lightning as pl
import torch.optim as optim
from .models.unet import UNet
from .models.ddpm import DDPM
from .models.pfgm import PFGM
from torch import nn

class UNetModule(pl.LightningModule):
    def __init__(self, in_channels, out_channels, lr=1e-3):
        super(UNetModule, self).__init__()
        self.model = UNet(in_channels, out_channels)
        self.lr = lr

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x = batch
        y_hat = self.forward(x)
        loss = nn.MSELoss()(y_hat, x)  # Example loss
        self.log('train_loss', loss)
        return loss

    def configure_optimizers(self):
        return optim.Adam(self.model.parameters(), lr=self.lr)

class DDPMModule(pl.LightningModule):
    def __init__(self, model, lr=1e-4):
        super(DDPMModule, self).__init__()
        self.model = DDPM(model)
        self.lr = lr

    def forward(self, x, t):
        return self.model(x, t)

    def training_step(self, batch, batch_idx):
        x, t, noise = batch
        loss = self.model.loss(x, t, noise)
        self.log('train_loss', loss)
        return loss

    def configure_optimizers(self):
        return optim.Adam(self.model.parameters(), lr=self.lr)

class PFGMModule(pl.LightningModule):
    def __init__(self, model, lr=1e-4):
        super(PFGMModule, self).__init__()
        self.model = PFGM(model)
        self.lr = lr

    def forward(self, x, t):
        return self.model(x, t)

    def training_step(self, batch, batch_idx):
        x, t, noise = batch
        loss = self.model.loss(x, t, noise)
        self.log('train_loss', loss)
        return loss

    def configure_optimizers(self):
        return optim.Adam(self.model.parameters(), lr=self.lr)