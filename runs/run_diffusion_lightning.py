import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import pytorch_lightning as pl
from torch.cuda.amp import autocast
from pytorch_lightning.loggers import TensorBoardLogger

import sys
sys.path.append('../psfzernet')
from psfzernet.modules.pytorch.utils import p_sample, q_sample, calculate_psnr

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

############################################################################################################################
#####################################################  MODEL SELECTION  ########################################################
############################################################################################################################

# Model and training setup
from psfzernet.modules.pytorch.models.Unet_fidle import Unet,NestedUnet,MultiScaleAttentionUNet,MSUNet
# # from psfzernet.modules.pytorch.models.UnetPP_GPT import UnetPlusPlus as Unet
# # model = Unet(dim=image_size, init_dim=None, out_dim=None, dim_mults=(1, 2, 4), channels=channels, with_time_emb=True, convnext_mult=2)
# model = Unet(dim=image_size, init_dim=None, out_dim=None, dim_mults=(1, 2, 4, 8, 16), channels=channels, with_time_emb=True, convnext_mult=2)
# # model = NestedUnet(dim=image_size, init_dim=None, out_dim=None, dim_mults=(1, 2, 4), channels=channels, with_time_emb=True, convnext_mult=2)
# # model = MultiScaleAttentionUNet(dim=image_size, init_dim=None, out_dim=None, dim_mults=(1, 2, 4), channels=channels, with_time_emb=True, convnext_mult=2)
# # model = MSUNet(img_ch=1, output_ch=1, time_dim=T)

# # from psfzernet.modules.pytorch.models.Nested_Unet import NestedUNetForDiffusion as Unet
# # model = Unet(dim=image_size, init_dim=None, out_dim=None, dim_mults=(1, 2, 4), channels=channels, with_time_emb=True)

# # # model = nn.DataParallel(model) #Made the model 3 times slower while running on three GPUS (o_o)
# # model = model.to(DEVICE)
# # model_name = model.__class__.__name__

# PyTorch Lightning module
class DiffusionModel(pl.LightningModule):
    def __init__(self, image_size, channels, T, constants_dict, initial_learning_rate, accumulation_steps=2, single_batch_psnr=False):
        super(DiffusionModel, self).__init__()
        self.automatic_optimization = False  # Add this line
        self.model = Unet(dim=image_size, init_dim=None, out_dim=None, dim_mults=(1, 2, 4), channels=channels, with_time_emb=True, convnext_mult=2)
        self.criterion = nn.SmoothL1Loss()
        self.initial_learning_rate = initial_learning_rate
        self.T = T
        self.constants_dict = constants_dict
        self.val_noisy_images = []
        self.val_batches = []
        self.accumulation_steps = accumulation_steps
        self.single_batch_psnr = single_batch_psnr

    def forward(self, x_noisy, batch_t):
        return self.model(x_noisy, batch_t)

    def training_step(self, batch, batch_idx):
        optimizer = self.optimizers()
        
        batch_size_iter = batch.shape[0]
        batch_image = batch
        batch_t = torch.randint(0, self.T, (batch_size_iter,), device=self.device).long()
        noise = torch.randn_like(batch_image)
        x_noisy = q_sample(self.constants_dict, batch_image, batch_t, noise=noise)
        
        predicted_noise = self(x_noisy, batch_t)
        loss = self.criterion(noise, predicted_noise) / self.accumulation_steps
        
        self.manual_backward(loss)
        
        if (batch_idx + 1) % self.accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
        
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        batch_size_iter = batch.shape[0]
        val_batch = batch
        batch_t = torch.randint(0, self.T, (batch_size_iter,), device=self.device).long()
        noise = torch.randn_like(val_batch)
        x_noisy = q_sample(self.constants_dict, val_batch, batch_t, noise=noise)
        
        with autocast():
            predicted_noise = self(x_noisy, batch_t)
            val_loss = self.criterion(noise, predicted_noise)
        
        self.log('val_loss', val_loss, on_epoch=True, prog_bar=True, sync_dist=True)
        
        # Save noisy images and original batches for PSNR calculation
        self.val_noisy_images.append(x_noisy)
        self.val_batches.append(val_batch)
        
        if self.single_batch_psnr:
            # Compute PSNR for this batch
            denoised_images = self.denoise_images(x_noisy)
            val_psnr = calculate_psnr(val_batch, denoised_images)
            self.log('val_psnr', val_psnr, on_epoch=True, prog_bar=True, sync_dist=True)
        
        return val_loss

    def on_validation_epoch_end(self):
        if not self.single_batch_psnr:
            # Concatenate all noisy images and original batches
            noisy_images = torch.cat(self.val_noisy_images, dim=0)
            val_batches = torch.cat(self.val_batches, dim=0)
            
            # Clear the lists for the next epoch
            self.val_noisy_images = []
            self.val_batches = []
            
            # Denoise images and calculate PSNR
            denoised_images = self.denoise_images(noisy_images)
            val_psnr = calculate_psnr(val_batches, denoised_images)
            self.log('val_psnr', val_psnr, on_epoch=True, prog_bar=True, sync_dist=True)

    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=self.initial_learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }

    @torch.no_grad()
    def denoise_images(self, noisy_images):
        self.eval()  # Set the model to evaluation mode
        with torch.no_grad():
            denoised_images = self.sampling(noisy_images.shape)
        return denoised_images[-1]

    def sampling(self, shape):
        batch_xt = torch.randn(shape, device=self.device)
        batch_t = torch.ones(shape[0], device=self.device) * self.T
        batch_t = batch_t.type(torch.int64)
        imgs = []

        for t in tqdm(reversed(range(0, self.T)), desc='sampling loop time step', total=self.T):
            batch_t -= 1
            predicted_noise = self(batch_xt, batch_t)
            batch_xt = p_sample(self.constants_dict, batch_xt, predicted_noise, batch_t)
            imgs.append(batch_xt.cpu())
        
        return imgs

def main():
    parser = argparse.ArgumentParser(description='Diffusion Model Training')
    parser.add_argument('--image_size', type=int, default=64, help='Size of the input image')
    parser.add_argument('--channels', type=int, default=3, help='Number of image channels')
    parser.add_argument('--T', type=int, default=1000, help='Number of timesteps in diffusion process')
    parser.add_argument('--initial_learning_rate', type=float, default=0.001, help='Initial learning rate')
    parser.add_argument('--accumulation_steps', type=int, default=2, help='Gradient accumulation steps')
    parser.add_argument('--single_batch_psnr', action='store_true', help='Compute PSNR for validation on a single batch')
    
    args = parser.parse_args()
    
    constants_dict = {}  # Define this according to your needs

    model = DiffusionModel(
        image_size=args.image_size,
        channels=args.channels,
        T=args.T,
        constants_dict=constants_dict,
        initial_learning_rate=args.initial_learning_rate,
        accumulation_steps=args.accumulation_steps,
        single_batch_psnr=args.single_batch_psnr
    )

    trainer = pl.Trainer()
    trainer.fit(model)

if __name__ == '__main__':
    main()
