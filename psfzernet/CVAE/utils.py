import torch
import torch.nn.functional as F

# PSNR calculation function
def PSNR(recon, target):
    mse = F.mse_loss(recon, target)
    psnr = 20 * torch.log10(1.0 / torch.sqrt(mse))  # Assuming inputs are normalized [0, 1]
    return psnr.item()