import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import random
import sys
import os
import numpy as np
import argparse

sys.path.append('../psfzernet')
from psfzernet.utils import list_datasets, PSF_Reader, train_test_validation_split
from psfzernet.modules.pytorch.plot_utils import make_gif, show_images

import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(53)
random.seed(53)
np.random.seed(53)

from psfzernet.utils import list_datasets, PSF_Reader, train_test_validation_split

def parse_args():
    parser = argparse.ArgumentParser(description="Train a diffusion model")
    parser.add_argument('--val_single_batch', type=bool, default=True, help='Compute validation loss on a single batch')
    return parser.parse_args()

def load_data(filename, SNR):
    database = PSF_Reader(filename_psfs=filename, oversampled=False, scale=1)
    X_N, X_noisy_N, Y_N, Y_abs_N = database.preprocess(noise=SNR)
    x_train, x_test, x_val = train_test_validation_split(X_N, train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1, random_state=1)
    return x_train, x_val

def preprocess_data(x_train, x_val, batch_size):
    from psfzernet.modules.pytorch.utils import preprocess_dataset
    train_dataloader, channels, image_size, len_dataloader = preprocess_dataset(x_train, batch_size)
    val_dataloader, _, _, _ = preprocess_dataset(x_val, batch_size)
    return train_dataloader, val_dataloader, channels, image_size

def get_constants(T, schedule):
    from psfzernet.modules.pytorch.utils import get_alph_bet, linear_beta_schedule, cosine_beta_schedule
    return get_alph_bet(T, cosine_beta_schedule if schedule == 'cosine' else linear_beta_schedule)

def initialize_model(image_size, channels):
    from psfzernet.modules.pytorch.models.Diffusion_Unets import Unet
    model = Unet(dim=image_size, init_dim=None, out_dim=None, dim_mults=(1, 2, 4, 8, 16), channels=channels, with_time_emb=True, convnext_mult=2)
    return model.to(DEVICE)

from psfzernet.modules.pytorch.utils import p_sample,q_sample
@torch.no_grad()
def sampling(model, shape, T, constants_dict):
    batch_xt = torch.randn(shape, device=DEVICE)
    batch_t = torch.ones(shape[0]) * T
    batch_t = batch_t.type(torch.int64).to(DEVICE)
    imgs = []
    for t in tqdm(reversed(range(0, T)), desc='sampling loop time step', total=T):
        batch_t -= 1
        predicted_noise = model(batch_xt, batch_t)
        batch_xt = p_sample(constants_dict, batch_xt, predicted_noise, batch_t)
        imgs.append(batch_xt.cpu())
    return imgs 

def denoise_images(model, noisy_images, T, constants_dict):
    model.eval()
    with torch.no_grad():
        denoised_images = sampling(model, noisy_images.shape, T, constants_dict)
    return denoised_images[-1]

from pytorch_msssim import ssim
from torch.nn import functional as F
def combined_loss(predicted, target):
    mse_loss = F.mse_loss(predicted, target)
    ssim_loss = 1 - ssim(predicted, target, data_range=1, size_average=True)
    return 0.5 * mse_loss + 0.5 * ssim_loss

from psfzernet.modules.pytorch.utils import calculate_psnr
def validate_model(model, val_batch, constants_dict, criterion, T):
    val_batch = val_batch.to(DEVICE)
    batch_size_iter = val_batch.shape[0]
    batch_t = torch.randint(0, T, (batch_size_iter,), device=DEVICE).long()
    noise = torch.randn_like(val_batch)
    x_noisy = q_sample(constants_dict, val_batch, batch_t, noise=noise)
    predicted_noise = model(x_noisy, batch_t)
    val_loss = criterion(predicted_noise, noise).item()
    denoised_images = denoise_images(model, x_noisy, T, constants_dict)
    val_psnr = calculate_psnr(val_batch, denoised_images)
    return val_loss, val_psnr

def train_model(model, train_dataloader, val_dataloader, constants_dict, optimizer, initial_learning_rate, T, epochs, val_single_batch):
    optimizer = Adam(model.parameters(), lr=initial_learning_rate)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5, 
                                #   verbose=True
                                  )
    history = {'train_loss': [], 'val_loss': [], 'val_psnr': []}
    criterion = combined_loss

    for epoch in range(epochs):
        model.train()
        train_loss = 0

        loop = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in loop:
            optimizer.zero_grad()
            batch_size_iter = batch.shape[0]
            batch_image = batch.to(DEVICE)
            batch_t = torch.randint(0, T, (batch_size_iter,), device=DEVICE).long()
            noise = torch.randn_like(batch_image)
            x_noisy = q_sample(constants_dict, batch_image, batch_t, noise=noise)
            predicted_noise = model(x_noisy, batch_t)
            loss = criterion(predicted_noise, noise)
            train_loss += loss.item()
            loss.backward()
            optimizer.step()
            loop.set_postfix(loss=loss.item())

        avg_train_loss = train_loss / len(train_dataloader)
        history['train_loss'].append(avg_train_loss)

        model.eval()
        with torch.no_grad():
            if val_single_batch:
                val_batch = next(iter(val_dataloader))
                val_loss, val_psnr = validate_model(model, val_batch, constants_dict, criterion, T)
            else:
                val_loss = 0
                val_psnr = 0
                for val_batch in val_dataloader:
                    batch_val_loss, batch_val_psnr = validate_model(model, val_batch, constants_dict, criterion, T)
                    val_loss += batch_val_loss
                    val_psnr += batch_val_psnr
                val_loss /= len(val_dataloader)
                val_psnr /= len(val_dataloader)

        history['val_loss'].append(val_loss)
        history['val_psnr'].append(val_psnr)

        scheduler.step(val_loss)

        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}, Val PSNR: {val_psnr:.4f}")

    print("Training complete.")
    return history

def save_checkpoint(model, optimizer, history, model_name, filename, batch_size, epochs, T, schedule, initial_learning_rate):
    checkpoint = {
        'model_name' : model_name,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'batch_size' : batch_size,
        'epochs': epochs,
        'train_loss': history['train_loss'],
        'val_loss': history['val_loss'],
        'val_psnr': history['val_psnr'],
        'T': T,
        'schedule': schedule,
        'initial_learning_rate': initial_learning_rate,
    }

    model_path = f'data/DDPM_{model_name}_{filename.replace(".hdf5","")}.pth'
    torch.save(checkpoint, model_path)

from psfzernet.modules.pytorch.plot_utils import plot_learning_rate
def plot_results(history, model_name):
    global_path_plots = '/renoir/sauniere/Desktop/Thesis/Modules/psfzernet/plots/Diffusion/'
    plot_learning_rate(history, logscale=True, savename=global_path_plots+'LR_'+model_name)

if __name__ == "__main__":
    args = parse_args()
    
    filename = "Euclid_v1_N32_P1e5_J6_ChM_W2000nm.hdf5"
    SNR = None
    x_train, x_val = load_data(filename, SNR)
    
    batch_size = 128
    train_dataloader, val_dataloader, channels, image_size = preprocess_data(x_train, x_val, batch_size)
    
    T = 1000
    schedule = 'cosine'
    constants_dict = get_constants(T, schedule)
    
    model = initialize_model(image_size, channels)
    model_name = model.__class__.__name__
    
    initial_learning_rate = 1e-3
    optimizer = Adam(model.parameters(), lr=initial_learning_rate)
    
    epochs = 50
    
    history = train_model(model, train_dataloader, val_dataloader, constants_dict, optimizer, initial_learning_rate, T, epochs, args.val_single_batch)
    
    save_checkpoint(model, optimizer, history, model_name, filename, batch_size, epochs, T, schedule, initial_learning_rate)
    plot_results(history, model_name)