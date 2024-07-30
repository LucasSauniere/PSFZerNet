
############################################################################################################################
###################################################  LIBRARIES IMPORT  #####################################################
############################################################################################################################

import matplotlib.pyplot as plt ; from tqdm.auto import tqdm ; import random ; import sys ; import os ; import numpy as np

sys.path.append('../psfzernet')
from psfzernet.utils import list_datasets , PSF_Reader , train_test_validation_split  
from psfzernet.modules.pytorch.plot_utils import make_gif,show_images

import torch
from torch import nn ; from torch.optim import Adam ; DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(53) ; random.seed(53) ; np.random.seed(53)

############################################################################################################################
#####################################################  DATA IMPORT  ########################################################
############################################################################################################################

from psfzernet.utils import list_datasets , PSF_Reader , train_test_validation_split  

filename = "Euclid_v1_N32_P1e5_J6_ChM_W2000nm.hdf5"
SNR = None
database = PSF_Reader(filename_psfs=filename, oversampled = False, 
                    #   scale = 0.01,
                      scale = 1
                      )
X_N, X_noisy_N, Y_N, Y_abs_N = database.preprocess(noise=SNR)
x_train, x_test, x_val = train_test_validation_split(X_N,\
                                                train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1,random_state=1)

# Dataset parameters
batch_size = 64
from psfzernet.modules.pytorch.utils import preprocess_dataset
train_dataloader, channels, image_size, len_dataloader = preprocess_dataset(x_train, batch_size)
val_dataloader, _ , _ , _ = preprocess_dataset(x_val, batch_size)

############################################################################################################################
#####################################################  INITIAL PARAMETERS  ########################################################
############################################################################################################################

# Constants and model parameters
T = 1000  # Number of diffusion steps
from psfzernet.modules.pytorch.utils import get_alph_bet,linear_beta_schedule,cosine_beta_schedule,q_sample
# schedule = 'linear'
schedule = 'cosine'
constants_dict = get_alph_bet(T, schedule=
                            #   linear_beta_schedule
                              cosine_beta_schedule if schedule == 'cosine' else linear_beta_schedule
                              )
batch_t = torch.arange(batch_size)*(T//batch_size)  # get a range of timesteps from 0 to T
# print(f"timesteps: {batch_t}")
batch_image = next(iter(train_dataloader))
noisy_batch_cosine = q_sample(constants_dict, batch_image, batch_t, noise=None)

############################################################################################################################
#####################################################  MODEL SELECTION  ########################################################
############################################################################################################################

# Model and training setup
from psfzernet.modules.pytorch.models.Unet_fidle import Unet,NestedUnet,MultiScaleAttentionUNet,MSUNet
# from psfzernet.modules.pytorch.models.UnetPP_GPT import UnetPlusPlus as Unet
# model = Unet(dim=image_size, init_dim=None, out_dim=None, dim_mults=(1, 2, 4), channels=channels, with_time_emb=True, convnext_mult=2)
model = Unet(dim=image_size, init_dim=None, out_dim=None, dim_mults=(1, 2, 4, 8, 16), channels=channels, with_time_emb=True, convnext_mult=2)
# model = NestedUnet(dim=image_size, init_dim=None, out_dim=None, dim_mults=(1, 2, 4), channels=channels, with_time_emb=True, convnext_mult=2)
# model = MultiScaleAttentionUNet(dim=image_size, init_dim=None, out_dim=None, dim_mults=(1, 2, 4), channels=channels, with_time_emb=True, convnext_mult=2)
# model = MSUNet(img_ch=1, output_ch=1, time_dim=T)

# from psfzernet.modules.pytorch.models.Nested_Unet import NestedUNetForDiffusion as Unet
# model = Unet(dim=image_size, init_dim=None, out_dim=None, dim_mults=(1, 2, 4), channels=channels, with_time_emb=True)

# model = nn.DataParallel(model) #Made the model 3 times slower while running on three GPUS (o_o)
model = model.to(DEVICE)
model_name = model.__class__.__name__

############################################################################################################################
#####################################################  MODEL TRAIN  ########################################################
############################################################################################################################


from psfzernet.modules.pytorch.utils import p_sample,q_sample
@torch.no_grad()
def sampling(model, shape, T, constants_dict):
    # start from pure noise (for each example in the batch)
    batch_xt = torch.randn(shape, device=DEVICE)
    
    batch_t = torch.ones(shape[0]) * T  # create a vector with batch-size time the timestep
    batch_t = batch_t.type(torch.int64).to(DEVICE)
    
    imgs = []

    for t in tqdm(reversed(range(0, T)), desc='sampling loop time step', total=T):
        batch_t -= 1
        predicted_noise = model(batch_xt, batch_t)
        
        batch_xt = p_sample(constants_dict, batch_xt, predicted_noise, batch_t)
        imgs.append(batch_xt.cpu())
        
    return imgs 

def denoise_images(model, noisy_images, T, constants_dict):
    model.eval()  # Set the model to evaluation mode
    with torch.no_grad():
        denoised_images = sampling(model, noisy_images.shape, T, constants_dict)
    return denoised_images[-1]  # Return the final denoised images

# criterion = nn.SmoothL1Loss()
from pytorch_msssim import ssim ; from torch.nn import functional as F
def combined_loss(predicted, target):
    mse_loss = F.mse_loss(predicted, target)
    ssim_loss = 1 - ssim(predicted, target, data_range=1, size_average=True)
    return 0.5 * mse_loss + 0.5 * ssim_loss
criterion = combined_loss

initial_learning_rate = 1e-4
optimizer = Adam(model.parameters(), lr=initial_learning_rate)
from torch.optim.lr_scheduler import ReduceLROnPlateau
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5, verbose=True)

from pytorch_lightning.callbacks import EarlyStopping

# early_stop_callback = EarlyStopping(
#    monitor='val_loss',
#    min_delta=0.00,
#    patience=10,
#    verbose=False,
#    mode='min'
# )


from psfzernet.modules.pytorch.utils import calculate_psnr

# Add a dictionary to store the loss and PSNR for each epoch
history = {'train_loss': [], 'val_loss': [], 'val_psnr': []}
epochs = 50
for epoch in range(epochs):
    model.train()
    train_loss = 0
    val_loss = 0
    val_psnr = 0
    
    # Training loop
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

    # Calculate average training loss
    avg_train_loss = train_loss / len(train_dataloader)
    history['train_loss'].append(avg_train_loss)

    # Validation
    model.eval()
    with torch.no_grad():
        for val_batch in val_dataloader:
            val_batch = val_batch.to(DEVICE)
            batch_size_iter = val_batch.shape[0]
            batch_t = torch.randint(0, T, (batch_size_iter,), device=DEVICE).long()
            
            noise = torch.randn_like(val_batch)
            x_noisy = q_sample(constants_dict, val_batch, batch_t, noise=noise)
            predicted_noise = model(x_noisy, batch_t)
            
            # Calculate validation loss
            val_loss += criterion(predicted_noise, noise).item()
            
            # Calculate PSNR
            denoised_images = denoise_images(model, x_noisy, T, constants_dict)
            val_psnr += calculate_psnr(val_batch, denoised_images)

    avg_val_loss = val_loss / len(val_dataloader)
    avg_val_psnr = val_psnr / len(val_dataloader)
    history['val_loss'].append(avg_val_loss)
    history['val_psnr'].append(avg_val_psnr)

    # Learning rate scheduling
    scheduler.step(avg_val_loss)

    print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Val PSNR: {avg_val_psnr:.4f}")

print("Training complete.")

checkpoint = {
    'model_name' : model_name ,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'batch_size' : batch_size,
    'epochs': epochs,
    'train_loss': history['train_loss'],
    'val_loss': history['val_loss'],
    # 'train_psnr': history['train_psnr'],
    'val_psnr': history['val_psnr'],
    'T': T,
    'schedule': schedule,
    'initial_learning_rate': initial_learning_rate,
}

model_path = f'data/DDPM_{model_name}_{filename.replace(".hdf5","")}.pth'

torch.save(checkpoint, model_path)

from psfzernet.modules.pytorch.plot_utils import plot_learning_rate
# Plot the results
global_path_plots = '/renoir/sauniere/Desktop/Thesis/Modules/psfzernet/plots/Diffusion/'
plot_learning_rate(history, logscale=True, savename=global_path_plots+'LR_'+model_name)