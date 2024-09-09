
"""
  ___               _            _   _ _ _                 _        
 | _ \___ __ _ _  _(_)_ _ ___ __| | | (_) |__ _ _ __ _ _ _(_)___ ___
 |   / -_) _` | || | | '_/ -_) _` | | | | '_ \ '_/ _` | '_| / -_|_-<
 |_|_\___\__, |\_,_|_|_| \___\__,_| |_|_|_.__/_| \__,_|_| |_\___/__/
            |_|                                                     
"""
import torch
from torch.optim import Adam
from torch import nn
from psfzernet.utils import PSF_Reader, train_test_validation_split
from psfzernet.modules.pytorch.utils import preprocess_dataset, q_sample, calculate_psnr, denoise_images, get_alph_bet, linear_beta_schedule, cosine_beta_schedule

from psfzernet.modules.pytorch.trainers.trainer_v2 import Trainer
from psfzernet.modules.pytorch.data.data_utils import list_datasets,display_datasets

import random
import numpy as np 
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Reproductibility
torch.manual_seed(1)
random.seed(1)
np.random.seed(1)

"""
  ___       _          _              _ _           
 |   \ __ _| |_ __ _  | |___  __ _ __| (_)_ _  __ _ 
 | |) / _` |  _/ _` | | / _ \/ _` / _` | | ' \/ _` |
 |___/\__,_|\__\__,_| |_\___/\__,_\__,_|_|_||_\__, |
                                              |___/ 
"""

# Load data
# display_datasets()
filenames = list_datasets(optics_name="NewtonianTelescope", optics_version="1_3", N_orders="21")
filename = filenames[0].split("/")[-1]
database = PSF_Reader(filename_psfs=filename, oversampled=False, 
                    scale=1
                    # scale = 0.01
                    )
SNR = None
X_N, X_noisy_N, Y_N, Y_abs_N = database.preprocess(noise=SNR)
x_train, x_test, x_val, x_train_noisy, x_test_noisy, x_val_noisy = train_test_validation_split(X_N, X_noisy_N, train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1, random_state=1)


# Dataset parameters
batch_size = 32
train_dataloader, channels, image_size, len_dataloader = preprocess_dataset(x_train, batch_size)
val_dataloader, _, _, _ = preprocess_dataset(x_val, batch_size)
test_dataloader, _, _, _ = preprocess_dataset(x_test, batch_size)


"""
  __  __         _     _                _   _            _      _                     _             
 |  \/  |___  __| |___| |  __ _ _ _  __| | | |_ _ _ __ _(_)_ _ (_)_ _  __ _   ___ ___| |_ _  _ _ __ 
 | |\/| / _ \/ _` / -_) | / _` | ' \/ _` | |  _| '_/ _` | | ' \| | ' \/ _` | (_-</ -_)  _| || | '_ \
 |_|  |_\___/\__,_\___|_| \__,_|_||_\__,_|  \__|_| \__,_|_|_||_|_|_||_\__, | /__/\___|\__|\_,_| .__/
                                                                      |___/                   |_|   
"""

# Model and training setup
T = 1000 ; schedule = 'cosine'
constants_dict = get_alph_bet(T, schedule=
                              cosine_beta_schedule if schedule == 'cosine' else linear_beta_schedule
                              )
from psfzernet.modules.pytorch.models.Diffusion_Unets import Unet
model = Unet(dim=image_size, channels=channels, dim_mults=(1, 2, 4, 8), with_time_emb=True, convnext_mult=4
             ).to(DEVICE)

epochs = 20 ; initial_learning_rate = 1e-4
criterion = nn.SmoothL1Loss()
optimizer = Adam(model.parameters(), lr=initial_learning_rate)
# Initialize and start training
trainer = Trainer(model, train_dataloader, val_dataloader,
                  criterion, optimizer, 
                  DEVICE,val_single_batch=True)
trainer.train(epochs=epochs, T=T, constants_dict=constants_dict)

print("Training complete.")


"""
   ___ _           _             _     _                  _           
  / __| |_  ___ __| |___ __  ___(_)_ _| |_   ___ __ ___ _(_)_ _  __ _ 
 | (__| ' \/ -_) _| / / '_ \/ _ \ | ' \  _| (_-</ _` \ V / | ' \/ _` |
  \___|_||_\___\__|_\_\ .__/\___/_|_||_\__| /__/\__,_|\_/|_|_||_\__, |
                      |_|                                       |___/ 
"""

history = trainer.history
model_name = model.__class__.__name__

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

# # Save the training history
# with open('training_history.json', 'w') as f:
#     json.dump(trainer.history, f)

model_path = f'data/DDPM_{model_name}_{filename.replace(".hdf5","")}.pth'
torch.save(checkpoint, model_path)


"""
  _____         _      _                  _     _      
 |_   _| _ __ _(_)_ _ (_)_ _  __ _   _ __| |___| |_ ___
   | || '_/ _` | | ' \| | ' \/ _` | | '_ \ / _ \  _(_-<
   |_||_| \__,_|_|_||_|_|_||_\__, | | .__/_\___/\__/__/
                             |___/  |_|                
"""

from psfzernet.modules.pytorch.plot_utils import plot_learning_rate
global_path_plots = '/renoir/sauniere/Desktop/Thesis/Modules/psfzernet/plots/Diffusion/'
plot_learning_rate(history, logscale=True, savename=global_path_plots+model_name.replace('.pth',''))