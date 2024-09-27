import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from psfzernet.DC_ZerNet.utils import PSF_Reader

# Define the device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

optics_name = "NewtonianTelescope" ; psf_size = 32 ; num_psfs = "1e5" ; N_orders = "28" ; chromatism = "M"
for num_branches in range(1,8):
    optics_version = "1_"+str(num_branches)
    for noise_intensity in [0.05]:
    # for noise_intensity in [0.1,0.2]:
    # for wavelength in range(200,1200,200)[::-1]:
        # print(wavelength)
        # noise_intensity = 0.2
        wavelength = 1000
        wavelength = str(wavelength)
        psf_reader = PSF_Reader(optics_name, optics_version, psf_size, num_psfs, N_orders, chromatism, wavelength, oversampled= False, scale= 1)
        print(psf_reader.filename_psfs)
        
        batch_size = 128 ; test_size = 0.1 
        # train_dataset, test_dataset = psf_reader.get_datasets(test_size=test_size)
        train_loader, test_loader = psf_reader.get_dataloaders(test_size=test_size, batch_size=batch_size,\
                                                               add_noisy=True, noise_level=noise_intensity)

        from psfzernet.DC_ZerNet.models import DCAE_Model
        model = DCAE_Model(num_classes=psf_reader.N_orders)

        # Define optimizer
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        num_epochs = 30
        model = model.to(device)

        from psfzernet.DC_ZerNet.trainer import Trainer_DCAE
        trainer = Trainer_DCAE(model=model, optimizer=optimizer, train_loader=train_loader)
        trainer.fit(num_epochs)

        print("Training completed!")

        from psfzernet.DC_ZerNet.plot_utils import plot_metrics,Predictions
        plot_metrics(trainer.history_dict,noise_intensity,PLOTS_PATH = "/share/users/sauniere/DC_ZerNet/Plots/",FILENAME_PSFS=psf_reader.filename_psfs)
        pred = Predictions(model, device, test_loader, noise_intensity, PLOTS_PATH = "/share/users/sauniere/DC_ZerNet/Plots/",FILENAME_PSFS=psf_reader.filename_psfs)
        pred.plot_all()

    #     break
    break