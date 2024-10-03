import h5py 
# import numpy as np
import os

# from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, TensorDataset  # Make sure TensorDataset is imported
from torch.utils.data import random_split

global_path = os.environ.get('GLOBAL_PATH')

# from psfcraft.utils import get_path_data
get_path_data = lambda optics_name,optics_version : os.path.join(global_path,"PSFCraft",optics_name,'v'+optics_version)
get_path_model = lambda optics_name,optics_version : os.path.join(global_path,"PSFZerNet",optics_name,'v'+optics_version)

def filemaker(optics_name="NewtonianTelescope", optics_version="1_3", \
              psf_size="32", num_psfs="1e5", N_orders="21", \
              chromatism="M", wavelength="1000"):
    # Define a dictionary with default parameters
    dict_params = {
        "optics_name": optics_name,
        "optics_version": optics_version,
        "psf_size": psf_size,
        "num_psfs": num_psfs,
        "N_orders": N_orders,
        "chromatism": chromatism,
        "wavelength": wavelength
    }
    # Construct the filename using the updated parameters
    filename = f"{dict_params['optics_name']}_"+\
               f"v{dict_params['optics_version']}_"+\
               f"N{dict_params['psf_size']}_"+\
               f"P{dict_params['num_psfs']}_"+\
               f"J{dict_params['N_orders']}_"+\
               f"Ch{dict_params['chromatism']}_"+\
               f"W{dict_params['wavelength']}nm.hdf5"

    return filename

names = ['Piston','Tilt-X','Tilt-Y',
'Defocus','Astigmatism X','Astigmatism Y',
'Coma X','Coma Y','Trefoil X','Trefoil Y',
'Primary Spherical','Secondary Astigmatism X','Secondary Astigmatism Y','Tetrafoil X','Tetrafoil Y',
'Secondary Coma X','Secondary Coma Y',
'Secondary Trefoil X','Secondary Trefoil Y','Pentafoil X','Pentafoil Y',
'Secondary Spherical','Tertiary Coma X','Tertiary Coma Y','Tertiary Astigmatism X','Tertiary Astigmatism Y',
'Hexafoil X','Hexafoil Y','Quaternary Coma X','Quaternary Coma Y',
'Quaternary Astigmatism X','Quaternary Astigmatism Y','Tertiary Trefoil X','Tertiary Trefoil Y','Heptafoil X','Heptafoil Y']

# with open('../data/names_polynomials.txt') as f:
#     names = f.readlines()
Optical_aberration_names = [x.strip() for x in names]
Optical_aberration_names
Aberrations_abbreviations = [('Vertical','V.'),('Horizontal','H.'),('Oblique','Ob.'),
                         ('Primary','1st'),('Secondary','2nd'),('Tertiary','3rd'),('Quaternary','4th'),
                         ('Astigmatism','Astig.'),('Coma','Coma'),
                         ('Trefoil','Trefoil'),
                        #  ('Spherical','Sph.'),
                         ('Quadrafoil','Quadrafoil')]

Optical_aberration_names_short = []
for name in Optical_aberration_names:
    for old,new in Aberrations_abbreviations:
        name = name.replace(old,new)
    Optical_aberration_names_short.append(name)
        
class PSF_Reader:
    def __init__(self, optics_name = "NewtonianTelescope" , optics_version = "1_3" ,
                       psf_size = 32 , num_psfs = "1e5" , N_orders = "6" , 
                       chromatism = "ChM" , wavelength = "1000",
                       oversampled=False, scale=1
                       ):

        self.optics_name = optics_name ; self.optics_version = optics_version
        self.psf_size = psf_size ; self.num_psfs = num_psfs ; self.N_orders = N_orders
        self.chromatism = chromatism ; self.wavelength = wavelength
        
        filename_psfs = filemaker(optics_name=optics_name, optics_version=optics_version, psf_size=psf_size, num_psfs=num_psfs, N_orders=N_orders, chromatism=chromatism, wavelength=wavelength)
        self.filename_psfs = filename_psfs

        self.oversampled = oversampled ; self.scale = scale
        self.min_J = 1
        
        # Check if such a file exists 
        self.filepath = os.path.join(get_path_data(self.optics_name, self.optics_version), filename_psfs)
        if not os.path.isfile(self.filepath):
            raise FileNotFoundError(f"File not found: {self.filepath}")
        else :
            pass
        self.load_metadata()

        self.N_orders = self.max_J - self.min_J

    def load_metadata(self):
        """
        Loads metadata from the file.
        """
        # self.min_J = 1
        with h5py.File(self.filepath, 'r') as file:
            metadata_group = file['METADATA']
            for key in metadata_group.keys():
                setattr(self, key, metadata_group[key][()])
            if self.chromatism == 'poly':
                self.sampling_wl = metadata_group['sampling_wl'][()]
            else:
                self.source = metadata_group['wavelength'][()]

    def get_psfs_weights(self):
        print('Retrieving the psfs and weights.')
        file = h5py.File(self.filepath, 'r')
        step = int(1/self.scale) # To extract only a part of the database respecting the scale.
        if self.oversampled : 
            psfs_dataset,weights_dataset = file['DATA']['all_psfs_oversamp'][()],file['DATA']['all_weights'][()]
        else : 
            psfs_dataset,weights_dataset = file['DATA']['all_psfs'][()],file['DATA']['all_weights'][()]
        psfs = psfs_dataset[::step]
        weights = weights_dataset[::step]

        if file.__bool__():
            file.close()
        return psfs,weights

    def normalize_psfs(self,psfs):
        return (psfs - psfs.min()) / (psfs.max() - psfs.min())

    def normalize_coefficients(self,coefficients):
        return coefficients/coefficients.max()

    def add_noise(self, psfs, noise_level=0.1):
        """
        Adds Gaussian noise to the PSFs.
        
        psfs: Input PSFs (clean).
        noise_level: Standard deviation of the Gaussian noise to be added.
        
        Returns:
        Noisy PSFs.
        """
        # Ensure psfs is a tensor
        if not isinstance(psfs, torch.Tensor):
            psfs = torch.tensor(psfs, dtype=torch.float32)
        noise = torch.randn_like(psfs) * noise_level
        noisy_psfs = psfs + noise
        return noisy_psfs.clamp(0, 1)  # Ensure values remain within [0, 1] after adding noise

    def preprocess(self):
        """
        Takes as input the psfs and weights and returns the normalized datasets.
        """
        psfs_dataset , weights_dataset = self.get_psfs_weights()
        psfs_dataset = psfs_dataset.reshape((-1, 1, 32, 32))  # Ensure PSFs are 32x32 and shaped (N, 1, 32, 32)
        weights_dataset = weights_dataset[:,1:] # Remove the 0 value for all piston.

        # Normalize PSFs and weights 
        psfs_dataset = self.normalize_psfs(psfs_dataset)
        weights_dataset = self.normalize_coefficients(weights_dataset)
        print("Data retrieved and normalized.\n")

        return psfs_dataset , weights_dataset


    def get_datasets(self,test_size=0.1,add_noisy=False, noise_level=0.1):
        
        psfs_dataset , weights_dataset = self.preprocess()        

        # Split the data into train and test sets
        psfs_train, psfs_test = random_split(psfs_dataset,lengths=[1-test_size,test_size])
        weights_train, weights_test = random_split(weights_dataset,lengths=[1-test_size,test_size])

        # Convert to PyTorch tensors
        psfs_train_tensor = torch.tensor(psfs_train.dataset, dtype=torch.float32)
        psfs_test_tensor = torch.tensor(psfs_test.dataset, dtype=torch.float32)
        weights_train_tensor = torch.tensor(weights_train.dataset, dtype=torch.float32)
        weights_test_tensor = torch.tensor(weights_test.dataset, dtype=torch.float32)
        
        if add_noisy : 
            psfs_noisy_train = self.add_noise(psfs_train.dataset, noise_level) ; psfs_noisy_test = self.add_noise(psfs_test.dataset, noise_level)
            psfs_noisy_train_tensor = torch.tensor(psfs_noisy_train, dtype=torch.float32)
            psfs_noisy_test_tensor = torch.tensor(psfs_noisy_test, dtype=torch.float32)

            train_dataset = TensorDataset(psfs_train_tensor, psfs_noisy_train, weights_train_tensor)
            test_dataset = TensorDataset(psfs_test_tensor, psfs_noisy_train, weights_test_tensor)

        else : 
            # Create TensorDatasets
            train_dataset = TensorDataset(psfs_train_tensor, weights_train_tensor)
            test_dataset = TensorDataset(psfs_test_tensor, weights_test_tensor)
            
        return train_dataset,test_dataset


    # def get_datasets(self,test_size=0.2):
        
    #     psfs_dataset , weights_dataset = self.preprocess()

    #     # Split the data into train and test sets
    #     psfs_train, psfs_test, weights_train, weights_test = train_test_split(
    #         psfs_dataset, weights_dataset, test_size=test_size, random_state=42
    #     )
        
    #     # Convert to PyTorch tensors
    #     psfs_train = torch.tensor(psfs_train, dtype=torch.float32)
    #     psfs_test = torch.tensor(psfs_test, dtype=torch.float32)
    #     weights_train = torch.tensor(weights_train, dtype=torch.float32)
    #     weights_test = torch.tensor(weights_test, dtype=torch.float32)
        
    #     # Create TensorDatasets
    #     train_dataset = TensorDataset(psfs_train, weights_train)
    #     test_dataset = TensorDataset(psfs_test, weights_test)

    #     return train_dataset,test_dataset

    def get_dataloaders(self,test_size=0.1, batch_size=64,add_noisy=False, noise_level=0.1):
        train_dataset, test_dataset = self.get_datasets(test_size,add_noisy=add_noisy, noise_level=noise_level)
        # Create DataLoaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, test_loader

# import inspect
# # Get the signature of the __init__ method
# psf_reader_init = inspect.signature(PSF_Reader.__init__)
# total_defaults = ""
# list_params = []
# for param_name, param in psf_reader_init.parameters.items():
#     if param.default is not param.empty:  # Check if the parameter has a default value
#         total_defaults += f"{param_name}: {param.default}, "
#         list_params.append(param.default)



import torch.nn as nn

class CustomAELoss(nn.Module):
    """
    Custom loss function for Autoencoders.
    
    Can include reconstruction loss (MSE by default), with an optional additional loss (e.g., regularization).
    
    Args:
    - lambda_reg: A weight for the additional penalty term.
    - penalty_function: A callable for any additional loss (e.g., L1 regularization).
    """
    
    def __init__(self, weights={'reconstruction': 1.0, 'classifica': 1.0, 'kl_divergence': 1.0}):
        super(CustomAELoss, self).__init__()
        self.lambda_reg = lambda_reg
        self.penalty_function = penalty_function  # Custom penalty (if needed)
        self.mse_loss = nn.MSELoss()  # Default reconstruction loss

    def forward(self, reconstructed, original, **kwargs):
        """
        Forward pass to compute the loss.
        
        Args:
        - reconstructed: The output from the decoder (reconstructed images).
        - original: The original input images.
        - **kwargs: Additional inputs if needed (e.g., latent space).
        
        Returns:
        - loss: Total loss combining reconstruction loss and any optional penalty term.
        """
        
        # Compute the reconstruction loss (MSE by default)
        reconstruction_loss = self.mse_loss(reconstructed, original)
        
        # If an additional penalty function is provided, compute the penalty loss
        if self.penalty_function is not None:
            penalty_loss = self.penalty_function(**kwargs)  # Call the custom penalty function
            total_loss = reconstruction_loss + self.lambda_reg * penalty_loss
        else:
            total_loss = reconstruction_loss  # No additional penalty
            
        return total_loss

class CustomCVAELoss(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0, gamma=1.0):
        """
        Initialize the CustomCVAELoss class with weights for each loss component.
        Computes the total loss as a weighted sum of reconstruction loss, regression loss, and KL divergence.
        
        Args:
        alpha: weight for the reconstruction loss
        beta: weight for the regression loss (Zernike coefficient prediction)
        gamma: weight for the KL divergence loss

        Returns:
        total_loss and each individual loss separately.
        """
        super(CustomCVAELoss, self).__init__()
        
        self.alpha = alpha  # Weight for reconstruction loss
        self.beta = beta    # Weight for regression loss
        self.gamma = gamma  # Weight for KL divergence loss
        
        # Define the MSE Loss function for reconstruction and regression
        self.reconstruction_loss_fn = nn.MSELoss()
        self.regression_loss_fn = nn.MSELoss()

    def kl_divergence(self, mu, logvar):
        """
        Compute the KL divergence loss: KL(q(z|x) || p(z))
        KL divergence between the encoded latent distribution q(z|x) and the prior distribution p(z).
        p(z) is assumed to be a standard normal distribution.
        
        Args:
        mu: Mean of the encoded latent distribution.
        logvar: Log variance (log(sigma^2)) of the encoded latent distribution.
        
        Returns:
        kl_loss: KL divergence loss.
        """
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return kl_loss

    def forward(self, reconstructed_img, target_img, predicted_coeffs, target_coeffs, mu, logvar):
        """
        Args : 
        reconstructed_img: The output image from the decoder.
        target_img: The ground truth clean image.
        predicted_coeffs: Predicted Zernike coefficients (from the regression head).
        target_coeffs: Ground truth Zernike coefficients.
        mu: Mean of the latent variable (from the encoder).
        logvar: Log variance of the latent variable (from the encoder).
        """
        
        recon_loss = self.reconstruction_loss_fn(reconstructed_img, target_img)
        regress_loss = self.regression_loss_fn(predicted_coeffs, target_coeffs)
        kl_loss = self.kl_divergence(mu, logvar)
        
        total_loss = (self.alpha * recon_loss) + (self.beta * regress_loss) + (self.gamma * kl_loss)
        
        return total_loss, recon_loss, regress_loss, kl_loss