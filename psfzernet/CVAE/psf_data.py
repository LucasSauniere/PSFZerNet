

import h5py 
import numpy as np

from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, TensorDataset  # Make sure TensorDataset is imported

# Normalize PSFs to [0, 1]
def normalize_psfs(psfs):
    return (psfs - psfs.min()) / (psfs.max() - psfs.min())

def normalize_coefficients(coefficients):
    return coefficients/coefficients.max()

# Function to load data and split it into training and testing sets
def load_psf_data(filepath, scale=1.0, oversampled=False, test_size=0.1, batch_size=64):
    # Open HDF5 file
    file = h5py.File(filepath, 'r')
    
    # Extract step based on scale
    step = int(1 / scale)
    
    # Load the PSF data and weights
    if oversampled:
        psfs_dataset = file['DATA']['all_psfs_oversamp'][()]
        weights_dataset = file['DATA']['all_weights'][()]
    else:
        psfs_dataset = file['DATA']['all_psfs'][()]
        weights_dataset = file['DATA']['all_weights'][()]
    
    # Close the HDF5 file
    file.close()
    
    # Reshape PSFs if necessary (assumes 32x32 PSF images)
    psfs_dataset = psfs_dataset[:, ::step, ::step]  # Scaling down the PSF images if necessary
    psfs_dataset = psfs_dataset.reshape((-1, 1, 32, 32))  # Ensure PSFs are 32x32 and shaped (N, 1, 32, 32)
    weights_dataset = weights_dataset[:,1:] # Remove the 0 value for all piston.

    # Normalize PSFs and weights 
    psfs_dataset = normalize_psfs(psfs_dataset)
    weights_dataset = normalize_coefficients(weights_dataset)

    
    # Split the data into train and test sets
    psfs_train, psfs_test, weights_train, weights_test = train_test_split(
        psfs_dataset, weights_dataset, test_size=test_size, random_state=42
    )
    
    # Convert to PyTorch tensors
    psfs_train = torch.tensor(psfs_train, dtype=torch.float32)
    psfs_test = torch.tensor(psfs_test, dtype=torch.float32)
    weights_train = torch.tensor(weights_train, dtype=torch.float32)
    weights_test = torch.tensor(weights_test, dtype=torch.float32)
    
    # Create TensorDatasets
    train_dataset = TensorDataset(psfs_train, weights_train)
    test_dataset = TensorDataset(psfs_test, weights_test)
    
    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader