from matplotlib import pyplot as plt
import numpy as np
from typing import List, Union

def plot_image(images):
    """
    Plots a batch of images.
    
    Parameters:
    - images: A tensor or NumPy array containing the images to display.
    """
    # Check if images is a tensor and convert to NumPy
    if hasattr(images, 'numpy'):
        X = images.numpy().transpose([0, 2, 3, 1])  # Change shape to (N, H, W, C)
    else:
        X = images.transpose([0, 2, 3, 1])  # For NumPy arrays

    fig, axes = plt.subplots(1, min(8, len(X)), figsize=(20, 3), facecolor='None')
    for i, ax in enumerate(axes.flat):
        if i < len(X):  # Prevent out-of-bounds access
            ax.imshow(X[i], interpolation='spline16', cmap='jet')
        ax.set_xticks([])
        ax.set_yticks([])

    plt.show()

def plot_images(*images):    
    """
    Takes as input one or more batches of images and displays them.
    
    Parameters:
    - *images: A variable number of image tensors or lists of tensors.
    """
    if len(images) == 1 and isinstance(images[0], (list, tuple)):
        # If there's only one argument and it's a list/tuple, treat it as multiple images
        images = images[0]  # Unpack the first argument
    
    for img in images:
        plot_image(img)  # Call plot_image for each image or batch

transparent = False

def plot_metrics(history_dict,noise_level,PLOTS_PATH=None, FILENAME_PSFS=None,transparent=False):
    epochs = range(1, len(history_dict['train_denoise_loss']) + 1)

    plt.figure(figsize=(14, 5))
    
    # Plot training losses
    plt.plot(epochs, history_dict['train_denoise_loss'], 'b', label='Training Denoise Loss')
    plt.plot(epochs, history_dict['train_class_loss'], 'g', label='Training Class Loss')
    plt.plot(epochs, history_dict['train_total_loss'], 'r', label='Training Total Loss')
    
    # Optionally, if you have test losses:
    # plt.plot(epochs, history_dict['test_denoise_loss'], 'c', label='Test Denoise Loss')
    # plt.plot(epochs, history_dict['test_class_loss'], 'm', label='Test Class Loss')
    # plt.plot(epochs, history_dict['test_total_loss'], 'y', label='Test Total Loss')

    # Set logarithmic scale for better visualization
    plt.yscale('log')  # Use logarithmic scale for better visualization of convergence

    # Add titles and labels
    plt.title('Training Losses')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend(loc="upper right")

    # Add grid
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    if (PLOTS_PATH!=None) and (FILENAME_PSFS!=None):
        save_name = FILENAME_PSFS.replace('.hdf5','.png')
        plt.savefig(PLOTS_PATH+'Metrics_'+str(noise_level)+"_"+save_name, dpi=300, transparent=transparent)
    # Show the plot
    plt.show()

import torch
from tqdm.auto import tqdm
from psfzernet.DC_ZerNet.utils import Optical_aberration_names_short

class Predictions:
    def __init__(self, model, device, dataloader, noise_level, PLOTS_PATH=None, FILENAME_PSFS=None):
        self.model = model ; self.device = device
        self.dataloader = dataloader ; self.noise_level = noise_level
        self.images, self.noisy_images, self.labels, self.denoised_images, self.predicted_coeffs = self.predict()
        self.images, self.noisy_images, self.labels, self.denoised_images, self.predicted_coeffs = self.images.cpu(), self.noisy_images.cpu(), self.labels.cpu(), self.denoised_images.cpu(), self.predicted_coeffs.cpu()
        self.N_orders = self.labels.shape[1]

        self.PLOTS_PATH = PLOTS_PATH
        self.FILENAME_PSFS = FILENAME_PSFS

        self.save_plots = (self.PLOTS_PATH!=None) and (self.FILENAME_PSFS!=None)
        if self.save_plots : 
            self.save_name = self.FILENAME_PSFS.replace('.hdf5','.png')

    def predict(self):
        self.model.eval()
        with torch.no_grad():
            # Save all predictions in tensors
            all_images = [] ; all_noisy_images = [] ; all_labels = []
            all_denoised_images = [] ; all_predicted_coeffs = []
            for images, images_noisy, labels in tqdm(self.dataloader, desc="Evaluating model"):
                images = images.to(self.device) ; images_noisy = images_noisy.to(self.device) ; labels = labels.to(self.device)

                denoised_images, predicted_coeffs = self.model(images_noisy)

                all_images.append(images) ; all_noisy_images.append(images_noisy) ; all_labels.append(labels)
                all_denoised_images.append(denoised_images) ; all_predicted_coeffs.append(predicted_coeffs)
            # Concatenate all tensors
            all_images = torch.cat(all_images, dim=0) ; all_noisy_images = torch.cat(all_noisy_images, dim=0)
            all_labels = torch.cat(all_labels, dim=0) 
            all_denoised_images = torch.cat(all_denoised_images, dim=0)
            all_predicted_coeffs = torch.cat(all_predicted_coeffs, dim=0)
        return all_images, all_noisy_images, all_labels, all_denoised_images, all_predicted_coeffs

    def plot_example_reconstruction(self, num_images=5):
        fig, axes = plt.subplots(4, num_images, figsize=(15, 8))
        for i in range(num_images):
            for j,data in enumerate([self.images, self.noisy_images, self.denoised_images, self.images-self.denoised_images]):
                # data[i] = data[i]
                ims = axes[j, i].imshow(data[i].squeeze(), cmap='jet')
                fig.colorbar(ims, ax=axes[j, i])
                if i==0 : 
                    axes[j, i].set_ylabel(["Original", "Noisy", "Reconstructed", "Difference Clean/Recons"][j])
                # Remove ticks, tick labels, and spines
                axes[j, i].set_xticks([]) ; axes[j, i].set_yticks([])  # Remove x and y-axis ticks
                axes[j, i].tick_params(labelbottom=False, labelleft=False)
                for key, spine in axes[j, i].spines.items():
                    spine.set_visible(False)
        plt.tight_layout()
        if self.save_plots:
            plt.savefig(self.PLOTS_PATH+'ExRec_'+str(self.noise_level)+"_"+self.save_name, dpi=300, transparent=transparent)
        plt.show()

    def plot_estimation(self):
        # Visualize the predictions vs ground truth
        plt.figure(figsize=(15, 6))
        from matplotlib import colormaps
        cmap = colormaps['magma'](np.linspace(0, 1, self.N_orders))
        for index in range(self.N_orders):
            plt.scatter(self.labels[:,index], self.predicted_coeffs[:,index], s=3, alpha=0.5, label=f"Zernike {index}",color=cmap[index])
        # plt.scatter(all_labels.flatten(), all_preds.flatten(), alpha=0.5)
        plt.xlabel('True Coefficients')
        plt.ylabel('Predicted Coefficients')
        plt.title('Predicted vs. True Zernike Coefficients')
        if self.save_plots:
            plt.savefig(self.PLOTS_PATH+'Est_'+str(self.noise_level)+"_"+self.save_name, dpi=300, transparent=transparent) 
        plt.show()

    def plot_estimation_correlation(self, groups=None, group_labels=None):
        """
        Plots the correlation matrix between predicted and true coefficients and adds group boundaries.
        
        Args:
        - groups: A list of tuples representing the start and end indices of each group (optional).
        - group_labels: A list of labels for each group to be displayed on the side of the heatmap (optional).
        """
        # Compute the correlation matrix between predicted and true coefficients
        corr_matrix = np.corrcoef(self.predicted_coeffs.T, self.labels.T)[:self.predicted_coeffs.shape[1], self.predicted_coeffs.shape[1]:]

        # Plot the correlation matrix using Matplotlib
        fig, ax = plt.subplots(figsize=(10, 8))
        cax = ax.matshow(corr_matrix, cmap='coolwarm')

        # Add color bar
        fig.colorbar(cax)

        # Set ticks for the x-axis (bottom and top) as range(2, N_orders)
        xticks_labels = np.arange(2, self.N_orders+2)
        ax.set_xticks(np.arange(self.predicted_coeffs.shape[1]))  # Positions
        ax.set_xticklabels(xticks_labels, fontsize=8)  # Bottom labels
        ax.xaxis.set_ticks_position('bottom')  # Ensure bottom ticks are present

        # Add the same x-tick labels to the top of the plot
        ax.xaxis.set_ticks_position('both')  # Ticks both top and bottom
        ax.tick_params(axis='x', which='both', labeltop=True)  # Enable top labels

        # Set y-tick labels as Optical_aberration_names_short
        ax.set_yticks(np.arange(self.predicted_coeffs.shape[1]))  # Positions
        ax.set_yticklabels(Optical_aberration_names_short[1:self.N_orders+1], fontsize=8)  # Y-axis labels

        # Set labels
        ax.set_xlabel('True Coefficients', fontsize=12)
        ax.set_ylabel('Predicted Coefficients', fontsize=12)
        ax.set_title('Correlation Matrix of Predicted vs True Coefficients', pad=20, fontsize=14)

        # Annotate each cell with the numeric value
        for i in range(corr_matrix.shape[0]):
            for j in range(corr_matrix.shape[1]):
                ax.text(j, i, f"{corr_matrix[i, j]:.2f}", ha='center', va='center', color='black', fontsize=6)

        offset = -1.5
        # Draw lines between groups if 'groups' argument is provided
        if groups is not None:
            for group in groups:
                start, end = group[0], group[-1]
                start, end = start +offset , end +offset 
                # Draw horizontal and vertical lines to separate groups
                ax.axhline(y=start, color='black', linewidth=1)  # Horizontal line
                ax.axvline(x=start, color='black', linewidth=1)  # Vertical line

        # Draw lines for defocus, 
        for index_n in [4,11,22]:
            start, end = index_n +offset , index_n +offset +1
            # Draw horizontal and vertical lines to separate groups
            ax.axhline(y=start, color='red', linewidth=1,linestyle="--")  # Horizontal line
            ax.axvline(x=start, color='red', linewidth=1,linestyle="--")  # Vertical line

        # Save the plot if required
        if self.save_plots:
            plt.savefig(self.PLOTS_PATH+'EstCorr_'+str(self.noise_level)+"_"+self.save_name, dpi=300, transparent=transparent)
            
        plt.show()

    def plot_all(self):
        self.plot_example_reconstruction()
        self.plot_estimation()
        self.plot_estimation_correlation()