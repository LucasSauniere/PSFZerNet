import numpy as np ; from matplotlib import pyplot as plt

def plot_images(images, num_images=6):    
    fig, axes = plt.subplots(1, num_images,figsize=(20, 3),facecolor='None')
    for i, ax in enumerate(axes.flat):
        ims = ax.imshow(images[i, :, :, :], 
                # interpolation='spline16',
                cmap='jet'
                )
        # cb = plt.colorbar(ims, ax=ax, fraction=0.046, pad=0.04)
        # ax.set_xlabel(xlabel)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.show()


def plot_metrics(history_dict,
                #  noise_level,
                 PLOTS_PATH=None, FILENAME_PSFS=None,transparent=False):

    plt.figure(figsize=(14, 5))
    
    # Plot training losses
    plt.plot(history_dict['epochs'], history_dict['train_loss'], 'b', label='Training Classification Loss')

    # Set logarithmic scale for better visualization
    plt.yscale('log')  # Use logarithmic scale for better visualization of convergence

    # Add titles and labels
    plt.title('Training Losses')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend(loc="upper right")

    # Add grid
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    # if (PLOTS_PATH!=None) and (FILENAME_PSFS!=None):
    #     save_name = FILENAME_PSFS.replace('.hdf5','.png')
    #     plt.savefig(PLOTS_PATH+'Metrics_'+str(noise_level)+"_"+save_name, dpi=300, transparent=transparent)
    # Show the plot
    plt.show()



import torch
from tqdm.auto import tqdm
from psfzernet.DC_ZerNet.utils import Optical_aberration_names_short
import matplotlib 

class Predictions:
    def __init__(self, model, device, dataloader, noise_level, PLOTS_PATH=None, FILENAME_PSFS=None):
        self.model = model ; self.device = device
        self.dataloader = dataloader ; self.noise_level = noise_level
        self.images, self.labels, self.predicted_coeffs = self.predict()
        self.images, self.labels, self.predicted_coeffs = self.images.cpu(), self.labels.cpu(), self.predicted_coeffs.cpu()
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
            all_images = [] ; all_labels = [] ; all_predicted_coeffs = []
            for images, labels in tqdm(self.dataloader, desc="Evaluating model"):
                images = images.to(self.device) ; labels = labels.to(self.device)

                predicted_coeffs = self.model(images)

                all_images.append(images) ; all_labels.append(labels) ; all_predicted_coeffs.append(predicted_coeffs)
            # Concatenate all tensors
            all_images = torch.cat(all_images, dim=0) ; all_labels = torch.cat(all_labels, dim=0) 
            all_predicted_coeffs = torch.cat(all_predicted_coeffs, dim=0)
        return all_images, all_labels, all_predicted_coeffs


    def plot_estimation_correlation(self,transparent=False):
        """
        Plots the Pearson correlation matrix between predicted and true coefficients.
        """
        # Compute the correlation matrix between predicted and true coefficients
        corr_matrix = np.corrcoef(self.predicted_coeffs.T, self.labels.T)[:self.predicted_coeffs.shape[1], self.predicted_coeffs.shape[1]:]

        # Plot the correlation matrix using Matplotlib
        fig, ax = plt.subplots(figsize=(10, 8))
        mid_val = 0 ; elev_min = np.min(corr_matrix) ; elev_max = 1
        norm = matplotlib.colors.TwoSlopeNorm(vmin=elev_min, vcenter=mid_val, vmax=elev_max)
        # # Simulate fake data with values between -0.2 and 1
        # corr_matrix = np.random.randint(-2000,10000,size=(self.N_orders*self.N_orders)).reshape(self.N_orders,self.N_orders)/10000
        
        cax = ax.matshow(corr_matrix, 
                            cmap='coolwarm', 
                            # clim=(elev_min, elev_max), \
                            norm = norm,
                            # norm= MidpointNormalize(midpoint=mid_val,vmin=elev_min, vmax=elev_max),\
                            # aspect='auto'
                            )  # Use aspect='auto' for flexibility

        # Add color bar
        cbar = fig.colorbar(cax,
                            # ticks=np.arange(-0.2,1+0.2,0.2),
                            )

        ticks = np.linspace(elev_min, elev_max, 6)
        cbar.set_ticks(ticks)  # Set the ticks

        # Set the tick labels, ensure 0 and 1 are included
        tick_labels = [f"{tick:.2f}" for tick in ticks]
        cbar.set_ticklabels(tick_labels)


        # cbar.ax.set_title('PCC value')
        cbar.set_label('PCC value')
        index_labels = np.arange(2, self.N_orders+2)
        names_labels = Optical_aberration_names_short[1:self.N_orders + 1]
        
        ticks_labels_names = ['top', 'left']
        ticks_labels_indexes = ['bottom', 'right']

        ax.set_xticks(np.arange(self.predicted_coeffs.shape[1]))  # Positions
        ax.set_yticks(np.arange(self.predicted_coeffs.shape[1]))  # Positions

        ax.set_xticklabels(names_labels if 'bottom' in ticks_labels_names else index_labels, fontsize=8)
        ax.xaxis.set_ticks_position('bottom')  # Ensure bottom ticks are present
        ax.set_yticklabels(names_labels if 'left' in ticks_labels_names else index_labels, fontsize=8)
        ax.yaxis.set_ticks_position('left')  # Ensure bottom ticks are present

        ax_top = ax.secondary_xaxis('top')
        ax_top.set_xticks(range(self.N_orders))
        ax_top.set_xticklabels(names_labels if 'top' in ticks_labels_names \
            else index_labels, fontsize=8, rotation=60 if 'top' in ticks_labels_names else 0,
            ha="left" if 'top' in ticks_labels_names else None)

        ax_right = ax.secondary_yaxis('right')
        ax_right.set_yticks(range(self.N_orders))
        ax_right.set_yticklabels(names_labels if 'right' in ticks_labels_names else index_labels, fontsize=8)

        # Set labels
        ax.set_xlabel('True Coefficients', fontsize=12)
        ax.set_ylabel('Predicted Coefficients', fontsize=12)
        ax.set_title('Pearson correlation Matrix of Predicted and True Coefficients', pad=20, fontsize=14)

        # Annotate each cell with the numeric value
        for i in range(corr_matrix.shape[0]):
            for j in range(corr_matrix.shape[1]):
                ax.text(j, i, f"{corr_matrix[i, j]:.2f}", ha='center', va='center', color='black', fontsize=6)

        offset = -1.5
        generate_groups = lambda N_orders: [list(range(N_orders)[sum(range(i)):sum(range(i+1))]) for i in range(1, N_orders) if sum(range(i))<N_orders][1:]
        for group in generate_groups(self.N_orders):
            start, end = group[0], group[-1]
            start, end = start +offset , end +offset 
            # Draw horizontal and vertical lines to separate groups
            ax.axhline(y=start, color='black', linewidth=1)  # Horizontal line
            ax.axvline(x=start, color='black', linewidth=1)  # Vertical line

        # # Draw lines for defocus, 1st spherical aberration, and 2nd
        # for index_n in [4,11,22]:
        #     start, end = index_n +offset , index_n +offset +1
        #     # Draw horizontal and vertical lines to separate groups
        #     ax.axhline(y=start, color='red', linewidth=1,linestyle="--")  # Horizontal line
        #     ax.axvline(x=start, color='red', linewidth=1,linestyle="--")  # Vertical line

        # Save the plot if required
        if self.save_plots:
            plt.savefig(self.PLOTS_PATH+'EstCorr_'+str(self.noise_level)+"_"+self.save_name, dpi=300, transparent=transparent)
            
        plt.show()


    def plot_all(self):
        # Run all methods to plot the results
        list_methods = [method for method in dir(self) if callable(getattr(self, method)) and method.startswith('plot_')]
        for method in list_methods:
            getattr(self, method)()