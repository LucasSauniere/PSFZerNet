import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
from IPython.display import display

# Ensure you have this line in your Jupyter Notebook or environment to enable interactive widgets
# %matplotlib widget

class Trainer:
    def __init__(self, model, train_loader, test_loader, optimizer, loss_function, num_epochs=50, live_plot=False):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.optimizer = optimizer
        self.loss_function = loss_function
        self.num_epochs = num_epochs
        self.live_plot = live_plot  # Option to enable live plotting

        # Lists to store loss values
        self.train_losses = []
        self.test_losses = []

        if self.live_plot:
            self.fig, self.ax = plt.subplots(figsize=(12, 6))
            self.ax.set_xlabel('Epoch')
            self.ax.set_ylabel('Loss')
            self.ax.set_title('Training and Test Loss')
            self.ax.legend(['Training loss', 'Test loss'])
            plt.ion()
            display(self.fig)

    def train(self, epoch):
        self.model.train()  # Set the model to training mode
        train_loss = 0

        # Wrap the data loader with tqdm
        for batch_idx, (psfs, cond) in enumerate(self.train_loader):
            psfs, cond = psfs.cuda(), cond.cuda()  # Move data to GPU
            self.optimizer.zero_grad()  # Reset gradients

            recon_batch, mu, log_var = self.model(psfs, cond)  # Forward pass
            loss = self.loss_function(recon_batch, psfs, mu, log_var)  # Compute the loss

            loss.backward()  # Backpropagate
            train_loss += loss.item()
            self.optimizer.step()  # Update model parameters

        avg_train_loss = train_loss / len(self.train_loader.dataset)
        self.train_losses.append(avg_train_loss)

        if self.live_plot:
            self.plot_losses_interactive()

    def test(self):
        self.model.eval()  # Set the model to evaluation mode
        test_loss = 0

        # Wrap the data loader with tqdm
        for psfs,cond in enumerate(self.test_loader):
            psfs, cond = psfs.cuda(), cond.cuda()  # Move data to GPU
            recon, mu, log_var = self.model(psfs, cond)  # Forward pass
            # Compute the loss for the test data
            test_loss += self.loss_function(recon, psfs, mu, log_var).item()

        avg_test_loss = test_loss / len(self.test_loader.dataset)
        self.test_losses.append(avg_test_loss)

        if not self.live_plot:
            print(f'====> Test set loss: {avg_test_loss:.4f}')

        if self.live_plot:
            self.plot_losses_interactive()

    def plot_losses_static(self):
        if self.live_plot:
            return  # Do nothing if live_plot is True

        epochs = range(1, len(self.train_losses) + 1)
        
        plt.figure(figsize=(12, 6))
        # Plot training and test loss
        plt.plot(range(1, len(self.train_losses) + 1), self.train_losses, 'b', label='Training loss')
        plt.plot(range(1, len(self.test_losses) + 1), self.test_losses, 'r', label='Test loss')
        
        # Set logarithmic scale if needed
        plt.yscale('log')  # Use logarithmic scale for better visualization of convergence
        # Add titles and labels
        plt.title('Training and Test Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        # Add grid
        plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        # Show the plot
        plt.show()

    def plot_losses_interactive(self):
        epochs = range(1, len(self.train_losses) + 1)

        self.ax.clear()  # Clear previous plots
        # Plot training and test loss
        self.ax.plot(range(1, len(self.train_losses) + 1), self.train_losses, 'b', label='Training loss')
        self.ax.plot(range(1, len(self.test_losses) + 1), self.test_losses, 'r', label='Test loss')

        # Set logarithmic scale if needed
        self.ax.set_yscale('log')  # Use logarithmic scale for better visualization of convergence

        # Add titles and labels
        self.ax.set_title('Training and Test Loss')
        self.ax.set_xlabel('Epoch')
        self.ax.set_ylabel('Loss')
        self.ax.legend()

        # Add grid
        self.ax.grid(True, which='both', linestyle='--', linewidth=0.5)

        # Draw the updated plot
        self.fig.canvas.draw()

    def plot_losses(self):
        if self.live_plot:
            self.plot_losses_interactive()
        else:
            self.plot_losses_static()