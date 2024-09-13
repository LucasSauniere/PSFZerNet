import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

from torchmetrics import PeakSignalNoiseRatio as PSNR
# PSNR = PSNR.cuda()
# from psfzernet.CVAE.utils import PSNR

class Trainer:
    def __init__(self, model, train_loader, test_loader, optimizer, loss_function, num_epochs=50):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.optimizer = optimizer
        self.loss_function = loss_function
        self.num_epochs = num_epochs

        # Lists to store loss values
        self.train_losses = []
        self.test_losses = []

    def train(self, epoch):
        self.model.train()  # Set the model to training mode
        train_loss = 0

        # Wrap the data loader with tqdm
        loop = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.num_epochs}")
        for batch_idx, (psfs, cond) in enumerate(loop):
            psfs, cond = psfs.cuda(), cond.cuda()  # Move data to GPU
            self.optimizer.zero_grad()  # Reset gradients

            recon_batch, mu, log_var = self.model(psfs, cond)  # Forward pass
            loss = self.loss_function(recon_batch, psfs, mu, log_var)  # Compute the loss

            loss.backward()  # Backpropagate
            train_loss += loss.item()
            self.optimizer.step()  # Update model parameters
            loop.set_postfix(avg_loss=train_loss/(batch_idx + 1))

        avg_train_loss = train_loss / len(self.train_loader.dataset)
        self.train_losses.append(avg_train_loss)
        # print(f'====> Epoch: {epoch} Average training loss: {avg_train_loss:.4f}')

    def test(self):
        self.model.eval()  # Set the model to evaluation mode
        test_loss = 0

        # loop = tqdm(self.test_loader, desc="Testing", leave=False)
        # for psfs, cond in enumerate(loop):
        for psfs, cond in self.test_loader:
            psfs, cond = psfs.cuda(), cond.cuda()  # Move data to GPU
            recon, mu, log_var = self.model(psfs, cond)  # Forward pass

            # Compute the loss for the test data
            test_loss += self.loss_function(recon, psfs, mu, log_var).item()
            # loop.set_postfix(loss=loss.item())

        avg_test_loss = test_loss / len(self.test_loader.dataset)
        self.test_losses.append(avg_test_loss)
        print(f'====> Test set loss: {avg_test_loss:.4f}')


    def plot_metrics(self):
        epochs = range(1, len(self.train_losses) + 1)
        
        plt.figure(figsize=(12, 6))
        
        # Plot training and test loss
        plt.plot(epochs, self.train_losses, 'b', label='Training loss')
        plt.plot(epochs, self.test_losses, 'r', label='Test loss')
        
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


# class Trainer:
#     def __init__(self, model, train_loader, test_loader, optimizer, loss_function, num_epochs=50):
#         self.model = model
#         self.train_loader = train_loader
#         self.test_loader = test_loader
#         self.optimizer = optimizer
#         self.loss_function = loss_function
#         self.num_epochs = num_epochs

#         # Lists to store loss and PSNR values
#         self.train_losses = []
#         self.test_losses = []
#         self.train_psnr_values = []
#         self.test_psnr_values = []

#         # Initialize PSNR metric
#         self.psnr_metric = PSNR(data_range=1.0)

#     def train(self, epoch):
#         self.model.train()  # Set the model to training mode
#         train_loss = 0
#         train_psnr = 0

#         # Wrap the data loader with tqdm
#         loop = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.num_epochs}")
#         for batch_idx, (psfs, cond) in enumerate(loop):
#             psfs, cond = psfs.cuda(), cond.cuda()  # Move data to GPU
#             self.optimizer.zero_grad()  # Reset gradients

#             recon_batch, mu, log_var = self.model(psfs, cond)  # Forward pass
#             loss = self.loss_function(recon_batch, psfs, mu, log_var)  # Compute the loss

#             loss.backward()  # Backpropagate
#             train_loss += loss.item()
#             self.optimizer.step()  # Update model parameters

#             # Compute PSNR for the current batch
#             batch_psnr = self.psnr_metric(recon_batch, psfs)
#             train_psnr += batch_psnr.item()

#             # Update tqdm display with current avg loss and PSNR
#             loop.set_postfix(avg_loss=train_loss / (batch_idx + 1), avg_psnr=train_psnr / (batch_idx + 1))

#         avg_train_loss = train_loss / len(self.train_loader.dataset)
#         avg_train_psnr = train_psnr / len(self.train_loader)
        
#         # Append the metrics
#         self.train_losses.append(avg_train_loss)
#         self.train_psnr_values.append(avg_train_psnr)


#     def plot_metrics(self):
#         epochs = range(1, len(self.train_losses) + 1)

#         plt.figure(figsize=(12, 6))

#         # Plot training and test loss
#         plt.plot(epochs, self.train_losses, 'r', label='Training Loss')
#         plt.plot(epochs, self.test_losses, 'orange', label='Test Loss')

#         # Plot training and test PSNR
#         plt.plot(epochs, self.train_psnrs, 'b', label='Training PSNR')
#         plt.plot(epochs, self.test_psnrs, 'lightblue', label='Test PSNR')

#         # Set logarithmic scale for loss
#         plt.yscale('log')

#         # Add titles and labels
#         plt.title('Training and Test Loss and PSNR')
#         plt.xlabel('Epoch')
#         plt.ylabel('Loss/PSNR')
#         plt.legend()

#         # Add grid
#         plt.grid(True, which='both', linestyle='--', linewidth=0.5)

#         # Show the plot
#         plt.show()