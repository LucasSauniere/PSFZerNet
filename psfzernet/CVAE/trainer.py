import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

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

        avg_train_loss = train_loss / len(self.train_loader.dataset)
        self.train_losses.append(avg_train_loss)
        # print(f'====> Epoch: {epoch} Average training loss: {avg_train_loss:.4f}')

    def test(self):
        self.model.eval()  # Set the model to evaluation mode
        test_loss = 0

        # Wrap the data loader with tqdm
        for psfs, cond in tqdm(self.test_loader, desc="Testing", leave=False):
            psfs, cond = psfs.cuda(), cond.cuda()  # Move data to GPU
            recon, mu, log_var = self.model(psfs, cond)  # Forward pass

            # Compute the loss for the test data
            test_loss += self.loss_function(recon, psfs, mu, log_var).item()

        avg_test_loss = test_loss / len(self.test_loader.dataset)
        self.test_losses.append(avg_test_loss)
        print(f'====> Test set loss: {avg_test_loss:.4f}')


    def plot_losses(self):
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