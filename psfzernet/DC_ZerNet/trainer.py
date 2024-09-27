import torch
from torch import nn
import torch.nn.functional as F
from tqdm.auto import tqdm

# class Trainer:
#     def __init__(self, model, optimizer, train_loader, val_loader, 
#                  num_classes, denoise_loss_fn=None, class_loss_fn=None, 
#                  device='cuda' if torch.cuda.is_available() else 'cpu'):
#         self.model = model.to(device) ; self.optimizer = optimizer
#         self.train_loader = train_loader
#         self.val_loader = val_loader

#         self.num_classes = num_classes
#         self.denoise_loss_fn = denoise_loss_fn or nn.MSELoss()  # Default to MSE loss for denoising
#         self.class_loss_fn = class_loss_fn or nn.CrossEntropyLoss()  # Default to CrossEntropy for classification
        
#         self.device = device

#         self.history_dict = {}

#     def train_one_epoch(self):
#         self.model.train()
#         running_denoise_loss = 0.0
#         running_class_loss = 0.0
#         correct_preds = 0
#         total_preds = 0

#         for images, labels in tqdm(self.train_loader, desc="Training", leave=False):
#             images, labels = images.to(self.device), labels.to(self.device)

#             # Forward pass
#             denoised_images, class_logits = self.model(images)

#             # Compute losses
#             denoise_loss = self.denoise_loss_fn(denoised_images, images)
#             class_loss = self.class_loss_fn(class_logits, labels)

#             # Combine losses (customize the weight for the loss combination as needed)
#             loss = denoise_loss + class_loss

#             # Backpropagation and optimization
#             self.optimizer.zero_grad()
#             loss.backward()
#             self.optimizer.step()

#             # Update running losses
#             running_denoise_loss += denoise_loss.item()
#             running_class_loss += class_loss.item()

#             # Calculate accuracy
#             _, predicted = torch.max(class_logits, 1)
#             correct_preds += (predicted == labels).sum().item()
#             total_preds += labels.size(0)

#         avg_denoise_loss = running_denoise_loss / len(self.train_loader)
#         avg_class_loss = running_class_loss / len(self.train_loader)
#         accuracy = correct_preds / total_preds
#         return avg_denoise_loss, avg_class_loss, accuracy

#     def validate(self):
#         self.model.eval()
#         running_denoise_loss = 0.0
#         running_class_loss = 0.0
#         correct_preds = 0
#         total_preds = 0

#         with torch.no_grad():
#             for images, labels in tqdm(self.val_loader, desc="Validating", leave=False):
#                 images, labels = images.to(self.device), labels.to(self.device)

#                 # Forward pass
#                 denoised_images, class_logits = self.model(images)

#                 # Compute losses
#                 denoise_loss = self.denoise_loss_fn(denoised_images, images)
#                 class_loss = self.class_loss_fn(class_logits, labels)

#                 # Update running losses
#                 running_denoise_loss += denoise_loss.item()
#                 running_class_loss += class_loss.item()

#                 # Calculate accuracy
#                 _, predicted = torch.max(class_logits, 1)
#                 correct_preds += (predicted == labels).sum().item()
#                 total_preds += labels.size(0)

#         avg_denoise_loss = running_denoise_loss / len(self.val_loader)
#         avg_class_loss = running_class_loss / len(self.val_loader)
#         accuracy = correct_preds / total_preds
#         return avg_denoise_loss, avg_class_loss, accuracy

#     def fit(self, num_epochs):
#         for epoch in range(num_epochs):
#             print(f"Epoch {epoch + 1}/{num_epochs}")

#             train_denoise_loss, train_class_loss, train_accuracy = self.train_one_epoch()
#             print(f"Training   - Denoise Loss: {train_denoise_loss:.4f}, Class Loss: {train_class_loss:.4f}, Accuracy: {train_accuracy:.4f}")

#             val_denoise_loss, val_class_loss, val_accuracy = self.validate()
#             print(f"Validation - Denoise Loss: {val_denoise_loss:.4f}, Class Loss: {val_class_loss:.4f}, Accuracy: {val_accuracy:.4f}")


#     def predict(self, test_loader):
#         self.model.eval()  # Set the model to evaluation mode
#         predictions = []

#         with torch.no_grad():
#             for batch in tqdm(test_loader, desc="Predicting", leave=False):
#                 self.poly_output = isinstance(batch, (list, tuple))
#                 images = batch[0] if self.poly_output else batch
#                 images = images.to(self.device)
#                 outputs = self.model(images)
#                 predictions.append(outputs)

#         # Concatenate results
#         predictions = torch.cat(predictions, dim=0)
#         return predictions  # and predictions if needed


class Trainer_DCAE:
    def __init__(self, model, optimizer, train_loader, val_loader=None, # num_classes,
                 losses={'denoising': {'fn': nn.MSELoss(), 'weight': 1.0},
                     'class': {'fn': nn.MSELoss(), 'weight': 1.0}},
                 device='cuda' if torch.cuda.is_available() else 'cpu'):

        self.model = model.to(device)
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        # self.num_classes = num_classes

        self.denoising_loss_fn = losses['denoising']['fn']
        self.class_loss_fn = losses['class']['fn']
        self.denoising_weight = losses['denoising']['weight']
        self.class_weight = losses['class']['weight']

        self.device = device
        
        self.history_dict = {
            'train_denoise_loss': [],
            'train_class_loss': [],
            'train_total_loss': [],
            'test_denoise_loss': [],  # If you add validation in the future
            'test_class_loss': [],    # If you add validation in the future
            'test_total_loss': []     # If you add validation in the future
        }

    def train_one_epoch(self):
        self.model.train()
        running_denoise_loss = 0.0
        running_class_loss = 0.0

        for images, noisy_images, labels in tqdm(self.train_loader, desc="Training", leave=False):
            images, noisy_images, labels = images.to(self.device), noisy_images.to(self.device), labels.to(self.device)

            # Forward pass
            denoised_images, pred_labels = self.model(noisy_images)
            
            # Compute losses
            denoise_loss = self.denoising_loss_fn(denoised_images, images)
            class_loss = self.class_loss_fn(pred_labels, labels)

            # Combine losses
            total_loss = self.denoising_weight * denoise_loss + self.class_weight * class_loss

            # Backpropagation and optimization
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

            # Update running losses
            running_denoise_loss += denoise_loss.item()
            running_class_loss += class_loss.item()

        avg_denoise_loss = running_denoise_loss / len(self.train_loader)
        avg_class_loss = running_class_loss / len(self.train_loader)
        avg_total_loss = self.denoising_weight * avg_denoise_loss + self.class_weight * avg_class_loss

        return avg_denoise_loss, avg_class_loss, avg_total_loss

    def fit(self, num_epochs=None):
        if num_epochs is None:
            raise ValueError("num_epochs must be provided")

        for epoch in range(num_epochs):
            print(f"Epoch {epoch + 1}/{num_epochs}")
            train_denoise_loss, train_class_loss, train_total_loss = self.train_one_epoch()
            print(f"Training   - Denoise Loss: {train_denoise_loss:.4e}, Class Loss: {train_class_loss:.4e}, Total Loss: {train_total_loss:.4e}")

            # Store losses in history dictionary
            self.history_dict['train_denoise_loss'].append(train_denoise_loss)
            self.history_dict['train_class_loss'].append(train_class_loss)
            self.history_dict['train_total_loss'].append(train_total_loss)

            # Actualize weights values if train_denoise_loss isn't within a certain range around train_class_loss
            if train_denoise_loss < 0.5 * train_class_loss:
                self.denoising_weight = 1
                self.class_weight = 0.5
            elif train_denoise_loss > 2 * train_class_loss:
                self.denoising_weight = 0.5
                self.class_weight = 1


    # def plot_metrics(self):
    #     epochs = range(1, len(self.history_dict['train_denoise_loss']) + 1)

    #     plt.figure(figsize=(12, 6))
        
    #     # Plot training losses
    #     plt.plot(epochs, self.history_dict['train_denoise_loss'], 'b', label='Training Denoise Loss')
    #     plt.plot(epochs, self.history_dict['train_class_loss'], 'g', label='Training Class Loss')
    #     plt.plot(epochs, self.history_dict['train_total_loss'], 'r', label='Training Total Loss')
        
    #     # Optionally, if you have test losses:
    #     # plt.plot(epochs, self.history_dict['test_denoise_loss'], 'c', label='Test Denoise Loss')
    #     # plt.plot(epochs, self.history_dict['test_class_loss'], 'm', label='Test Class Loss')
    #     # plt.plot(epochs, self.history_dict['test_total_loss'], 'y', label='Test Total Loss')

    #     # Set logarithmic scale for better visualization
    #     plt.yscale('log')  # Use logarithmic scale for better visualization of convergence

    #     # Add titles and labels
    #     plt.title('Training Losses')
    #     plt.xlabel('Epoch')
    #     plt.ylabel('Loss')
    #     plt.legend(loc="upper right")

    #     # Add grid
    #     plt.grid(True, which='both', linestyle='--', linewidth=0.5)
        
    #     # Show the plot
    #     plt.show()

    # def predict(self, test_loader):
    #     self.model.eval()  # Set the model to evaluation mode
    #     all_predictions = []
    #     all_labels = []
    #     all_denoised_images = []

    #     with torch.no_grad():
    #         for images, labels in tqdm(test_loader, desc="Predicting", leave=False):
    #             images, labels = images.to(self.device), labels.to(self.device)

    #             # Forward pass to get predictions
    #             denoised_images, predicted_coefficients = self.model(images)

    #             # Collect the predictions and labels
    #             all_predictions.append(predicted_coefficients.cpu())
    #             all_labels.append(labels.cpu())

    #             # Store denoised images
    #             all_denoised_images.append(denoised_images.cpu())

    #     # Concatenate all results into tensors
    #     all_predictions = torch.cat(all_predictions, dim=0)
    #     all_labels = torch.cat(all_labels, dim=0)
    #     all_denoised_images = torch.cat(all_denoised_images, dim=0)

    #     return all_denoised_images, all_predictions, all_labels