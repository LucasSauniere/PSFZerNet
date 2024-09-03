# trainers/trainer.py
import torch
from tqdm.auto import tqdm
from psfzernet.modules.pytorch.utils import q_sample,denoise_images,calculate_psnr

from psfzernet.modules.pytorch.data.data_utils import add_noise

class Trainer:
    def __init__(self, model, train_dataloader, val_dataloader, criterion, optimizer, device, val_single_batch=True):

        # # If multiple GPUs are available, use DataParallel to distribute the model
        # if torch.cuda.device_count() > 1:
        #     self.model = torch.nn.DataParallel(model)
        # else:
        #     self.model = model

        self.model = model

        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.history = {
            'train_loss': [], 
            'val_loss': [],
            'val_psnr': [] 
        }
        self.val_single_batch = val_single_batch

    def train(self, epochs, T, constants_dict):
        for epoch in range(epochs):
            self.model.train()
            train_loss = 0  # Reset at the start of each epoch
            index_loop = 0

            loop = tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}/{epochs}")
            
            for batch in loop:
                self.optimizer.zero_grad()
                
                batch_image = batch.to(self.device)
                
                # Sample t uniformly for every example in the batch
                batch_t = torch.randint(0, T, (batch_image.size(0),), device=self.device).long()
                
                # Add noise to the batch
                noise = torch.randn_like(batch_image)
                x_noisy = q_sample(constants_dict, batch_image, batch_t, noise=noise)
                
                # Forward pass through the model
                predicted_noise = self.model(x_noisy, batch_t)
                
                # Calculate loss
                loss = self.criterion(noise, predicted_noise)
                train_loss += loss.item()
                
                # Backward pass and optimization
                loss.backward()
                self.optimizer.step()

                # Update the progress bar with current loss and PSNR
                loop.set_postfix(loss=train_loss/(index_loop+1))
                index_loop += 1

            # Calculate average training loss
            avg_train_loss = train_loss / len(self.train_dataloader)
            self.history['train_loss'].append(avg_train_loss)

            # # Update the progress bar with current loss and PSNR
            # loop.set_postfix(loss=avg_train_loss, psnr=val_psnr)

            # Validate the model and calculate PSNR
            self.validate(T, constants_dict)
            # # val_psnr = self.validate(T, constants_dict)
            
            # # Update history with average loss and PSNR for this epoch
            # self.history['val_loss'].append(val_loss)
            # self.history['val_psnr'].append(val_psnr)
            

    def validate(self, T, constants_dict):
        self.model.eval()  # Set model to evaluation mode
        val_loss = 0
        val_psnr = 0
        
        with torch.no_grad():
            if self.val_single_batch:
                val_batch = next(iter(self.val_dataloader))
                val_loss, val_psnr = self.validate_model(val_batch, constants_dict, self.criterion, T)
            else:
                for val_batch in self.val_dataloader:
                    batch_val_loss, batch_val_psnr = self.validate_model(val_batch, constants_dict, self.criterion, T)
                    val_loss += batch_val_loss
                    val_psnr += batch_val_psnr
                val_loss /= len(self.val_dataloader)
                val_psnr /= len(self.val_dataloader)

        self.history['val_loss'].append(val_loss)
        self.history['val_psnr'].append(val_psnr)
        # return val_psnr

    def validate_model(self, val_batch, constants_dict, criterion, T):
        val_batch = val_batch.to(self.device)
        batch_size_iter = val_batch.shape[0]
        batch_t = torch.randint(0, T, (batch_size_iter,), device=self.device).long()
        noise = torch.randn_like(val_batch)
        x_noisy = q_sample(constants_dict, val_batch, batch_t, noise=noise)
        predicted_noise = self.model(x_noisy, batch_t)
        val_loss = criterion(predicted_noise, noise).item()
        denoised_images = denoise_images(self.model, x_noisy, T, constants_dict)
        val_psnr = calculate_psnr(val_batch, denoised_images)
        return val_loss, val_psnr

    # def validate(self, T, constants_dict):
    #     val_psnr = 0
    #     self.model.eval()
    #     with torch.no_grad():
    #         batch = next(iter(self.val_dataloader)).to(self.device)
    #         noise = torch.randn_like(batch)
    #         batch_t = torch.randint(0, T, (batch.size(0),), device=self.device).long()
    #         x_noisy = q_sample(constants_dict, batch, batch_t, noise=noise)
    #         denoised_images = denoise_images(self.model, x_noisy, T, constants_dict)
    #         psnr = calculate_psnr(batch, denoised_images)
    #         val_psnr = psnr
    #     return val_psnr