# trainers/trainer.py
import torch
from tqdm.auto import tqdm
from psfzernet.modules.pytorch.utils import q_sample,denoise_images,calculate_psnr

from psfzernet.modules.pytorch.data.data_utils import add_noise

class Trainer:
    def __init__(self, model, train_dataloader, val_dataloader, criterion, optimizer, device):
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.history = {'loss': [], 'psnr': []}

    def train(self, epochs, T, constants_dict, snr_levels):
        for epoch in range(epochs):
            epoch_loss = 0
            loop = tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}/{epochs}")
            
            for batch in loop:
                self.optimizer.zero_grad()
                batch_image = batch.to(self.device)
                batch_t = torch.randint(0, T, (batch_image.size(0),), device=self.device).long()
                noise = torch.randn_like(batch_image)
                x_noisy = q_sample(constants_dict, batch_image, batch_t, noise=noise)
                predicted_noise = self.model(x_noisy, batch_t)
                loss = self.criterion(noise, predicted_noise)
                epoch_loss += loss.item()
                loss.backward()
                self.optimizer.step()

            val_psnr = self.validate(T, constants_dict, snr_levels)
            self.history['loss'].append(epoch_loss / len(self.train_dataloader))
            self.history['psnr'].append(val_psnr)
            loop.set_postfix(loss=epoch_loss / len(self.train_dataloader), psnr=val_psnr)


    def validate(self, T, constants_dict, snr_levels):
        psnr_results = {}
        self.model.eval()
        with torch.no_grad():

            batch = next(iter(self.val_dataloader)).to(self.device)
            noise = torch.randn_like(batch)
            batch_t = torch.randint(0, T, (batch.size(0),), device=self.device).long()
            x_noisy = q_sample(constants_dict, batch, batch_t, noise=noise)
            for snr in snr_levels:
                noisy_batch = torch.tensor([add_noise(img.cpu().numpy(), snr) for img in batch]).to(self.device)
                denoised_images = denoise_images(self.model, x_noisy, T, constants_dict)
                psnr = calculate_psnr(batch, denoised_images)
                if snr not in psnr_results:
                    psnr_results[snr] = 0
                psnr_results[snr] += psnr
        return psnr_results