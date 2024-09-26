
import torch.nn as nn

class DCAE_Model(nn.Module):
    def __init__(self, num_classes=10):
        super(DCAE_Model, self).__init__()

        # Shared feature extractor with deeper layers
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # Decoder for denoising with skip connections
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid()  # Sigmoid is used to ensure output is in the range [0, 1] for denoised image
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),  # Global average pooling
            nn.Flatten(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # Shared encoder
        encoded_features = self.encoder(x)
        # Denoising branch
        denoised_image = self.decoder(encoded_features)
        # Classification branch
        class_logits = self.classifier(encoded_features)
        return denoised_image, class_logits


class D2CAE_Model(nn.Module):
    def __init__(self, num_classes=10):
        super(D2CAE_Model, self).__init__()

        # Encoder with shared feature extraction
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # Decoder for denoising
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(257, 128, kernel_size=2, stride=2),  # SNR channel concatenated here
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid()  # Output range [0, 1]
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),  # Global average pooling
            nn.Flatten(),
            nn.Linear(257, num_classes)  # SNR integrated here as an additional channel
        )

    def forward(self, x, snr):
        """
        Forward pass for denoising and classification.
        
        Args:
        - x: Input image tensor (B, 1, H, W)
        - snr: SNR value for each image (B, 1)

        Returns:
        - denoised_image: The reconstructed image with noise removed.
        - class_logits: Logits for the classification task.
        """
        # Encode image
        encoded_features = self.encoder(x)  # (B, 256, H/8, W/8)

        # Reshape and expand SNR to match spatial dimensions of encoded_features
        snr = snr.view(-1, 1, 1, 1)  # (B, 1, 1, 1)
        snr_expanded = snr.expand(-1, 1, encoded_features.size(2), encoded_features.size(3))  # (B, 1, H/8, W/8)

        # Concatenate SNR to the encoded features
        encoded_with_snr = torch.cat((encoded_features, snr_expanded), dim=1)  # (B, 257, H/8, W/8)

        # Denoising branch
        denoised_image = self.decoder(encoded_with_snr)  # Reconstruct the image

        # Classification branch
        class_logits = self.classifier(encoded_with_snr)  # Predict class logits

        return denoised_image, class_logits

# class DCVAE_Model(nn.Module):
#     def __init__(self, img_channels, img_size, latent_dim, snr_dim, zernike_coeff_dim):
#         super(CVAEWithSNR, self).__init__()
        
#         self.img_size = img_size
#         self.latent_dim = latent_dim
        
#         # Encoder CNN with SNR embedding
#         self.encoder = nn.Sequential(
#             nn.Conv2d(img_channels, 32, kernel_size=3, stride=2, padding=1),  # Downsample
#             nn.BatchNorm2d(32),
#             nn.ReLU(),
#             nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # Downsample
#             nn.BatchNorm2d(64),
#             nn.ReLU(),
#             nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),  # Downsample
#             nn.BatchNorm2d(128),
#             nn.ReLU(),
#             nn.Flatten()
#         )
        
#         # Embed SNR (assume SNR is a scalar value)
#         self.snr_embedding = nn.Sequential(
#             nn.Linear(snr_dim, 64),
#             nn.ReLU(),
#             nn.Linear(64, 128),
#             nn.ReLU()
#         )
        
#         # Latent space: mean and log variance (for reparameterization trick)
#         self.fc_mu = nn.Linear(128 * (img_size // 8) * (img_size // 8) + 128, latent_dim)
#         self.fc_logvar = nn.Linear(128 * (img_size // 8) * (img_size // 8) + 128, latent_dim)
        
#         # Decoder (conditioned on SNR)
#         self.decoder_input = nn.Linear(latent_dim + 128, 128 * (img_size // 8) * (img_size // 8))
#         self.decoder = nn.Sequential(
#             nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),  # Upsample
#             nn.BatchNorm2d(64),
#             nn.ReLU(),
#             nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),  # Upsample
#             nn.BatchNorm2d(32),
#             nn.ReLU(),
#             nn.ConvTranspose2d(32, img_channels, kernel_size=3, stride=2, padding=1, output_padding=1),  # Upsample
#             nn.Sigmoid()  # Output denoised image
#         )
        
#         # Regression head for Zernike coefficients prediction
#         self.regressor = nn.Sequential(
#             nn.Linear(latent_dim + 128, 128),
#             nn.ReLU(),
#             nn.Linear(128, zernike_coeff_dim)
#         )
        
#     def encode(self, x, snr):
#         # Encode the image
#         x_encoded = self.encoder(x)
        
#         # Embed the SNR value
#         snr_embedded = self.snr_embedding(snr)
        
#         # Concatenate image encoding and SNR embedding
#         combined = torch.cat([x_encoded, snr_embedded], dim=1)
        
#         # Calculate mean and log variance for latent space
#         mu = self.fc_mu(combined)
#         logvar = self.fc_logvar(combined)
        
#         return mu, logvar
    
#     def reparameterize(self, mu, logvar):
#         std = torch.exp(0.5 * logvar)
#         eps = torch.randn_like(std)
#         return mu + eps * std
    
#     def decode(self, z, snr):
#         # Embed SNR and concatenate with latent variable
#         snr_embedded = self.snr_embedding(snr)
#         z = torch.cat([z, snr_embedded], dim=1)
        
#         # Decode to reconstruct image
#         z = self.decoder_input(z)
#         z = z.view(-1, 128, self.img_size // 8, self.img_size // 8)  # Reshape for CNN
#         reconstructed_image = self.decoder(z)
        
#         return reconstructed_image
    
#     def predict_coefficients(self, z, snr):
#         # Embed SNR and concatenate with latent variable
#         snr_embedded = self.snr_embedding(snr)
#         z = torch.cat([z, snr_embedded], dim=1)
        
#         # Predict Zernike coefficients (regression task)
#         predicted_coefficients = self.regressor(z)
#         return predicted_coefficients
    
#     def forward(self, x, snr):
#         # Encode
#         mu, logvar = self.encode(x, snr)
        
#         # Reparameterize
#         z = self.reparameterize(mu, logvar)
        
#         # Decode to reconstruct image
#         reconstructed_image = self.decode(z, snr)
        
#         # Predict Zernike coefficients
#         predicted_coefficients = self.predict_coefficients(z, snr)
        
#         return reconstructed_image, predicted_coefficients, mu, logvar