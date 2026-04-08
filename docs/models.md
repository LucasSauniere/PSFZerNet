# Models

All model implementations live under `psfzernet/modules/`.

## ZerNet (main model)

`psfzernet.modules.keras.models.ZerNet`

The architecture described in the SPIE 2024 paper (Section 2.3.2). Two stacked
inception blocks followed by a three-layer dense head with tanh output.

**Training hyperparameters (paper defaults)**

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | MSE |
| Epochs | 40 |
| Batch size | 64 |
| Train / Val / Test | 70 % / 20 % / 10 % |

## ZerNet Improved

`psfzernet.modules.keras.models.ZerNet_Improved`

Dropout-regularised variant with a single dense block. Suitable for smaller
datasets or noisy inputs.

## Other architectures

| Module | Description |
|---|---|
| `GoogleNet` | Inception v1 baseline |
| `Stacked_Inception` | Three-block stacked inception (reference) |
| `ResNet` | ResNet-50/101/152 transfer learning |
| `EfficientNet` | EfficientNet transfer learning |
| `Inception` / `InceptionResNet` | Inception + residual connection variants |
| `VAE` | Variational autoencoder for PSF latent space |
| `AE_Denoiser` / `AE_Denoiser_Classifier` | Autoencoder-based denoiser |
| `Unet` / `VNet_Internet` | Segmentation-style architectures |
| `WaveletCNN` | Wavelet-pooling CNN |
| `CNN` | Lightweight plain CNN baseline |
-->
