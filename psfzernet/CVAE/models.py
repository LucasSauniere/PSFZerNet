

# class UNet_Conditional(nn.Module):
#   """A time-dependent score-based model built upon U-Net architecture."""

#   def __init__(self, marginal_prob_std, channels=[32, 64, 128, 256], embed_dim=256,
#                text_dim=256, nClass=10):
#     """Initialize a time-dependent score-based network.

#     Args:
#       marginal_prob_std: A function that takes time t and gives the standard
#         deviation of the perturbation kernel p_{0t}(x(t) | x(0)).
#       channels: The number of channels for feature maps of each resolution.
#       embed_dim: The dimensionality of Gaussian random feature embeddings of time.
#       text_dim:  the embedding dimension of text / digits.
#       nClass:    number of classes you want to model.
#     """
#     super().__init__()
#     # random embedding for classes
#     self.cond_embed = nn.Embedding(nClass, text_dim)
#     # Gaussian random feature embedding layer for time
#     self.time_embed = nn.Sequential(
#         GaussianFourierProjection(embed_dim=embed_dim),
#         nn.Linear(embed_dim, embed_dim)
#         )
#     # Encoding layers where the resolution decreases
#     self.conv1 = nn.Conv2d(1, channels[0], 3, stride=1, bias=False)
#     self.t_mod1 = Dense(embed_dim, channels[0])
#     self.gnorm1 = nn.GroupNorm(4, num_channels=channels[0])

#     self.conv2 = nn.Conv2d(channels[0], channels[1], 3, stride=2, bias=False)
#     self.t_mod2 = Dense(embed_dim, channels[1])
#     self.gnorm2 = nn.GroupNorm(32, num_channels=channels[1])
#     self.y_mod2 = Dense(embed_dim, channels[1])

#     self.conv3 = nn.Conv2d(channels[1], channels[2], 3, stride=2, bias=False)
#     self.t_mod3 = Dense(embed_dim, channels[2])
#     self.gnorm3 = nn.GroupNorm(32, num_channels=channels[2])
#     self.y_mod3 = Dense(embed_dim, channels[2])

#     self.conv4 = nn.Conv2d(channels[2], channels[3], 3, stride=2, bias=False)
#     self.t_mod4 = Dense(embed_dim, channels[3])
#     self.gnorm4 = nn.GroupNorm(32, num_channels=channels[3])
#     self.y_mod4 = Dense(embed_dim, channels[3])

#     # Decoding layers where the resolution increases
#     self.tconv4 = nn.ConvTranspose2d(channels[3], channels[2], 3, stride=2, bias=False)
#     self.t_mod5 = Dense(embed_dim, channels[2])
#     self.y_mod5 = Dense(embed_dim, channels[2])
#     self.tgnorm4 = nn.GroupNorm(32, num_channels=channels[2])

#     self.tconv3 = nn.ConvTranspose2d(channels[2], channels[1], 3, stride=2, bias=False, output_padding=1)     #  + channels[2]
#     self.t_mod6 = Dense(embed_dim, channels[1])
#     self.y_mod6 = Dense(embed_dim, channels[1])
#     self.tgnorm3 = nn.GroupNorm(32, num_channels=channels[1])

#     self.tconv2 = nn.ConvTranspose2d(channels[1], channels[0], 3, stride=2, bias=False, output_padding=1)     #  + channels[1]
#     self.t_mod7 = Dense(embed_dim, channels[0])
#     self.y_mod7 = Dense(embed_dim, channels[0])
#     self.tgnorm2 = nn.GroupNorm(32, num_channels=channels[0])
#     self.tconv1 = nn.ConvTranspose2d(channels[0], 1, 3, stride=1)

#     # The swish activation function
#     self.act = nn.SiLU() # lambda x: x * torch.sigmoid(x)
#     self.marginal_prob_std = marginal_prob_std
#     for module in [self.y_mod2,self.y_mod3,self.y_mod4,
#                    self.y_mod5,self.y_mod6,self.y_mod7]:
#         nn.init.normal_(module.dense.weight, mean=0, std=0.0001)
#         nn.init.constant_(module.dense.bias, 1.0)

#   def forward(self, x, t, y=None):
#     # Obtain the Gaussian random feature embedding for t
#     embed = self.act(self.time_embed(t))
#     y_embed = self.cond_embed(y)
#     # Encoding path
#     h1 = self.conv1(x) + self.t_mod1(embed)
#     ## Incorporate information from t
#     ## Group normalization
#     h1 = self.act(self.gnorm1(h1))
#     h2 = self.conv2(h1) + self.t_mod2(embed)
#     h2 = h2 * self.y_mod2(y_embed)
#     h2 = self.act(self.gnorm2(h2))
#     h3 = self.conv3(h2) + self.t_mod3(embed)
#     h3 = h3 * self.y_mod3(y_embed)
#     h3 = self.act(self.gnorm3(h3))
#     h4 = self.conv4(h3) + self.t_mod4(embed)
#     h4 = h4 * self.y_mod4(y_embed)
#     h4 = self.act(self.gnorm4(h4))

#     # Decoding path
#     h = self.tconv4(h4) + self.t_mod5(embed)
#     h = h * self.y_mod5(y_embed)
#     ## Skip connection from the encoding path
#     h = self.act(self.tgnorm4(h))
#     h = self.tconv3(h + h3) + self.t_mod6(embed)
#     h = h * self.y_mod6(y_embed)
#     h = self.act(self.tgnorm3(h))
#     h = self.tconv2(h + h2) + self.t_mod7(embed)
#     h = h * self.y_mod7(y_embed)
#     h = self.act(self.tgnorm2(h))
#     h = self.tconv1(h + h1)

#     # Normalize output
#     h = h / self.marginal_prob_std(t)[:, None, None, None]
#     return h

# def loss_fn_cond(model, x, y, marginal_prob_std, eps=1e-3):
#   """The loss function for training score-based generative models.

#   Args:
#     model: A PyTorch model instance that represents a
#       time-dependent score-based model.
#     x: A mini-batch of training data.
#     marginal_prob_std: A function that gives the standard deviation of
#       the perturbation kernel.
#     eps: A tolerance value for numerical stability.
#   """
#   random_t = torch.rand(x.shape[0], device=x.device) * (1. - eps) + eps
#   z = torch.randn_like(x)
#   std = marginal_prob_std(random_t)
#   perturbed_x = x + z * std[:, None, None, None]
#   score = model(perturbed_x, random_t, y=y)
#   loss = torch.mean(torch.sum((score * std[:, None, None, None] + z)**2,
#                               dim=(1, 2, 3)))
#   return loss

  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################
  ########################################################################################################################



import torch
import torch.nn as nn
import torch.nn.functional as F

# class CVAE(nn.Module):
#     def __init__(self, x_dim, h_dim1, h_dim2, z_dim, c_dim):
#         super(CVAE, self).__init__()
        
#         # Update the input size for the encoder (x_dim + c_dim should be 1024 + 5 = 1029)
#         self.fc1 = nn.Linear(x_dim + c_dim, h_dim1)  # x_dim = 1024 (32x32 PSF), c_dim = 5 (Zernike coefficients)
#         self.fc2 = nn.Linear(h_dim1, h_dim2)
#         self.fc31 = nn.Linear(h_dim2, z_dim)
#         self.fc32 = nn.Linear(h_dim2, z_dim)
        
#         # Decoder part
#         self.fc4 = nn.Linear(z_dim + c_dim, h_dim2)  # z_dim + c_dim (latent space + condition)
#         self.fc5 = nn.Linear(h_dim2, h_dim1)
#         self.fc6 = nn.Linear(h_dim1, x_dim)  # Output is reshaped back to the original PSF dimension (32x32)

#     def encoder(self, x, c):
#         concat_input = torch.cat([x, c], 1)  # Concatenate PSF and condition (Zernike coefficients)
#         h = F.relu(self.fc1(concat_input))
#         h = F.relu(self.fc2(h))
#         return self.fc31(h), self.fc32(h)
    
#     def sampling(self, mu, log_var):
#         std = torch.exp(0.5*log_var)
#         eps = torch.randn_like(std)
#         return eps.mul(std).add(mu)  # Return z sample
    
#     def decoder(self, z, c):
#         concat_input = torch.cat([z, c], 1)
#         h = F.relu(self.fc4(concat_input))
#         h = F.relu(self.fc5(h))
#         return torch.sigmoid(self.fc6(h))  # Use torch.sigmoid instead of F.sigmoid
    
#     def forward(self, x, c):
#         mu, log_var = self.encoder(x.view(-1, 1024), c)  # Flatten PSF (32x32) to 1024
#         z = self.sampling(mu, log_var)
#         return self.decoder(z, c), mu, log_var


class CVAE(nn.Module):
    def __init__(self, x_dim, h_dim1, h_dim2, z_dim, c_dim, negative_coefs=True):
        super(CVAE, self).__init__()
        
        self.negative_coefs = negative_coefs  # Determine whether to use sigmoid or tanh
        
        # Encoder part
        self.fc1 = nn.Linear(x_dim + c_dim, h_dim1)  # x_dim = 1024 (32x32 PSF), c_dim = 5 (Zernike coefficients)
        self.fc2 = nn.Linear(h_dim1, h_dim2)
        self.fc31 = nn.Linear(h_dim2, z_dim)
        self.fc32 = nn.Linear(h_dim2, z_dim)
        
        # Decoder part
        self.fc4 = nn.Linear(z_dim + c_dim, h_dim2)  # z_dim + c_dim (latent space + condition)
        self.fc5 = nn.Linear(h_dim2, h_dim1)
        self.fc6 = nn.Linear(h_dim1, x_dim)  # Output is reshaped back to the original PSF dimension (32x32)

    def encoder(self, x, c):
        concat_input = torch.cat([x, c], 1)  # Concatenate PSF and condition (Zernike coefficients)
        h = F.relu(self.fc1(concat_input))
        h = F.relu(self.fc2(h))
        return self.fc31(h), self.fc32(h)
    
    def sampling(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return eps.mul(std).add(mu)  # Return z sample
    
    def decoder(self, z, c):
        concat_input = torch.cat([z, c], 1)
        h = F.relu(self.fc4(concat_input))
        h = F.relu(self.fc5(h))
        if self.negative_coefs:
            return torch.tanh(self.fc6(h))  # Use sigmoid activation
        else:
            return torch.sigmoid(self.fc6(h))  # Use tanh activation
    
    def forward(self, x, c):
        mu, log_var = self.encoder(x.view(-1, 1024), c)  # Flatten PSF (32x32) to 1024
        z = self.sampling(mu, log_var)
        return self.decoder(z, c), mu, log_var
