import torch ; import torch.nn as nn ; import torch.nn.functional as F

class Squeeze_Excite(nn.Module):
    
    def __init__(self,channel,reduction):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self,x):
        b, c, _, _ = x.size()
        y = self.avgpool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class VGGBlock(nn.Module):
    def __init__(self, in_channels, middle_channels, out_channels, time_emb_dim=None):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_channels) if time_emb_dim is not None else None
        
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, middle_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(middle_channels)
        self.conv2 = nn.Conv2d(middle_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x, t=None):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.time_mlp is not None and t is not None:
            time_emb = self.time_mlp(t)
            time_emb = time_emb[(..., ) + (None, ) * 2]  # expand last 2 dimensions
            out = out + time_emb

        out = self.relu(out)

        return out

# class UNet(nn.Module):
    
#     def __init__(self, num_classes, input_channels=3, **kwargs):
#         super().__init__()

#         nb_filter = [32, 64, 128, 256, 512]

#         self.pool = nn.MaxPool2d(2, 2)
#         self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

#         self.conv0_0 = VGGBlock(input_channels, nb_filter[0], nb_filter[0])
#         self.conv1_0 = VGGBlock(nb_filter[0], nb_filter[1], nb_filter[1])
#         self.conv2_0 = VGGBlock(nb_filter[1], nb_filter[2], nb_filter[2])
#         self.conv3_0 = VGGBlock(nb_filter[2], nb_filter[3], nb_filter[3])
#         self.conv4_0 = VGGBlock(nb_filter[3], nb_filter[4], nb_filter[4])

#         self.conv3_1 = VGGBlock(nb_filter[3]+nb_filter[4], nb_filter[3], nb_filter[3])
#         self.conv2_2 = VGGBlock(nb_filter[2]+nb_filter[3], nb_filter[2], nb_filter[2])
#         self.conv1_3 = VGGBlock(nb_filter[1]+nb_filter[2], nb_filter[1], nb_filter[1])
#         self.conv0_4 = VGGBlock(nb_filter[0]+nb_filter[1], nb_filter[0], nb_filter[0])

#         self.final = nn.Conv2d(nb_filter[0], num_classes, kernel_size=1)

#     def forward(self, input):
#         x0_0 = self.conv0_0(input)
#         x1_0 = self.conv1_0(self.pool(x0_0))
#         x2_0 = self.conv2_0(self.pool(x1_0))
#         x3_0 = self.conv3_0(self.pool(x2_0))
#         x4_0 = self.conv4_0(self.pool(x3_0))

#         x3_1 = self.conv3_1(torch.cat([x3_0, self.up(x4_0)], 1))
#         x2_2 = self.conv2_2(torch.cat([x2_0, self.up(x3_1)], 1))
#         x1_3 = self.conv1_3(torch.cat([x1_0, self.up(x2_2)], 1))
#         x0_4 = self.conv0_4(torch.cat([x0_0, self.up(x1_3)], 1))

#         output = self.final(x0_4)
#         return output


class NestedUNet(nn.Module):
    
    def __init__(self, dim, init_dim=None, out_dim=None, dim_mults=(1, 2, 4), channels=3, with_time_emb=True, convnext_mult=2, num_classes=1, **kwargs):
        super().__init__()

        nb_filter = [dim // 2, dim, dim * 2, dim * 4, dim * 8]  # Adjusted based on Unet parameters
        nb_filter = [dim // 2, dim, dim * 2, dim * 4, dim * 8]  

        self.deep_supervision = False  # Set to True if you want deep supervision

        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        # Define convolutional blocks
        self.conv_blocks = nn.ModuleList()
        for i in range(5):
            block_layers = nn.ModuleList()
            for j in range(i):
                in_channels = nb_filter[j] * (i + 1) if j == 0 else nb_filter[j]
                out_channels = nb_filter[j]
                block_layers.append(VGGBlock(in_channels, out_channels, out_channels))
            self.conv_blocks.append(block_layers)

        # Final convolutional layers
        if self.deep_supervision:
            self.final_layers = nn.ModuleList([nn.Conv2d(nb_filter[0], num_classes, kernel_size=1) for _ in range(4)])
        else:
            self.final_layer = nn.Conv2d(nb_filter[0], num_classes, kernel_size=1)
        
    def forward(self, input):
        # Encoding path
        encoder_outputs = []
        x = input
        for i, block in enumerate(self.conv_blocks):
            for j, layer in enumerate(block):
                x = layer(x)
            encoder_outputs.append(x)
            if i < 4:
                x = self.pool(x)

        # Decoding path
        decoder_outputs = []
        for i in range(4):
            x = encoder_outputs.pop()
            x = self.up(x)
            for j, layer in enumerate(self.conv_blocks[i]):
                x = torch.cat([x, encoder_outputs.pop()], 1) if j == 0 else x
                x = layer(x)
            decoder_outputs.append(x)

        # Final convolutional layers
        if self.deep_supervision:
            outputs = [final_layer(decoder_outputs[i]) for i, final_layer in enumerate(self.final_layers)]
            return outputs
        else:
            output = self.final_layer(decoder_outputs[-1])
            return output

import numpy as np 
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = np.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class NestedUNetForDiffusion(nn.Module):
    def __init__(self, dim, init_dim=None, out_dim=None, dim_mults=(1, 2, 4), channels=3, with_time_emb=True, num_classes=1):
        super().__init__()

        self.channels = channels
        init_dim = init_dim or dim
        self.init_conv = nn.Conv2d(channels, init_dim, 7, padding=3)

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        if with_time_emb:
            time_dim = dim * 4
            self.time_mlp = nn.Sequential(
                SinusoidalPositionEmbeddings(dim),
                nn.Linear(dim, time_dim),
                nn.GELU(),
                nn.Linear(time_dim, time_dim),
            )
        else:
            time_dim = None
            self.time_mlp = None

        nb_filter = dims

        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.conv_blocks = nn.ModuleList()
        for i in range(len(dims)):
            block_layers = nn.ModuleList()
            for j in range(i + 1):
                in_channels = nb_filter[j] * (i + 1) if j == 0 else nb_filter[j]
                middle_channels = nb_filter[j]
                out_channels = nb_filter[j]
                block_layers.append(VGGBlock(in_channels, middle_channels, out_channels, time_emb_dim=time_dim))
            self.conv_blocks.append(block_layers)

        self.final_conv = nn.Conv2d(nb_filter[0], out_dim or channels, kernel_size=1)

    def forward(self, x, time):
        x = self.init_conv(x)

        t = self.time_mlp(time) if self.time_mlp is not None else None

        encoder_outputs = []
        for i, block in enumerate(self.conv_blocks):
            for layer in block:
                x = layer(x, t)
            encoder_outputs.append(x)
            if i < len(self.conv_blocks) - 1:
                x = self.pool(x)

        decoder_outputs = []
        for i in range(len(self.conv_blocks) - 1):
            x = self.up(encoder_outputs[-1 - i])
            for j, layer in enumerate(self.conv_blocks[-2 - i]):
                x = torch.cat([x, encoder_outputs[-2 - i]], 1) if j == 0 else x
                x = layer(x, t)
            decoder_outputs.append(x)

        output = self.final_conv(decoder_outputs[-1])

        return output