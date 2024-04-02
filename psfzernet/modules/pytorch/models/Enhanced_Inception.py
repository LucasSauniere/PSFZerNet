import torch
import torch.nn as nn
import torch.nn.functional as F

class InceptionEnhanced(nn.Module):
    def __init__(self, img_size, N_orders, n_filters_conv=10, n_filters_dense=10, final_activation='tanh'):
        super(InceptionEnhanced, self).__init__()

        self.conv1_1 = nn.Conv2d(1, n_filters_conv, kernel_size=1, padding=0)
        self.conv1_2 = nn.Conv2d(n_filters_conv, n_filters_conv*2, kernel_size=3, padding=1)

        self.conv2_1 = nn.Conv2d(1, n_filters_conv, kernel_size=1, padding=0)
        self.conv2_2 = nn.Conv2d(n_filters_conv, n_filters_conv*2, kernel_size=5, padding=2)

        self.pool3 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(1, n_filters_conv, kernel_size=1, padding=0)

        self.conv4_1 = nn.Conv2d(n_filters_conv*5, n_filters_conv, kernel_size=1, padding=0)
        self.conv4_2 = nn.Conv2d(n_filters_conv, n_filters_conv*2, kernel_size=3, padding=1)

        self.conv5_1 = nn.Conv2d(n_filters_conv*5, n_filters_conv, kernel_size=1, padding=0)
        self.conv5_2 = nn.Conv2d(n_filters_conv, n_filters_conv*2, kernel_size=5, padding=2)

        self.pool6 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.conv6 = nn.Conv2d(n_filters_conv*5, n_filters_conv*2, kernel_size=1, padding=0)

        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(36 * 36 * n_filters_conv*2, 10*n_filters_dense)
        self.fc2 = nn.Linear(10*n_filters_dense, 5*n_filters_dense)
        self.fc3 = nn.Linear(5*n_filters_dense, N_orders)

        self.final_activation = final_activation

    def forward(self, x):
        layer_1 = F.relu(self.conv1_1(x))
        layer_1 = F.relu(self.conv1_2(layer_1))

        layer_2 = F.relu(self.conv2_1(x))
        layer_2 = F.relu(self.conv2_2(layer_2))

        layer_3 = self.pool3(x)
        layer_3 = F.relu(self.conv3(layer_3))

        mid_1 = torch.cat((layer_1, layer_2, layer_3), dim=1)

        layer_4 = F.relu(self.conv4_1(mid_1))
        layer_4 = F.relu(self.conv4_2(layer_4))

        layer_5 = F.relu(self.conv5_1(mid_1))
        layer_5 = F.relu(self.conv5_2(layer_5))

        layer_6 = self.pool6(mid_1)
        layer_6 = F.relu(self.conv6(layer_6))

        mid_2 = torch.cat((layer_4, layer_5, layer_6), dim=1)

        flat_1 = self.flatten(mid_2)

        dense = F.relu(self.fc1(flat_1))
        dense = F.relu(self.fc2(dense))

        if self.final_activation == 'tanh':
            output = torch.tanh(self.fc3(dense))
        else:
            output = self.fc3(dense)

        return output


