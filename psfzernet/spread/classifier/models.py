
import pytorch.nn as nn

class LeNet5(nn.Module):
    def __init__(self, num_classes):
        super(ConvNeuralNet, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=0),
            nn.BatchNorm2d(6),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2))
        self.layer2 = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2))
        self.fc = nn.Linear(400, 120)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(120, 84)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(84, num_classes)
        
    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.reshape(out.size(0), -1)
        out = self.fc(out)
        out = self.relu(out)
        out = self.fc1(out)
        out = self.relu1(out)
        out = self.fc2(out)
        return out

    def save(self, filename):
        torch.save(self.state_dict(), filename)

    def load(self, filename):
        self.load_state_dict(torch.load(filename))
        self.eval()


# class LeNet5(nn.Module):
#     def __init__(self, num_classes=10, n_input_channels=1, n_input_padding=2):
#         super(LeNet5, self).__init__()
#         # CIFAR-10 with shape (3, 32, 32): n_input_channels=3, n_input_padding=0
#         # FashionMNIST and MNIST with shape (1, 28, 28): n_input_channels=1, n_input_padding=2
#         self.layer1 = nn.Sequential(
#             nn.Conv2d(n_input_channels, 6, kernel_size=5, stride=1, padding=n_input_padding),
#             nn.BatchNorm2d(6),
#             nn.ReLU(),
#             nn.AvgPool2d(kernel_size=2, stride=2))  # apply average pooling instead
#         self.layer2 = nn.Sequential(
#             nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0),
#             nn.BatchNorm2d(16),
#             nn.ReLU(),
#             nn.AvgPool2d(kernel_size=2, stride=2))
#         self.fc0 = nn.Linear(400, 120)
#         # self.fc0 = nn.Linear(256, 120)
#         self.relu = nn.ReLU()
#         self.fc1 = nn.Linear(120, 84)
#         self.relu1 = nn.ReLU()
#         self.fc2 = nn.Linear(84, num_classes)

#     def forward(self, x):
#         out = self.layer1(x)
#         out = self.layer2(out)
#         out = out.reshape(out.size(0), -1)
#         out = self.fc0(out)
#         out = self.relu(out)
#         out = self.fc1(out)
#         out = self.relu1(out)
#         out = self.fc2(out)
#         return out