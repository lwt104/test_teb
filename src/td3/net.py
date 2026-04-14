import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, input_dim, num_layers=2, hidden_layer_size=512):
        super().__init__()
        self.input_dim = input_dim
        self.feature_dim = hidden_layer_size

        layers = []
        for i in range(num_layers):
            input_dim = hidden_layer_size if i > 0 else self.input_dim
            layers.append(nn.Linear(input_dim, hidden_layer_size))
            layers.append(nn.ReLU())

        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)



class CNN(nn.Module):

    def __init__(self, in_channels=1):
        super(CNN, self).__init__()
        self.feature_dim = 512
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=16, kernel_size=(5, 5), stride=(2, 2)),
            nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=(3, 3), stride=(2, 2)),
            nn.ReLU()
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=(3, 3), stride=(2, 2)),
            nn.ReLU()
        )
        # 计算出卷积层的输出尺寸后确定全连接层的输入尺寸
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 2 * 4, 512),  # 根据调整后的卷积层输出尺寸计算
            nn.ReLU()
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return self.fc(x)
