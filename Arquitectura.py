import torch
import torch.nn as nn
from torch.nn import Linear, ReLU

class DeepWeather(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.f1 = Linear(in_dim, 64)
        self.f2 = Linear(64, 32)
        self.f3 = Linear(32, 16)
        self.f4 = Linear(16, 1)
        self.act = ReLU()
 
    def forward(self, x):
        x = self.f1(x)
        x = self.act(x)
        x = self.f2(x)
        x = self.act(x)
        x = self.f3(x)
        x = self.act(x)
        out = self.f4(x)
        return out


"""
class DeepWeather(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        # Capas ocultas aumentadas
        self.f1 = Linear(in_dim, 128)
        self.f2 = Linear(128, 64)
        self.f3 = Linear(64, 32)
        self.f4 = Linear(32, 16)
        self.f5 = Linear(16, 8)
        self.f6 = Linear(8, 1)  # capa de salida
        self.act = ReLU()

    def forward(self, x):
        x = self.act(self.f1(x))
        x = self.act(self.f2(x))
        x = self.act(self.f3(x))
        x = self.act(self.f4(x))
        x = self.act(self.f5(x))
        out = self.f6(x)
        return out
"""