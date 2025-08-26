from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class SparseAutoencoder(nn.Module):
    """
    Basic L1-sparse autoencoder: x -> ReLU(W_e x + b) -> z -> W_d z + c, with L1 penalty on z.
    """
    def __init__(self, d_in: int, d_code: int, bias=True):
        super().__init__()
        self.enc = nn.Linear(d_in, d_code, bias=bias)
        self.dec = nn.Linear(d_code, d_in, bias=bias)

    def forward(self, x):
        z = F.relu(self.enc(x))
        x_hat = self.dec(z)
        return x_hat, z
