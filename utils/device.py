"""Device helpers for CUDA-first execution with safe CPU fallback."""

import torch


def get_device():
    """Return CUDA device when available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def using_cuda(device):
    """Check if a torch.device points to CUDA."""
    return device.type == "cuda"

