"""
Utilitaire de détection du device disponible.
Supporte MPS (Apple Silicon M1/M2/M3/M4/M5), CUDA (NVIDIA), et CPU.
"""

import torch


def get_device() -> torch.device:
    """
    Retourne le meilleur device disponible :
    - MPS  : Apple Silicon (M1 et +)
    - CUDA : GPU NVIDIA
    - CPU  : fallback
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def get_device_info(device: torch.device) -> str:
    """Retourne une description lisible du device."""
    if device.type == "mps":
        return "Apple Silicon GPU (MPS)"
    elif device.type == "cuda":
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        return f"NVIDIA {name} ({vram:.1f} GB VRAM)"
    else:
        return "CPU"


def supports_amp(device: torch.device) -> bool:
    """
    AMP (Automatic Mixed Precision) est supporté sur CUDA uniquement.
    MPS a son propre backend mais torch.cuda.amp.GradScaler ne fonctionne pas.
    Sur CPU c'est inutile.
    """
    return device.type == "cuda"
