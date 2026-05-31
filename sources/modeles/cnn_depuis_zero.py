"""
CNN entraîné depuis zéro pour la classification multi-label.

Architecture inspirée des principes vus en cours :
- Blocs conv -> BN -> ReLU -> MaxPool
- Augmentation de la profondeur progressive (32 -> 64 -> 128 -> 256)
- Dropout pour la régularisation
- Couche fully-connected finale avec sigmoïde par classe

Ce modèle sert de baseline pour comparer avec le transfer learning.
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Bloc convolutionnel de base.
    Conv2d -> BatchNorm -> ReLU
    
    BatchNorm aide à stabiliser l'entraînement et permet
    d'utiliser un LR plus élevé. C'est une pratique standard.
    """
    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size,
                      padding=padding, bias=False),  # bias=False car BN le fait
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.block(x)


class CNNScratch(nn.Module):
    """
    CNN entraîné depuis zéro.
    
    Architecture :
    - 4 blocs de convolution avec double conv + pooling
    - Chaque bloc double le nombre de filtres
    - GAP (Global Average Pooling) à la place du flatten classique
      -> moins de paramètres, meilleure généralisation
    - 2 couches FC avec dropout
    - Sortie : 14 logits (pas de sigmoïde -> BCEWithLogitsLoss)
    
    Input : (B, 3, 224, 224)
    Output : (B, 14) logits
    """
    def __init__(self, num_classes: int = 14, dropout_rate: float = 0.4):
        super().__init__()
        
        self.features = nn.Sequential(
            # Bloc 1 : 3 -> 32
            ConvBlock(3, 32),
            ConvBlock(32, 32),
            nn.MaxPool2d(2, 2),       # 224 -> 112
            nn.Dropout2d(0.1),
            
            # Bloc 2 : 32 -> 64
            ConvBlock(32, 64),
            ConvBlock(64, 64),
            nn.MaxPool2d(2, 2),       # 112 -> 56
            nn.Dropout2d(0.1),
            
            # Bloc 3 : 64 -> 128
            ConvBlock(64, 128),
            ConvBlock(128, 128),
            nn.MaxPool2d(2, 2),       # 56 -> 28
            nn.Dropout2d(0.2),
            
            # Bloc 4 : 128 -> 256
            ConvBlock(128, 256),
            ConvBlock(256, 256),
            nn.MaxPool2d(2, 2),       # 28 -> 14
            nn.Dropout2d(0.2),
        )
        
        # Global Average Pooling -> (B, 256)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifieur final
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(128, num_classes),
            # pas de sigmoïde ici -> intégrée dans BCEWithLogitsLoss
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialisation He pour les couches conv et FC."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = self.classifier(x)
        return x
    
    def count_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


if __name__ == "__main__":
    # Vérification rapide des dimensions
    model = CNNScratch(num_classes=14)
    dummy = torch.randn(4, 3, 224, 224)
    out = model(dummy)
    print(f"Output shape: {out.shape}")  # attendu: (4, 14)
    
    params = model.count_params()
    print(f"Paramètres total: {params['total']:,}")
    print(f"Paramètres entraînables: {params['trainable']:,}")
