"""
Transfer learning avec ResNet50 pré-entraîné sur ImageNet.

Stratégie de fine-tuning en deux phases :
1. Phase 1 (feature extraction) : geler tout sauf la tête FC
   -> entraîner seulement le classifieur sur nos données médicales
   -> LR élevé, convergence rapide
2. Phase 2 (fine-tuning) : dégeler les derniers blocs résiduels
   -> LR très faible pour ne pas détruire les features pré-apprises
   -> ajustement fin des features aux radiographies

Justification du choix ResNet50 :
- Connexions résiduelles (skip connections) qui résolvent le vanishing gradient
- Bien établi dans la littérature médicale (CheXNet utilise DenseNet121)
- Rapport qualité/coût calc. favorable
"""

import torch
import torch.nn as nn
import torchvision.models as models


class ResNetTransfer(nn.Module):
    """
    ResNet50 adapté pour la classification multi-label de radiographies.
    
    La tête originale (fc pour ImageNet 1000 classes) est remplacée
    par notre propre classifieur adapté aux 14 pathologies.
    
    Args:
        num_classes: nombre de classes de sortie (14 pour ChestMNIST+)
        freeze_backbone: si True, geler les couches conv pré-entraînées
        dropout_rate: taux de dropout dans le classifieur final
    """
    def __init__(self, num_classes: int = 14,
                 freeze_backbone: bool = True,
                 dropout_rate: float = 0.3):
        super().__init__()
        
        # Charger ResNet50 pré-entraîné
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        
        # Récupérer la taille de la sortie du backbone (avant la FC d'origine)
        in_features = backbone.fc.in_features  # 2048 pour ResNet50
        
        # Enlever la dernière couche FC
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        # -> sort (B, 2048, 1, 1) après le AdaptiveAvgPool
        
        # Nouveau classifieur pour nos 14 classes
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes),
        )
        
        if freeze_backbone:
            self._freeze_backbone()
    
    def _freeze_backbone(self):
        """Geler toutes les couches du backbone."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("[ResNet] Backbone gelé — seule la tête est entraînable.")
    
    def unfreeze_last_layers(self, n_layers: int = 2):
        """
        Dégeler les n derniers blocs résiduels pour le fine-tuning.
        
        Pour ResNet50, les couches sont nommées layer1..layer4.
        On dégèle layer4 (et layer3 si n_layers=2).
        
        Args:
            n_layers: nombre de blocs à dégeler depuis la fin
        """
        # d'abord tout geler
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # puis dégeler les n derniers blocs
        children = list(self.backbone.children())
        for child in children[-n_layers:]:
            for param in child.parameters():
                param.requires_grad = True
        
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[ResNet] {n_layers} blocs dégelés | "
              f"Paramètres entraînables: {trainable:,}")
    
    def forward(self, x):
        x = self.backbone(x)
        x = self.classifier(x)
        return x
    
    def count_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


def get_two_phase_optimizers(model: ResNetTransfer,
                              lr_head: float = 1e-3,
                              lr_backbone: float = 1e-5):
    """
    Retourne deux optimiseurs pour les deux phases d'entraînement.
    
    Phase 1 : uniquement les paramètres de la tête
    Phase 2 : backbone + tête avec LR différenciés
    """
    head_params = list(model.classifier.parameters())
    backbone_params = [p for p in model.backbone.parameters()
                       if p.requires_grad]
    
    optimizer_phase1 = torch.optim.AdamW(head_params, lr=lr_head,
                                          weight_decay=1e-4)
    
    optimizer_phase2 = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr_backbone},
        {"params": head_params,     "lr": lr_head / 10},
    ], weight_decay=1e-4)
    
    return optimizer_phase1, optimizer_phase2


if __name__ == "__main__":
    model = ResNetTransfer(num_classes=14, freeze_backbone=True)
    dummy = torch.randn(2, 3, 224, 224)
    out = model(dummy)
    print(f"Output shape: {out.shape}")  # (2, 14)
    
    params = model.count_params()
    print(f"Total: {params['total']:,} | Entraînables: {params['trainable']:,}")
    
    # Phase 2 : dégeler layer4
    model.unfreeze_last_layers(n_layers=1)
    params = model.count_params()
    print(f"Après dégel: Entraînables: {params['trainable']:,}")
