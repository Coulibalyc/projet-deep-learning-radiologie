"""
Vision Transformer (ViT) pour la classification multi-label de radiographies.

Implémentation via la bibliothèque timm qui propose des ViT pré-entraînés.

Principe du ViT :
1. Découper l'image en patches (ex: 16x16 pixels)
2. Projeter linéairement chaque patch -> vecteur d'embedding
3. Ajouter un token [CLS] + encodage positionnel
4. Passer dans N blocs Transformer (Multi-Head Self-Attention + FFN)
5. Utiliser la sortie du token [CLS] pour la classification

Pourquoi ViT sur des images médicales ?
- Le self-attention capture des dépendances longue portée
  (ex: relation entre deux zones pulmonaires distantes)
- Mais ViT nécessite beaucoup de données -> on utilise un pré-entraîné
- Sur ChestMNIST+ (112k images), ViT-Small est plus adapté que ViT-Base
"""

import torch
import torch.nn as nn
import timm


class ViTChest(nn.Module):
    """
    ViT fine-tuné pour la classification multi-label de radiographies.
    
    On utilise timm pour charger un ViT pré-entraîné sur ImageNet-21k
    puis on remplace la tête de classification.
    
    Modèle par défaut : vit_small_patch16_224
    - Patches de 16x16 pixels
    - Image 224x224 -> 196 patches
    - Dimension d'embedding : 384
    - 12 couches Transformer
    - ~22M paramètres (raisonnable pour du fine-tuning)
    
    Alternative plus légère : vit_tiny_patch16_224 (~5M params)
    """
    def __init__(self, num_classes: int = 14,
                 model_name: str = "vit_small_patch16_224",
                 pretrained: bool = True,
                 dropout_rate: float = 0.3,
                 img_size: int = None):
        super().__init__()

        create_kwargs = dict(pretrained=pretrained, num_classes=0)
        if img_size is not None:
            create_kwargs["img_size"] = img_size

        # Charger le ViT pré-entraîné sans la tête de classification
        self.vit = timm.create_model(model_name, **create_kwargs)
        
        # Dimension de la représentation CLS
        embed_dim = self.vit.num_features  # 384 pour ViT-Small
        
        # Tête de classification personnalisée
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes),
        )
        
        self.model_name = model_name
        
        print(f"[ViT] Modèle: {model_name}")
        print(f"[ViT] Embed dim: {embed_dim}")
        print(f"[ViT] Nb patches: {(224//16)**2} + 1 (CLS)")
    
    def freeze_backbone(self):
        """Geler tout sauf la tête pour la phase 1."""
        for param in self.vit.parameters():
            param.requires_grad = False
        for param in self.head.parameters():
            param.requires_grad = True
    
    def unfreeze_last_blocks(self, n_blocks: int = 4):
        """
        Dégeler les n derniers blocs Transformer.
        ViT-Small a 12 blocs, on dégèle les 4 derniers par défaut.
        """
        for param in self.vit.parameters():
            param.requires_grad = False
        
        # Dégeler les derniers blocs
        blocks = list(self.vit.blocks)
        for block in blocks[-n_blocks:]:
            for param in block.parameters():
                param.requires_grad = True
        
        # Dégeler aussi la norm finale
        for param in self.vit.norm.parameters():
            param.requires_grad = True
        
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[ViT] {n_blocks} blocs dégelés | Entraînables: {trainable:,}")
    
    def forward(self, x):
        # vit.forward_features retourne le token CLS
        cls_token = self.vit(x)  # (B, embed_dim)
        out = self.head(cls_token)  # (B, num_classes)
        return out
    
    def count_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


class HybridCNNViT(nn.Module):
    """
    Modèle hybride CNN + Transformer.
    
    Idée : utiliser un CNN pour extraire des features locales,
    puis un Transformer pour capturer les relations globales.
    
    Architecture :
    1. Backbone CNN léger (ResNet18) -> feature maps (B, 512, 7, 7)
    2. Reshape en séquence de patches -> (B, 49, 512)
    3. Projection linéaire + encodage positionnel
    4. Quelques blocs Transformer (pas besoin de beaucoup)
    5. Pooling + tête FC
    
    Avantage : meilleure localité que ViT pur,
    plus de contexte global que CNN pur.
    """
    def __init__(self, num_classes: int = 14, n_transformer_layers: int = 2,
                 n_heads: int = 8, dropout_rate: float = 0.3):
        super().__init__()
        
        import torchvision.models as tv_models
        
        # CNN backbone pour extraction de features locales
        resnet = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
        # On retire le avg pool et la FC, on garde jusqu'à layer4
        self.cnn_backbone = nn.Sequential(*list(resnet.children())[:-2])
        # Output: (B, 512, 7, 7) pour input 224x224
        
        cnn_dim = 512
        n_patches = 7 * 7  # 49 patches
        
        # Projection pour le Transformer
        d_model = 256
        self.patch_proj = nn.Linear(cnn_dim, d_model)
        
        # Encodage positionnel (learnable)
        self.pos_embedding = nn.Parameter(
            torch.randn(1, n_patches + 1, d_model) * 0.02
        )
        
        # Token CLS
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        
        # Couches Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout_rate,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-LN, plus stable que Post-LN
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_transformer_layers
        )
        
        self.norm = nn.LayerNorm(d_model)
        
        self.head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes),
        )
    
    def forward(self, x):
        # CNN features
        feat = self.cnn_backbone(x)  # (B, 512, 7, 7)
        B, C, H, W = feat.shape
        
        # Reshape en séquence
        feat = feat.flatten(2).transpose(1, 2)  # (B, 49, 512)
        
        # Projection
        feat = self.patch_proj(feat)  # (B, 49, 256)
        
        # Ajouter le token CLS
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, 256)
        feat = torch.cat([cls_tokens, feat], dim=1)    # (B, 50, 256)
        
        # Encodage positionnel
        feat = feat + self.pos_embedding
        
        # Transformer
        feat = self.transformer(feat)  # (B, 50, 256)
        
        # Récupérer le token CLS
        cls_out = self.norm(feat[:, 0])  # (B, 256)
        
        return self.head(cls_out)  # (B, num_classes)


if __name__ == "__main__":
    # Test ViT
    vit = ViTChest(num_classes=14)
    x = torch.randn(2, 3, 224, 224)
    out = vit(x)
    print(f"ViT output: {out.shape}")
    
    # Test Hybride
    hybrid = HybridCNNViT(num_classes=14)
    out2 = hybrid(x)
    print(f"Hybrid output: {out2.shape}")
