"""
Composante multimodale : fusion image + texte (OpenI) ou image + métadonnées.

On implémente trois variantes pour la comparaison :
1. Image seule (ImageOnlyModel)
2. Texte seul (TextOnlyModel)  
3. Fusion tardive image + texte (LateFusionModel)

Stratégie de fusion : Late Fusion (fusion tardive)
- Encoder l'image et le texte séparément
- Concaténer les représentations
- Passer dans une tête commune

Justification du choix "late fusion" :
- Plus flexible et plus facile à implémenter
- Meilleure gestion des modalités manquantes (on peut ignorer le texte)
- Couramment utilisée dans la littérature clinique récente
- Alternativement, une early fusion aurait requis une architecture plus complexe

Dataset : OpenI (Indiana University Chest X-Ray Collection)
- ~7000 radiographies avec comptes-rendus radiolologiques
- Plus accessible que MIMIC-CXR
"""

import torch
import torch.nn as nn
import torchvision.models as models

try:
    from transformers import AutoTokenizer, AutoModel
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    print("[Warning] transformers non disponible -> TextOnly désactivé")


# ─────────────────── Encodeur image ──────────────────────────────────────

class ImageEncoder(nn.Module):
    """
    Encodeur image basé sur ResNet18 (léger pour le multimodal).
    Sort un vecteur de dimension embed_dim.
    """
    def __init__(self, embed_dim: int = 256, freeze: bool = True):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = backbone.fc.in_features  # 512
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, embed_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
    
    def forward(self, x):
        feat = self.backbone(x)
        return self.proj(feat)


# ─────────────────── Encodeur texte ──────────────────────────────────────

class TextEncoder(nn.Module):
    """
    Encodeur texte basé sur ClinicalBERT ou BioBERT.
    
    On utilise ClinicalBERT car pré-entraîné sur des notes cliniques
    -> mieux adapté aux comptes-rendus radiologiques que BERT classique.
    
    Fallback : DistilBERT si les modèles cliniques ne sont pas accessibles.
    """
    def __init__(self, embed_dim: int = 256, freeze: bool = True,
                 model_name: str = "distilbert-base-uncased"):
        super().__init__()
        
        if not HAS_TRANSFORMERS:
            raise ImportError("transformers requis pour TextEncoder")
        
        # On essaie d'abord ClinicalBERT, fallback sur DistilBERT
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                "emilyalsentzer/Bio_ClinicalBERT"
            )
            self.bert = AutoModel.from_pretrained(
                "emilyalsentzer/Bio_ClinicalBERT"
            )
            bert_dim = 768
            print("[TextEncoder] Utilise Bio_ClinicalBERT")
        except Exception:
            print(f"[TextEncoder] Fallback sur {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.bert = AutoModel.from_pretrained(model_name)
            bert_dim = self.bert.config.hidden_size
        
        if freeze:
            for p in self.bert.parameters():
                p.requires_grad = False
        
        self.proj = nn.Sequential(
            nn.Linear(bert_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
    
    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # Utiliser le token [CLS] comme représentation de la séquence
        cls_rep = out.last_hidden_state[:, 0, :]  # (B, bert_dim)
        return self.proj(cls_rep)  # (B, embed_dim)
    
    def encode_texts(self, texts: list, max_length: int = 128,
                     device: str = "cpu"):
        """Helper pour tokenizer une liste de textes."""
        enc = self.tokenizer(
            texts, padding=True, truncation=True,
            max_length=max_length, return_tensors="pt"
        )
        return enc["input_ids"].to(device), enc["attention_mask"].to(device)


# ─────────────────── Encodeur métadonnées tabulaires ─────────────────────

class MetaEncoder(nn.Module):
    """
    Encodeur pour les métadonnées tabulaires (age, sexe, position).
    
    Utilisé quand le texte complet n'est pas disponible
    (ex: NIH ChestX-ray14 avec metadata uniquement).
    
    Features attendues :
    - age_normalized : float
    - gender : 0/1
    - view_position : one-hot (PA, AP, LL)
    """
    def __init__(self, input_dim: int = 5, embed_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, embed_dim),
            nn.ReLU(),
        )
    
    def forward(self, meta):
        return self.encoder(meta)


# ─────────────────── Modèles pour comparaison ───────────────────────────

class ImageOnlyModel(nn.Module):
    """Baseline image seule - référence pour l'ablation."""
    def __init__(self, num_classes: int = 14, embed_dim: int = 256):
        super().__init__()
        self.image_encoder = ImageEncoder(embed_dim, freeze=False)
        self.head = nn.Linear(embed_dim, num_classes)
    
    def forward(self, image, **kwargs):
        img_feat = self.image_encoder(image)
        return self.head(img_feat)


class TextOnlyModel(nn.Module):
    """Baseline texte seul - pour évaluer la complémentarité."""
    def __init__(self, num_classes: int = 14, embed_dim: int = 256):
        super().__init__()
        self.text_encoder = TextEncoder(embed_dim, freeze=False)
        self.head = nn.Linear(embed_dim, num_classes)
    
    def forward(self, input_ids, attention_mask, **kwargs):
        text_feat = self.text_encoder(input_ids, attention_mask)
        return self.head(text_feat)


class LateFusionModel(nn.Module):
    """
    Modèle multimodal avec fusion tardive (late fusion).
    
    Stratégie :
    1. Encoder image -> vecteur img_feat (embed_dim)
    2. Encoder texte -> vecteur text_feat (embed_dim)
    3. Concaténer : [img_feat | text_feat] (2 * embed_dim)
    4. MLP de fusion -> logits (num_classes)
    
    Gestion des modalités manquantes :
    Si le texte est absent, on remplace text_feat par un vecteur nul.
    L'entraînement peut inclure du dropout de modalité pour rendre
    le modèle robuste aux données manquantes.
    
    Args:
        modality_dropout: proba de zeroing aléatoire d'une modalité
                          pendant l'entraînement -> robustesse
    """
    def __init__(self, num_classes: int = 14, embed_dim: int = 256,
                 modality_dropout: float = 0.1):
        super().__init__()
        self.image_encoder = ImageEncoder(embed_dim, freeze=True)
        
        if HAS_TRANSFORMERS:
            self.text_encoder = TextEncoder(embed_dim, freeze=True)
        else:
            # Fallback : encodeur de métadonnées si transformers absent
            self.text_encoder = MetaEncoder(input_dim=5, embed_dim=embed_dim)
        
        self.modality_dropout = modality_dropout
        
        # MLP de fusion
        self.fusion_head = nn.Sequential(
            nn.Linear(embed_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )
    
    def forward(self, image, input_ids=None, attention_mask=None,
                meta=None, missing_text: bool = False):
        # Encoder l'image
        img_feat = self.image_encoder(image)  # (B, embed_dim)
        
        # Encoder le texte ou les métadonnées
        if not missing_text and input_ids is not None:
            if isinstance(self.text_encoder, TextEncoder):
                text_feat = self.text_encoder(input_ids, attention_mask)
            else:
                text_feat = self.text_encoder(meta)
        else:
            # Modalité manquante -> vecteur nul
            text_feat = torch.zeros_like(img_feat)
        
        # Modality dropout pendant l'entraînement
        if self.training and self.modality_dropout > 0:
            if torch.rand(1).item() < self.modality_dropout:
                text_feat = torch.zeros_like(text_feat)
        
        # Fusion tardive : concaténation
        fused = torch.cat([img_feat, text_feat], dim=1)  # (B, 2*embed_dim)
        
        return self.fusion_head(fused)
    
    def unfreeze_encoders(self, unfreeze_img: bool = True,
                          unfreeze_text: bool = False):
        """Phase 2 : dégeler les encodeurs pour le fine-tuning bout-en-bout."""
        if unfreeze_img:
            for p in self.image_encoder.parameters():
                p.requires_grad = True
        if unfreeze_text:
            for p in self.text_encoder.parameters():
                p.requires_grad = True


if __name__ == "__main__":
    B = 2
    img = torch.randn(B, 3, 224, 224)
    
    # Image only
    model_img = ImageOnlyModel(num_classes=14)
    out = model_img(img)
    print(f"ImageOnly: {out.shape}")
    
    # Late fusion (sans texte)
    model_mm = LateFusionModel(num_classes=14)
    out = model_mm(img, missing_text=True)
    print(f"LateFusion (no text): {out.shape}")
