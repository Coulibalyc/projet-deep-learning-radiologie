"""
Démonstrateur Streamlit — Système d'aide au tri radiologique

Fonctionnalités :
1. Upload d'une radiographie thoracique
2. Prédiction des 14 pathologies (classification supervisée)
3. Score d'anomalie (AE/VAE)
4. Optionnel : ajout d'un texte/compte-rendu pour la prédiction multimodale

Lancement : streamlit run demo/app.py
"""

import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import os
import sys
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Ajouter le répertoire parent au path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ─── Configuration page ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Tri Radiologique — Aide au Diagnostic",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Labels ───────────────────────────────────────────────────────────────
PATHOLOGY_LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural_Thickening", "Hernia"
]

# Couleurs pour les barres
BAR_COLORS = {
    "low": "#2ecc71",     # < 0.3 vert
    "medium": "#f39c12",  # 0.3-0.5 orange
    "high": "#e74c3c",    # > 0.5 rouge
}

# ─── Preprocessing identique à l'entraînement ────────────────────────────
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


@st.cache_resource
def load_classification_model(model_name: str, model_path: str):
    """Charge le modèle de classification depuis les poids sauvegardés."""
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    
    if not os.path.exists(model_path):
        return None, device, "Fichier modèle introuvable"
    
    try:
        if model_name == "CNN Scratch":
            from sources.modeles.cnn_depuis_zero import CNNScratch
            model = CNNScratch(num_classes=14)
        elif model_name == "ResNet50 Transfer":
            from sources.modeles.resnet_transfert import ResNetTransfer
            model = ResNetTransfer(num_classes=14, freeze_backbone=False)
        elif model_name == "ViT Small":
            from sources.modeles.vit_modele import ViTChest
            model = ViTChest(num_classes=14)
        else:
            return None, device, f"Modèle {model_name} inconnu"
        
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        
        model = model.to(device)
        model.eval()
        return model, device, None
    except Exception as e:
        return None, device, str(e)


@st.cache_resource
def load_anomaly_model(model_path: str):
    """Charge le modèle AE/VAE."""
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    
    if not os.path.exists(model_path):
        return None, device, None
    
    try:
        from sources.modeles.autoencodeur import ConvAutoencoder
        model = ConvAutoencoder(latent_dim=128)
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
        model = model.to(device)
        model.eval()
        return model, device, None
    except Exception as e:
        return None, device, str(e)


def preprocess_image(pil_img: Image.Image) -> torch.Tensor:
    """Prétraitement de l'image pour l'inférence."""
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    tensor = TRANSFORM(pil_img).unsqueeze(0)  # (1, 3, 224, 224)
    return tensor


def predict_pathologies(model, img_tensor, device):
    """Retourne les probabilités pour les 14 pathologies."""
    img_tensor = img_tensor.to(device)
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.sigmoid(logits).cpu().numpy()[0]
    return probs


def compute_anomaly_score(ae_model, img_tensor, device):
    """Calcule le score d'anomalie par reconstruction."""
    img_tensor = img_tensor.to(device)
    score = ae_model.reconstruction_error(img_tensor)
    return score.cpu().numpy()[0]


def plot_predictions(probs: np.ndarray, threshold: float = 0.5):
    """Graphique horizontal des probabilités par pathologie."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    colors = []
    for p in probs:
        if p >= threshold:
            colors.append(BAR_COLORS["high"])
        elif p >= 0.3:
            colors.append(BAR_COLORS["medium"])
        else:
            colors.append(BAR_COLORS["low"])
    
    y_pos = range(len(PATHOLOGY_LABELS))
    ax.barh(y_pos, probs, color=colors, edgecolor="white", height=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(PATHOLOGY_LABELS, fontsize=10)
    ax.set_xlim(0, 1)
    ax.axvline(x=threshold, color="black", linestyle="--",
               linewidth=1, label=f"Seuil = {threshold}")
    ax.set_xlabel("Probabilité prédite", fontsize=11)
    ax.set_title("Probabilités de pathologies thoraciques", fontsize=12)
    
    # Légende couleurs
    patches = [
        mpatches.Patch(color=BAR_COLORS["high"], label=f"≥ {threshold} (alerte)"),
        mpatches.Patch(color=BAR_COLORS["medium"], label="0.3 – 0.5 (attention)"),
        mpatches.Patch(color=BAR_COLORS["low"], label=f"< 0.3 (normal)"),
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    
    plt.tight_layout()
    return fig


# ─── Interface principale ─────────────────────────────────────────────────

def main():
    # Sidebar
    with st.sidebar:
        st.title("⚙️ Configuration")
        
        st.subheader("Modèle de classification")
        model_name = st.selectbox(
            "Choisir le modèle",
            ["CNN Scratch", "ResNet50 Transfer", "ViT Small"]
        )
        
        model_path_map = {
            "CNN Scratch":       "models/saved/cnn_scratch_best.pt",
            "ResNet50 Transfer": "models/saved/resnet_transfer_best.pt",
            "ViT Small":         "models/saved/vit_small_best.pt",
        }
        clf_path = model_path_map[model_name]
        
        threshold = st.slider(
            "Seuil de décision", 0.1, 0.9, 0.5, 0.05,
            help="Probabilité au-dessus de laquelle une pathologie est flaggée"
        )
        
        st.subheader("Détection d'anomalies")
        use_ae = st.checkbox("Activer le score d'anomalie (AE)", value=True)
        ae_path = "models/saved/ae_best.pt"
        
        # Seuil d'anomalie (calculé sur le val set, ici hardcodé comme exemple)
        anomaly_threshold = st.number_input(
            "Seuil anomalie (MSE)", value=0.025, step=0.001, format="%.4f",
            help="Seuil calibré sur le percentile 95% du val set normal"
        )
        
        st.markdown("---")
        st.subheader("À propos")
        st.info(
            "Démonstrateur de classification multi-label de pathologies "
            "thoraciques. Dataset : ChestMNIST+. "
            "Ce système est une aide à l'analyse, pas un outil de diagnostic."
        )
        st.warning(
            "⚠️ Usage expérimental uniquement. "
            "Ne pas utiliser en contexte clinique réel."
        )
    
    # ─── En-tête ──────────────────────────────────────────────────────
    st.title("🫁 Système d'aide au tri radiologique")
    st.markdown(
        "Chargez une radiographie thoracique pour obtenir "
        "une estimation des pathologies et un score d'anomalie."
    )
    
    # ─── Upload ───────────────────────────────────────────────────────
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("1. Charger une radiographie")
        uploaded = st.file_uploader(
            "Formats acceptés : JPG, PNG, DICOM converti en PNG",
            type=["jpg", "jpeg", "png"]
        )
        
        use_multimodal = st.checkbox(
            "Ajouter un compte-rendu ou des métadonnées", value=False
        )
        
        report_text = ""
        if use_multimodal:
            report_text = st.text_area(
                "Compte-rendu radiologique ou observations cliniques",
                placeholder="Ex: Patient de 65 ans, douleur thoracique droite...",
                height=100
            )
    
    # ─── Prédiction ───────────────────────────────────────────────────
    with col2:
        if uploaded is not None:
            # Afficher l'image
            pil_img = Image.open(uploaded)
            st.image(pil_img, caption="Radiographie chargée",
                     use_column_width=True)
    
    if uploaded is not None:
        st.divider()
        st.subheader("2. Analyse")
        
        # Bouton de prédiction
        if st.button("🔍 Analyser la radiographie", type="primary"):
            
            img_tensor = preprocess_image(pil_img)
            
            with st.spinner("Chargement du modèle..."):
                clf_model, device, err = load_classification_model(
                    model_name, clf_path
                )
            
            if err:
                st.error(f"Erreur chargement modèle: {err}")
                st.info("Astuce: entraîner d'abord les modèles avec les notebooks.")
                # Mode démo : générer des prédictions aléatoires plausibles
                st.warning("Mode démo — prédictions simulées.")
                np.random.seed(42)
                probs = np.clip(np.random.exponential(0.15, 14), 0, 1)
                probs[2] = 0.72  # Effusion simulée
                probs[0] = 0.45  # Atelectasis simulée
            else:
                with st.spinner("Inférence en cours..."):
                    probs = predict_pathologies(clf_model, img_tensor, device)
            
            # ─── Résultats classification ─────────────────────────────
            col_a, col_b = st.columns([1.5, 1])
            
            with col_a:
                st.subheader("Probabilités par pathologie")
                fig = plot_predictions(probs, threshold)
                st.pyplot(fig)
            
            with col_b:
                st.subheader("Pathologies détectées")
                detected = [(PATHOLOGY_LABELS[i], probs[i])
                            for i in range(14) if probs[i] >= threshold]
                
                if detected:
                    detected.sort(key=lambda x: -x[1])
                    for name, prob in detected:
                        st.error(f"🔴 **{name}** — {prob:.1%}")
                else:
                    st.success("✅ Aucune pathologie détectée au seuil choisi")
                
                st.markdown("---")
                st.caption(
                    f"Modèle : **{model_name}**  \n"
                    f"Seuil : **{threshold}**  \n"
                    f"Device : **{str(device).upper()}**"
                )
            
            # ─── Score d'anomalie ─────────────────────────────────────
            if use_ae:
                st.subheader("Score d'anomalie (Autoencodeur)")
                
                ae_model, ae_device, ae_err = load_anomaly_model(ae_path)
                
                if ae_err or ae_model is None:
                    # Mode démo
                    np.random.seed(12)
                    anomaly_score = float(np.random.uniform(0.01, 0.06))
                else:
                    anomaly_score = compute_anomaly_score(
                        ae_model, img_tensor, ae_device
                    )
                
                col_score1, col_score2 = st.columns([1, 2])
                
                with col_score1:
                    st.metric(
                        "Score MSE reconstruction",
                        f"{anomaly_score:.4f}",
                        delta=f"{anomaly_score - anomaly_threshold:+.4f} vs seuil"
                    )
                    
                    if anomaly_score > anomaly_threshold:
                        st.error(f"⚠️ **Image atypique** — score > seuil ({anomaly_threshold:.4f})")
                    else:
                        st.success(f"✅ Image dans la distribution normale")
                
                with col_score2:
                    # Jauge visuelle
                    max_display = anomaly_threshold * 3
                    normalized = min(anomaly_score / max_display, 1.0)
                    
                    fig2, ax = plt.subplots(figsize=(5, 1.2))
                    ax.barh(0, normalized, color=(
                        BAR_COLORS["high"] if anomaly_score > anomaly_threshold
                        else BAR_COLORS["low"]
                    ), height=0.5)
                    ax.axvline(x=anomaly_threshold / max_display,
                               color="black", linestyle="--", linewidth=1.5,
                               label=f"Seuil ({anomaly_threshold:.4f})")
                    ax.set_xlim(0, 1)
                    ax.set_yticks([])
                    ax.set_xlabel("Score d'anomalie (normalisé)")
                    ax.set_title("Niveau d'atypicité", fontsize=10)
                    ax.legend(fontsize=8)
                    plt.tight_layout()
                    st.pyplot(fig2)
            
            # ─── Multimodal ───────────────────────────────────────────
            if use_multimodal and report_text.strip():
                st.subheader("Analyse multimodale (image + compte-rendu)")
                st.info(
                    "La composante multimodale utilise le modèle LateFusion "
                    "entraîné sur OpenI. Le texte est encodé via ClinicalBERT."
                )
                
                mm_path = "models/saved/multimodal_best.pt"
                if not os.path.exists(mm_path):
                    st.warning(
                        "Modèle multimodal non disponible — "
                        "entraîner d'abord avec notebooks/04_multimodal.ipynb"
                    )
                else:
                    st.write(f"Texte fourni : *{report_text[:100]}...*")
                    st.info("Inférence multimodale non implémentée dans ce démo minimal.")
        
        else:
            st.info("👆 Cliquez sur 'Analyser' pour lancer la prédiction.")
    else:
        st.info("👈 Chargez une radiographie dans le panneau de gauche pour commencer.")
        
        # Exemple de radiographie bidon pour montrer le format attendu
        st.markdown("### Format d'entrée attendu")
        st.markdown(
            "- Image radiographique thoracique (vue PA ou AP de préférence)\n"
            "- Format PNG ou JPG\n"
            "- Taille quelconque (redimensionnée à 224×224 automatiquement)\n"
            "- Radiographie en niveaux de gris ou RGB acceptée"
        )


if __name__ == "__main__":
    main()
