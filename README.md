# Système d'aide au tri radiologique — Master Data & IA

Projet de fin de cursus Master Data & Intelligence Artificielle.  
Classification multi-label de 14 pathologies thoraciques sur le dataset **ChestMNIST+** (MedMNIST, 112 000 radiographies).  
Trois architectures supervisées comparées + détection d'anomalies par autoencodeur, le tout tracé via MLflow.

---

## Résultats obtenus

| Modèle | AUC macro (test) | Remarques |
|--------|-----------------|-----------|
| CNN from scratch | **0.7166** | Baseline — 4 blocs conv, ~1.4 M params |
| ResNet50 Transfer | 0.6710 | Fine-tuning en 2 phases (backbone + layer4) |
| ViT-Small | 0.6983 | vit_small_patch16_224, img_size=64, ~22 M params |
| Autoencodeur (AE) | 0.5236 | Détection d'anomalies — AUC normal vs pathologique |

> Entraînement sur Mac M5 (MPS) — IMAGE_SIZE=64, BATCH_SIZE=128

---

## Structure du projet

```
projet_radiology/
├── cahiers/
│   ├── 01_Analyse_exploratoire.ipynb   # EDA, distribution labels, co-occurrence
│   ├── 02_Modeles_supervises.ipynb     # CNN / ResNet / ViT — entraînement & éval
│   └── 03_Detection_anomalies.ipynb    # AE / VAE — détection d'anomalies
├── sources/
│   ├── preprocessing/
│   │   └── donnees.py                  # Chargement ChestMNIST+, transforms, sampler
│   ├── modeles/
│   │   ├── cnn_depuis_zero.py          # CNN 4 blocs from scratch
│   │   ├── resnet_transfert.py         # ResNet50 transfer learning
│   │   ├── vit_modele.py               # ViT-Small (timm), compatible img_size variable
│   │   ├── autoencodeur.py             # ConvAE + VAE pour anomalie
│   │   └── multimodal.py               # Late fusion image + texte (ClinicalBERT)
│   ├── entrainement/
│   │   ├── entraineur.py               # Boucle générique + MLflow + EarlyStopping
│   │   └── entraineur_ae.py            # Boucle AE/VAE
│   ├── evaluation/
│   │   └── metriques.py                # AUC, F1, mAP, courbes ROC, matrices confusion
│   └── utilitaires/
│       └── peripherique.py             # Détection MPS / CUDA / CPU
├── demonstrateur/
│   └── application.py                  # Interface Streamlit (upload radio → prédiction)
├── modeles_sauvegardes/
│   └── saved/                          # Poids .pt sauvegardés après entraînement
├── rapports/
│   └── rapport_deep_learning.docx      # Rapport écrit du projet
├── mlflow_runs/                        # Expériences MLflow (ignoré par git)
├── data/                               # Données téléchargées automatiquement
├── requirements.txt
└── README.md
```

---

## Installation — Mac M5 (Apple Silicon)

```bash
# 1. Cloner le dépôt
git clone https://github.com/<votre-username>/projet-deep-learning-radiologie.git
cd projet-deep-learning-radiologie

# 2. Créer l'environnement virtuel
python3 -m venv venv
source venv/bin/activate

# 3. Installer PyTorch (MPS natif sur Apple Silicon)
pip install torch torchvision

# 4. Installer les dépendances
pip install -r requirements.txt
```

### Vérifier MPS

```python
import torch
print(torch.backends.mps.is_available())  # doit afficher True sur M1/M2/M3/M4/M5
```

---

## Lancer les cahiers Jupyter

```bash
source venv/bin/activate
jupyter lab
```

Ouvrir dans l'ordre depuis `cahiers/` :

1. `01_Analyse_exploratoire.ipynb` — statistiques, visualisations, co-occurrence
2. `02_Modeles_supervises.ipynb` — entraînement CNN / ResNet / ViT (~45-60 min sur M5)
3. `03_Detection_anomalies.ipynb` — AE / VAE, seuil d'anomalie, AUC-ROC

> Sélectionner le kernel `venv` dans VS Code ou JupyterLab avant de lancer.

---

## Suivi des expériences — MLflow

```bash
source venv/bin/activate
mlflow ui --backend-store-uri ./mlflow_runs
```

Ouvrir [http://localhost:5000](http://localhost:5000) pour visualiser les courbes de loss, AUC et hyperparamètres de chaque run.

---

## Démonstrateur Streamlit

```bash
source venv/bin/activate
streamlit run demonstrateur/application.py
```

Permet d'uploader une radiographie thoracique et d'obtenir :
- Les probabilités pour les 14 pathologies (modèle supervisé)
- Un score d'anomalie MSE (autoencodeur)

> Les modèles doivent avoir été entraînés au préalable (cahier 02 et 03).

---

## Notes techniques

- **MPS** : AMP (Automatic Mixed Precision) désactivé automatiquement sur MPS (non supporté), `pin_memory=False` sur MPS.
- **ViT** : `timm.create_model` appelé avec `img_size=64` pour adapter les embeddings positionnels à la résolution d'entraînement.
- **Autoencodeur** : architecture 5 blocs conv stride=2 ; pour 64×64 la dim aplatie est `512×2×2=2048` (et non 25088 pour 224×224).
- **MLflow** : `mlflow.end_run()` appelé avant chaque `start_run` pour éviter les conflits de runs actifs.
