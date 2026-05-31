"""
Chargement et préparation du dataset ChestMNIST+
Utilise la librairie medmnist pour accéder aux données directement.

Note: on traite le problème en multi-label classification.
Chaque image peut avoir plusieurs pathologies actives simultanément.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
import medmnist
from medmnist import ChestMNIST
import matplotlib.pyplot as plt
import seaborn as sns


# Labels des 14 pathologies du dataset
PATHOLOGY_LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural_Thickening", "Hernia"
]

NUM_CLASSES = len(PATHOLOGY_LABELS)  # 14


def get_transforms(split: str, image_size: int = 224):
    """
    Retourne les transformations adaptées selon le split.
    Pour le train : augmentation + normalisation.
    Pour val/test : juste resize + normalisation.
    
    J'ai choisi les stats de normalisation d'ImageNet car on fait du
    transfer learning avec des modèles pré-entraînés dessus.
    """
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    if split == "train":
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])


def load_chestmnist(image_size: int = 224, batch_size: int = 32,
                    use_weighted_sampler: bool = True, num_workers: int = 4):
    """
    Charge les splits train/val/test de ChestMNIST+.
    
    Params:
        image_size: résolution des images (64, 128 ou 224)
        batch_size: taille des batches
        use_weighted_sampler: si True, sur-échantillonne les classes rares
        num_workers: workers pour le DataLoader
    
    Returns:
        dict avec les DataLoaders et quelques infos utiles
    """
    download = True  # premier lancement -> téléchargement automatique

    datasets = {}
    for split in ["train", "val", "test"]:
        tfm = get_transforms(split, image_size)
        datasets[split] = ChestMNIST(
            split=split,
            transform=tfm,
            download=download,
            size=image_size,
            as_rgb=True  # on convertit en RGB pour compatibilité ResNet/ViT
        )
    
    print(f"[Dataset] Train: {len(datasets['train'])} | "
          f"Val: {len(datasets['val'])} | Test: {len(datasets['test'])}")
    print(f"[Dataset] Classes: {NUM_CLASSES} | Image size: {image_size}x{image_size}")

    # Sampler pondéré pour atténuer le déséquilibre des classes
    # On calcule le poids inverse de la fréquence de chaque sample
    train_loader_kwargs = {}
    if use_weighted_sampler:
        labels = datasets["train"].labels  # shape (N, 14)
        # Pour multi-label, on utilise la somme des labels comme proxy de "rareté"
        # un sample "no finding" a label_sum=0, on lui donne un poids moyen
        label_sums = labels.sum(axis=1)
        label_sums = np.where(label_sums == 0, 0.5, label_sums)  # éviter div/0
        weights = 1.0 / label_sums
        weights = torch.FloatTensor(weights)
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
        train_loader_kwargs["sampler"] = sampler
        train_loader_kwargs["shuffle"] = False
    else:
        train_loader_kwargs["shuffle"] = True

    # pin_memory uniquement sur CUDA (MPS ne le supporte pas)
    pin = torch.cuda.is_available()

    loaders = {
        "train": DataLoader(
            datasets["train"], batch_size=batch_size,
            num_workers=num_workers, pin_memory=pin,
            **train_loader_kwargs
        ),
        "val": DataLoader(
            datasets["val"], batch_size=batch_size,
            shuffle=False, num_workers=num_workers, pin_memory=pin
        ),
        "test": DataLoader(
            datasets["test"], batch_size=batch_size,
            shuffle=False, num_workers=num_workers, pin_memory=pin
        ),
    }
    
    return loaders, datasets


def compute_pos_weights(labels: np.ndarray) -> torch.Tensor:
    """
    Calcule les pos_weight pour la BCEWithLogitsLoss.
    pos_weight[i] = nb_negatifs[i] / nb_positifs[i]
    
    Ça permet de compenser le déséquilibre des classes dans la loss.
    Ref: https://pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html
    """
    n_pos = labels.sum(axis=0)
    n_neg = labels.shape[0] - n_pos
    # éviter division par zéro pour les classes sans positif
    pos_weight = n_neg / (n_pos + 1e-6)
    return torch.FloatTensor(pos_weight)


def plot_label_distribution(labels: np.ndarray, save_path: str = None):
    """
    Visualise la distribution des labels dans le dataset.
    Utile pour l'analyse exploratoire.
    """
    counts = labels.sum(axis=0)
    
    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(PATHOLOGY_LABELS, counts, color="steelblue", edgecolor="white")
    ax.set_xlabel("Pathologie")
    ax.set_ylabel("Nombre d'images positives")
    ax.set_title("Distribution des labels dans ChestMNIST+ (train)")
    ax.set_xticklabels(PATHOLOGY_LABELS, rotation=45, ha="right")
    
    # annoter les barres
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                str(int(count)), ha="center", va="bottom", fontsize=8)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_cooccurrence_matrix(labels: np.ndarray, save_path: str = None):
    """
    Matrice de co-occurrence des pathologies.
    Aide à comprendre quelles pathologies apparaissent ensemble.
    """
    n = labels.shape[1]
    cooc = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            cooc[i, j] = np.logical_and(labels[:, i], labels[:, j]).sum()
    
    # normaliser par la diagonale (co-occurrence relative)
    diag = np.diag(cooc).copy()
    diag[diag == 0] = 1
    cooc_norm = cooc / diag[:, None]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cooc_norm, xticklabels=PATHOLOGY_LABELS,
                yticklabels=PATHOLOGY_LABELS, annot=False,
                cmap="YlOrRd", ax=ax, linewidths=0.5)
    ax.set_title("Matrice de co-occurrence normalisée des pathologies")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
