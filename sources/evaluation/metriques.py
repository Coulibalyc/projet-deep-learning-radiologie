"""
Métriques d'évaluation pour la classification multi-label médicale.

Pour les classes déséquilibrées, les métriques classiques (accuracy)
sont inadaptées. On utilise :
- AUC-ROC par classe + macro
- F1-score avec seuil optimisé par classe
- Precision/Recall par classe
- Courbes ROC et Precision-Recall

Ces métriques sont recommandées dans le challenge CheXpert et la 
littérature sur la classification de radiographies.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    roc_curve, precision_recall_curve, average_precision_score,
    multilabel_confusion_matrix
)
import mlflow
import pandas as pd


PATHOLOGY_LABELS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax",
    "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural_Thickening", "Hernia"
]


def compute_all_metrics(y_true: np.ndarray, y_pred_proba: np.ndarray,
                         threshold: float = 0.5):
    """
    Calcule toutes les métriques pour la classification multi-label.
    
    Args:
        y_true: labels binaires (N, num_classes)
        y_pred_proba: probabilités prédites (N, num_classes)
        threshold: seuil de binarisation pour F1/Precision/Recall
    
    Returns:
        dict avec toutes les métriques
    """
    y_pred_bin = (y_pred_proba >= threshold).astype(int)
    num_classes = y_true.shape[1]
    
    metrics = {}
    
    # ─── AUC-ROC par classe ───────────────────────────────────────────
    auc_per_class = []
    for i in range(num_classes):
        # Ignorer les classes sans positif dans y_true
        if y_true[:, i].sum() == 0 or y_true[:, i].sum() == len(y_true):
            auc_per_class.append(float("nan"))
        else:
            auc_per_class.append(
                roc_auc_score(y_true[:, i], y_pred_proba[:, i])
            )
    
    valid_aucs = [a for a in auc_per_class if not np.isnan(a)]
    metrics["auc_macro"] = np.mean(valid_aucs)
    metrics["auc_per_class"] = dict(zip(PATHOLOGY_LABELS[:num_classes], auc_per_class))
    
    # ─── F1, Precision, Recall ────────────────────────────────────────
    metrics["f1_macro"] = f1_score(y_true, y_pred_bin, average="macro",
                                    zero_division=0)
    metrics["f1_micro"] = f1_score(y_true, y_pred_bin, average="micro",
                                    zero_division=0)
    metrics["precision_macro"] = precision_score(y_true, y_pred_bin,
                                                   average="macro", zero_division=0)
    metrics["recall_macro"] = recall_score(y_true, y_pred_bin,
                                            average="macro", zero_division=0)
    
    # Par classe
    f1_per_class = f1_score(y_true, y_pred_bin, average=None, zero_division=0)
    metrics["f1_per_class"] = dict(zip(PATHOLOGY_LABELS[:num_classes], f1_per_class))
    
    # ─── Average Precision (mAP) ──────────────────────────────────────
    ap_per_class = []
    for i in range(num_classes):
        if y_true[:, i].sum() > 0:
            ap_per_class.append(
                average_precision_score(y_true[:, i], y_pred_proba[:, i])
            )
    metrics["mAP"] = np.mean(ap_per_class)
    
    return metrics


def print_metrics_table(metrics: dict, model_name: str = "Model"):
    """Affiche un tableau récapitulatif des métriques."""
    print(f"\n{'='*60}")
    print(f"  Résultats : {model_name}")
    print(f"{'='*60}")
    print(f"  AUC macro   : {metrics['auc_macro']:.4f}")
    print(f"  F1 macro    : {metrics['f1_macro']:.4f}")
    print(f"  F1 micro    : {metrics['f1_micro']:.4f}")
    print(f"  Précision   : {metrics['precision_macro']:.4f}")
    print(f"  Rappel      : {metrics['recall_macro']:.4f}")
    print(f"  mAP         : {metrics['mAP']:.4f}")
    print(f"\n  AUC par classe :")
    for cls, auc in metrics["auc_per_class"].items():
        flag = "  " if not np.isnan(auc) else "N/A"
        val = f"{auc:.4f}" if not np.isnan(auc) else "  N/A"
        print(f"    {cls:<22}: {val}")
    print(f"{'='*60}\n")


def plot_roc_curves(y_true: np.ndarray, y_pred_proba: np.ndarray,
                    model_name: str = "", save_path: str = None):
    """
    Trace les courbes ROC pour chaque classe + courbe macro.
    """
    num_classes = y_true.shape[1]
    labels = PATHOLOGY_LABELS[:num_classes]
    
    fig, axes = plt.subplots(3, 5, figsize=(18, 10))
    axes = axes.flatten()
    
    all_aucs = []
    for i, (ax, label) in enumerate(zip(axes, labels)):
        if y_true[:, i].sum() == 0:
            ax.text(0.5, 0.5, "Pas de\npositifs", ha="center", va="center",
                    transform=ax.transAxes, fontsize=9, color="gray")
            ax.set_title(label, fontsize=9)
            continue
        
        fpr, tpr, _ = roc_curve(y_true[:, i], y_pred_proba[:, i])
        auc = roc_auc_score(y_true[:, i], y_pred_proba[:, i])
        all_aucs.append(auc)
        
        ax.plot(fpr, tpr, lw=1.5, color="steelblue",
                label=f"AUC = {auc:.3f}")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.set_title(f"{label}\n(AUC={auc:.3f})", fontsize=8)
        ax.set_xlabel("FPR", fontsize=7)
        ax.set_ylabel("TPR", fontsize=7)
        ax.tick_params(labelsize=7)
    
    # Supprimer les axes en trop
    for j in range(len(labels), len(axes)):
        axes[j].set_visible(False)
    
    plt.suptitle(f"Courbes ROC par classe — {model_name}\n"
                 f"AUC macro = {np.mean(all_aucs):.4f}", fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        mlflow.log_artifact(save_path)
    plt.show()


def plot_confusion_matrices(y_true: np.ndarray, y_pred_proba: np.ndarray,
                             threshold: float = 0.5, save_path: str = None):
    """
    Matrices de confusion agrégées pour les 14 classes.
    On affiche TN, FP, FN, TP normalisés.
    """
    y_pred_bin = (y_pred_proba >= threshold).astype(int)
    cms = multilabel_confusion_matrix(y_true, y_pred_bin)
    
    labels = PATHOLOGY_LABELS[:y_true.shape[1]]
    n = len(labels)
    cols = 7
    rows = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.2))
    axes = axes.flatten()
    
    for i, (cm, label) in enumerate(zip(cms, labels)):
        # Normaliser
        cm_norm = cm.astype(float)
        row_sums = cm_norm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_norm = cm_norm / row_sums
        
        sns.heatmap(cm_norm, annot=True, fmt=".2f", ax=axes[i],
                    cmap="Blues", cbar=False,
                    xticklabels=["Préd 0", "Préd 1"],
                    yticklabels=["Vrai 0", "Vrai 1"])
        axes[i].set_title(label, fontsize=8)
        axes[i].tick_params(labelsize=7)
    
    for j in range(n, len(axes)):
        axes[j].set_visible(False)
    
    plt.suptitle("Matrices de confusion normalisées par classe", fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        mlflow.log_artifact(save_path)
    plt.show()


def compare_models(results: dict, save_path: str = None):
    """
    Compare plusieurs modèles sur leurs métriques clés.
    
    Args:
        results: dict {nom_modele: metrics_dict}
    """
    model_names = list(results.keys())
    auc_values  = [results[m]["auc_macro"] for m in model_names]
    f1_values   = [results[m]["f1_macro"]  for m in model_names]
    map_values  = [results[m]["mAP"]       for m in model_names]
    
    x = np.arange(len(model_names))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, auc_values, width, label="AUC macro", color="steelblue")
    ax.bar(x,         f1_values,  width, label="F1 macro",  color="coral")
    ax.bar(x + width, map_values, width, label="mAP",       color="mediumseagreen")
    
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Comparaison des modèles — Métriques principales")
    ax.legend()
    ax.grid(axis="y", alpha=0.4)
    
    # Annoter les valeurs
    for i, (auc, f1, mAP) in enumerate(zip(auc_values, f1_values, map_values)):
        ax.text(i - width, auc + 0.01, f"{auc:.3f}", ha="center", fontsize=8)
        ax.text(i, f1 + 0.01, f"{f1:.3f}", ha="center", fontsize=8)
        ax.text(i + width, mAP + 0.01, f"{mAP:.3f}", ha="center", fontsize=8)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        mlflow.log_artifact(save_path)
    plt.show()
    
    # Tableau récapitulatif
    df = pd.DataFrame(results).T[["auc_macro", "f1_macro", "mAP",
                                   "precision_macro", "recall_macro"]]
    df.columns = ["AUC macro", "F1 macro", "mAP", "Précision", "Rappel"]
    df = df.round(4)
    print("\nTableau comparatif des modèles :")
    print(df.to_string())
    return df
