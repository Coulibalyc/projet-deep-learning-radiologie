"""
Boucle d'entraînement générique pour tous les modèles de classification.
Intègre MLflow pour le tracking des expériences.

Compatible Mac (MPS), NVIDIA (CUDA) et CPU.
"""

import os
import time
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import mlflow
import mlflow.pytorch
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sources.utilitaires.peripherique import get_device, get_device_info, supports_amp


class EarlyStopping:
    def __init__(self, patience: int = 10, delta: float = 1e-4, mode: str = "max"):
        self.patience = patience
        self.delta = delta
        self.mode = mode
        self.counter = 0
        self.best_value = None
        self.stop = False

    def __call__(self, value: float):
        if self.best_value is None:
            self.best_value = value
        elif self._is_improvement(value):
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True

    def _is_improvement(self, value):
        if self.mode == "max":
            return value > self.best_value + self.delta
        else:
            return value < self.best_value - self.delta


def train_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    for batch in tqdm(loader, desc="Train", leave=False):
        imgs, labels = batch[0].to(device), batch[1].float().to(device)
        optimizer.zero_grad()

        if scaler is not None:  # CUDA AMP uniquement
            with torch.cuda.amp.autocast():
                logits = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds = torch.sigmoid(logits).detach().cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    avg_loss = total_loss / len(loader.dataset)

    try:
        auc = roc_auc_score(all_labels, all_preds, average="macro")
    except ValueError:
        auc = 0.0

    return avg_loss, auc


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    for batch in tqdm(loader, desc="Eval", leave=False):
        imgs, labels = batch[0].to(device), batch[1].float().to(device)
        logits = model(imgs)
        loss = criterion(logits, labels)

        total_loss += loss.item() * imgs.size(0)
        preds = torch.sigmoid(logits).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    avg_loss = total_loss / len(loader.dataset)

    try:
        auc = roc_auc_score(all_labels, all_preds, average="macro")
    except ValueError:
        auc = 0.0

    return avg_loss, auc, all_preds, all_labels


def train_model(model, loaders, config: dict, save_dir: str = "models/saved"):
    device = get_device()
    print(f"[Train] Device: {get_device_info(device)}")
    model = model.to(device)

    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, f"{config['model_name']}_best.pt")

    pos_weight = config.get("pos_weight", None)
    if pos_weight is not None:
        pos_weight = pos_weight.to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config["lr"], weight_decay=config.get("weight_decay", 1e-4)
    )

    scheduler_name = config.get("scheduler", "cosine")
    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config["epochs"], eta_min=1e-6
        )
    elif scheduler_name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3, verbose=True
        )
    else:
        scheduler = None

    # AMP seulement sur CUDA — pas supporté sur MPS
    use_amp = config.get("use_amp", True) and supports_amp(device)
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    if not use_amp and device.type != "cpu":
        print(f"[Train] AMP désactivé sur {device.type} (non supporté)")

    early_stop = EarlyStopping(patience=config.get("patience", 10), mode="max")
    best_val_auc = 0.0

    mlflow.set_experiment("chest_xray_classification")

    mlflow.end_run()  # fermer tout run actif avant d'en démarrer un nouveau
    with mlflow.start_run(run_name=config["model_name"]):
        mlflow.log_params({
            "model_name":   config["model_name"],
            "lr":           config["lr"],
            "epochs":       config["epochs"],
            "batch_size":   config.get("batch_size", "?"),
            "optimizer":    "AdamW",
            "scheduler":    scheduler_name,
            "weight_decay": config.get("weight_decay", 1e-4),
            "device":       device.type,
            "use_amp":      use_amp,
            "patience":     config.get("patience", 10),
            "image_size":   config.get("image_size", 224),
        })

        start_time = time.time()

        for epoch in range(1, config["epochs"] + 1):
            train_loss, train_auc = train_epoch(
                model, loaders["train"], criterion, optimizer, device, scaler
            )
            val_loss, val_auc, _, _ = eval_epoch(
                model, loaders["val"], criterion, device
            )

            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_auc)
                else:
                    scheduler.step()

            current_lr = optimizer.param_groups[0]["lr"]

            print(f"Epoch {epoch:03d}/{config['epochs']} | "
                  f"Train Loss: {train_loss:.4f} | Train AUC: {train_auc:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f} | "
                  f"LR: {current_lr:.2e}")

            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_auc":  train_auc,
                "val_loss":   val_loss,
                "val_auc":    val_auc,
                "lr":         current_lr,
            }, step=epoch)

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                torch.save({
                    "epoch":             epoch,
                    "model_state_dict":  model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_auc":           val_auc,
                    "config":            config,
                }, model_path)
                print(f"  -> Meilleur modèle sauvegardé (AUC val = {val_auc:.4f})")

            early_stop(val_auc)
            if early_stop.stop:
                print(f"[EarlyStopping] Arrêt à l'époque {epoch}")
                break

        total_time = time.time() - start_time

        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

        test_loss, test_auc, test_preds, test_labels = eval_epoch(
            model, loaders["test"], criterion, device
        )

        print(f"\n[Test] Loss: {test_loss:.4f} | AUC: {test_auc:.4f}")

        mlflow.log_metrics({
            "test_loss":        test_loss,
            "test_auc":         test_auc,
            "best_val_auc":     best_val_auc,
            "training_time_min": total_time / 60,
        })

        try:
            mlflow.pytorch.log_model(model, f"model_{config['model_name']}")
            mlflow.log_artifact(model_path)
        except Exception as e:
            print(f"[MLflow] Warning log_model ignoré: {e}")

        print(f"[Train] Terminé en {total_time/60:.1f} min | Best AUC val: {best_val_auc:.4f}")

    return model, test_preds, test_labels, best_val_auc
