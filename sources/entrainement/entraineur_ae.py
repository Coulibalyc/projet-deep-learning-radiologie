"""
Entraînement AE/VAE — compatible MPS (Apple Silicon), CUDA, CPU.
"""

import os
import torch
import numpy as np
from tqdm import tqdm
import mlflow
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sources.utilitaires.peripherique import get_device, get_device_info


def train_ae_epoch(model, loader, optimizer, device, model_type="ae"):
    model.train()
    total_loss = 0.0
    total_recon = 0.0
    total_kl = 0.0

    for batch in tqdm(loader, desc="AE Train", leave=False):
        imgs = batch[0].to(device)
        optimizer.zero_grad()

        if model_type == "vae":
            x_recon, mu, log_var = model(imgs)
            loss, recon_l, kl_l = model.loss_function(imgs, x_recon, mu, log_var)
            total_recon += recon_l.item()
            total_kl += kl_l.item()
        else:
            import torch.nn.functional as F
            x_recon, _ = model(imgs)
            loss = F.mse_loss(x_recon, imgs)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    n = len(loader)
    return total_loss / n, total_recon / n, total_kl / n


def train_autoencoder(model, normal_loader, val_loader, config: dict,
                      model_type: str = "ae", save_dir: str = "models/saved"):
    device = get_device()
    print(f"[AE/VAE] Device: {get_device_info(device)}")
    model = model.to(device)
    os.makedirs(save_dir, exist_ok=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.get("lr", 1e-4), weight_decay=1e-5
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.get("epochs", 50)
    )

    best_val_loss = float("inf")
    model_path = os.path.join(save_dir, f"{model_type}_best.pt")

    mlflow.set_experiment("chest_xray_anomaly_detection")

    mlflow.end_run()  # fermer tout run actif avant d'en démarrer un nouveau
    with mlflow.start_run(run_name=f"{model_type}_latent{config.get('latent_dim', 128)}"):
        mlflow.log_params({
            "model_type":  model_type,
            "latent_dim":  config.get("latent_dim", 128),
            "lr":          config.get("lr", 1e-4),
            "epochs":      config.get("epochs", 50),
            "beta":        config.get("beta", 2.0) if model_type == "vae" else "N/A",
            "device":      device.type,
        })

        for epoch in range(1, config.get("epochs", 50) + 1):
            train_loss, recon_l, kl_l = train_ae_epoch(
                model, normal_loader, optimizer, device, model_type
            )

            model.eval()
            val_losses = []
            with torch.no_grad():
                for batch in val_loader:
                    imgs = batch[0].to(device)
                    if model_type == "vae":
                        x_recon, mu, lv = model(imgs)
                        l, _, _ = model.loss_function(imgs, x_recon, mu, lv)
                    else:
                        import torch.nn.functional as F
                        x_recon, _ = model(imgs)
                        l = F.mse_loss(x_recon, imgs)
                    val_losses.append(l.item())
            val_loss = np.mean(val_losses)

            scheduler.step()

            print(f"Epoch {epoch:03d} | Train: {train_loss:.4f} | Val: {val_loss:.4f}"
                  + (f" | KL: {kl_l:.4f}" if model_type == "vae" else ""))

            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_loss":   val_loss,
                "kl_loss":    kl_l,
            }, step=epoch)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), model_path)

        mlflow.log_artifact(model_path)
        print(f"[AE/VAE] Meilleure val loss: {best_val_loss:.4f}")

    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
    return model
