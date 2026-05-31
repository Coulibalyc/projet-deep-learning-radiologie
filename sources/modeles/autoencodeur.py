"""
Autoencodeur convolutionnel (AE) et Autoencodeur Variationnel (VAE)
pour la détection d'anomalies dans les radiographies thoraciques.

Principe de détection d'anomalies :
- Entraîner l'AE uniquement sur des images "normales" (no finding)
- A l'inférence : l'AE reconstruit bien les normales,
  mais mal les images atypiques/pathologiques
- Score d'anomalie = erreur de reconstruction (MSE pixel)

Pour le VAE, on peut aussi utiliser la densité dans l'espace latent
(via le terme KL) comme signal d'anomalie supplémentaire.

Protocole :
- Train AE : samples "no finding" du train set
- Seuil : percentile 95 de l'erreur de reconstruction sur le val set normal
- Evaluation : AUC-ROC sur (normal vs. toute pathologie)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt


# ─────────────────────────────── AE ───────────────────────────────────────

class AEEncoder(nn.Module):
    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            # 64 -> 32
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.LeakyReLU(0.2),

            # 32 -> 16
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.LeakyReLU(0.2),

            # 16 -> 8
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.2),

            # 8 -> 4
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.LeakyReLU(0.2),

            # 4 -> 2
            nn.Conv2d(256, 512, 4, stride=2, padding=1),
            nn.BatchNorm2d(512), nn.LeakyReLU(0.2),
        )
        # 2x2x512 = 2048
        self.fc = nn.Linear(512 * 2 * 2, latent_dim)
    
    def forward(self, x):
        h = self.encoder(x)
        h = h.flatten(1)
        return self.fc(h)


class AEDecoder(nn.Module):
    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 512 * 2 * 2)

        self.decoder = nn.Sequential(
            # 2 -> 4
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(),

            # 4 -> 8
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),

            # 8 -> 16
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),

            # 16 -> 32
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(),

            # 32 -> 64
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),
            nn.Sigmoid(),  # sortie dans [0, 1]
        )

    def forward(self, z):
        h = self.fc(z).view(-1, 512, 2, 2)
        return self.decoder(h)


class ConvAutoencoder(nn.Module):
    """
    Autoencodeur convolutionnel pour détection d'anomalies.
    
    L'idée clé : entraîner uniquement sur des cas normaux.
    Le modèle apprend à reconstruire la "normalité".
    Pour une image pathologique, la reconstruction sera mauvaise
    -> forte erreur de reconstruction = score d'anomalie élevé.
    
    Args:
        latent_dim: dimension de l'espace latent
    """
    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.encoder = AEEncoder(latent_dim)
        self.decoder = AEDecoder(latent_dim)
        self.latent_dim = latent_dim
    
    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon, z
    
    def reconstruction_error(self, x, reduction: str = "mean"):
        """
        Calcule l'erreur de reconstruction MSE pixel.
        C'est notre score d'anomalie.
        """
        with torch.no_grad():
            x_recon, _ = self.forward(x)
            # MSE par image
            err = F.mse_loss(x_recon, x, reduction="none")
            err = err.mean(dim=[1, 2, 3])  # (B,)
        return err


# ─────────────────────────────── VAE ──────────────────────────────────────

class VAEEncoder(nn.Module):
    """
    Encodeur VAE : produit mu et log_var au lieu d'un z fixe.
    Le paramètre de reparamétrisation permet le backprop.
    """
    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.LeakyReLU(0.2),
            
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.LeakyReLU(0.2),
            
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.LeakyReLU(0.2),
            
            nn.Conv2d(256, 512, 4, stride=2, padding=1),
            nn.BatchNorm2d(512), nn.LeakyReLU(0.2),
        )
        flat_dim = 512 * 2 * 2
        self.fc_mu = nn.Linear(flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(flat_dim, latent_dim)
    
    def forward(self, x):
        h = self.conv_layers(x).flatten(1)
        mu = self.fc_mu(h)
        log_var = self.fc_logvar(h)
        return mu, log_var


class VAE(nn.Module):
    """
    Variational Autoencoder pour la détection d'anomalies.
    
    Loss = reconstruction_loss + beta * KL_divergence
    
    Le terme KL contraint l'espace latent à être proche d'une
    gaussienne standard N(0,I). Les images atypiques auront
    une représentation latente éloignée de cette gaussienne
    -> on peut utiliser le score KL aussi comme signal d'anomalie.
    
    beta-VAE (beta > 1) force un espace latent plus structuré.
    On utilise beta=2 pour encourager le disentanglement.
    """
    def __init__(self, latent_dim: int = 128, beta: float = 2.0):
        super().__init__()
        self.encoder = VAEEncoder(latent_dim)
        self.decoder = AEDecoder(latent_dim)  # même décodeur que AE
        self.latent_dim = latent_dim
        self.beta = beta
    
    def reparameterize(self, mu, log_var):
        """
        Astuce de reparamétrisation : z = mu + eps * std
        eps ~ N(0, I) -> gradient peut passer par mu et log_var
        """
        if self.training:
            std = torch.exp(0.5 * log_var)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu  # à l'inférence, on utilise la moyenne
    
    def forward(self, x):
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        x_recon = self.decoder(z)
        return x_recon, mu, log_var
    
    def loss_function(self, x, x_recon, mu, log_var):
        """
        ELBO loss = reconstruction + beta * KL
        
        recon_loss : MSE (ou BCE si images normalisées [0,1])
        kl_loss : -0.5 * sum(1 + log_var - mu^2 - exp(log_var))
        """
        # Reconstruction loss (MSE)
        recon_loss = F.mse_loss(x_recon, x, reduction="sum") / x.shape[0]
        
        # KL divergence vs N(0, I)
        kl_loss = -0.5 * torch.sum(
            1 + log_var - mu.pow(2) - log_var.exp()
        ) / x.shape[0]
        
        total_loss = recon_loss + self.beta * kl_loss
        return total_loss, recon_loss, kl_loss
    
    def anomaly_score(self, x):
        """
        Score d'anomalie combinant reconstruction et distance latente.
        On utilise MSE reconstruction + terme KL comme proxy d'anomalie.
        """
        with torch.no_grad():
            x_recon, mu, log_var = self.forward(x)
            
            # Erreur de reconstruction par image
            recon_err = F.mse_loss(x_recon, x, reduction="none")
            recon_err = recon_err.mean(dim=[1, 2, 3])
            
            # Score KL par image (distance à l'origine de l'espace latent)
            kl_score = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())
            kl_score = kl_score.sum(dim=1)
            
            # Score combiné (normalisé empiriquement)
            score = recon_err + 0.01 * kl_score
        return score


# ─────────────────────── Utilitaires ──────────────────────────────────────

def find_anomaly_threshold(model, normal_loader, percentile: float = 95.0,
                            device: str = "cpu"):
    """
    Calcule le seuil de détection sur des données normales.
    On prend le percentile 95 de l'erreur de reconstruction sur le val set.
    
    Toute image avec un score > seuil sera flaggée comme "atypique".
    """
    model.eval()
    all_scores = []
    
    with torch.no_grad():
        for batch in normal_loader:
            imgs = batch[0].to(device)
            if isinstance(model, VAE):
                scores = model.anomaly_score(imgs)
            else:
                scores = model.reconstruction_error(imgs)
            all_scores.extend(scores.cpu().numpy())
    
    threshold = np.percentile(all_scores, percentile)
    print(f"[Threshold] Percentile {percentile}% → seuil = {threshold:.4f}")
    print(f"[Threshold] Basé sur {len(all_scores)} images normales")
    return threshold


def visualize_reconstructions(model, loader, device: str = "cpu",
                               n_images: int = 8, save_path: str = None):
    """
    Visualise les paires image originale / reconstruction.
    Permet d'évaluer visuellement la qualité du modèle.
    """
    model.eval()
    batch = next(iter(loader))
    imgs = batch[0][:n_images].to(device)
    
    with torch.no_grad():
        if isinstance(model, VAE):
            recon, _, _ = model(imgs)
        else:
            recon, _ = model(imgs)
    
    imgs = imgs.cpu()
    recon = recon.cpu()
    
    fig, axes = plt.subplots(2, n_images, figsize=(2 * n_images, 4))
    for i in range(n_images):
        # image originale
        img = imgs[i].permute(1, 2, 0).clamp(0, 1)
        axes[0, i].imshow(img, cmap="gray" if img.mean() < 0.5 else None)
        axes[0, i].axis("off")
        if i == 0:
            axes[0, i].set_title("Original", fontsize=10)
        
        # reconstruction
        rec = recon[i].permute(1, 2, 0).clamp(0, 1)
        axes[1, i].imshow(rec, cmap="gray" if rec.mean() < 0.5 else None)
        axes[1, i].axis("off")
        if i == 0:
            axes[1, i].set_title("Reconstruction", fontsize=10)
    
    plt.suptitle("AE/VAE : originaux vs reconstructions", y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    # Test AE
    ae = ConvAutoencoder(latent_dim=128)
    x = torch.randn(2, 3, 64, 64)
    x_recon, z = ae(x)
    print(f"AE: recon={x_recon.shape}, z={z.shape}")

    # Test VAE
    vae = VAE(latent_dim=128)
    x_recon, mu, logvar = vae(x)
    loss, r, kl = vae.loss_function(x, x_recon, mu, logvar)
    print(f"VAE: recon={x_recon.shape}, loss={loss:.3f}, kl={kl:.3f}")
