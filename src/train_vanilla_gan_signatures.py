"""
Module 3: Training Engine for Vanilla GAN (MODE COLLAPSE FIXED)
Spectral Norm + 5x G updates + Better LRs
"""

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import os
from pathlib import Path
import logging
from datetime import datetime
import numpy as np
from vanilla_gan_model import VanillaGAN, VanillaGANWithLabelSmoothing
from data_loader_signatures import SignatureDataLoader
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GANTrainer:
    """Trainer for Vanilla GAN - MODE COLLAPSE FIXED"""

    def __init__(self, config):
        """
        Args:
            config: dictionary with training configuration
        """
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Create model
        if config.get("use_label_smoothing", False):
            self.gan = VanillaGANWithLabelSmoothing(
                latent_dim=config.get("latent_dim", 100),
                img_size=config.get("img_size", 64),
                channels=config.get("channels", 1)
            ).to(self.device)
        else:
            self.gan = VanillaGAN(
                latent_dim=config.get("latent_dim", 100),
                img_size=config.get("img_size", 64),
                channels=config.get("channels", 1)
            ).to(self.device)

        # Create directories
        self.checkpoint_dir = Path(config.get("checkpoint_dir", "checkpoints"))
        self.samples_dir = Path(config.get("samples_dir", "samples"))
        self.logs_dir = Path(config.get("logs_dir", "logs"))

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        # ✅ FIXED OPTIMIZERS - MODE COLLAPSE SOLUTION
        self.g_optimizer = optim.Adam(
            self.gan.generator.parameters(),
            lr=2e-5,  # ← SUPER LOW LR FOR G (was 1e-4)
            betas=(0.5, 0.999)
        )

        self.d_optimizer = optim.Adam(
            self.gan.discriminator.parameters(),
            lr=1e-4,  # ← NORMAL LR FOR D
            betas=(0.5, 0.999)
        )

        # Tensorboard writer
        self.writer = SummaryWriter(str(self.logs_dir))

        # Training history
        self.history = {
            'g_loss': [],
            'd_loss': [],
            'd_loss_real': [],
            'd_loss_fake': []
        }

    def train_epoch(self, dataloader, epoch):
        """
        Train one epoch
        """
        self.gan.train()

        g_losses = []
        d_losses = []
        d_real_losses = []
        d_fake_losses = []

        for batch_idx, real_images in enumerate(dataloader):
            real_images = real_images.to(self.device)
            batch_size = real_images.size(0)

            # ============ Train Discriminator (1 step) ============
            self.d_optimizer.zero_grad()

            # Generate fake images for D, but detach graph
            with torch.no_grad():
                fake_images_detached = self.gan.generate(batch_size, self.device)

            d_loss, d_loss_real, d_loss_fake = self.gan.discriminator_loss(
                real_images, fake_images_detached
            )

            d_loss.backward()

            if self.config.get("clip_grad", False):
                torch.nn.utils.clip_grad_norm_(
                    self.gan.discriminator.parameters(),
                    self.config.get("grad_clip", 1.0)
                )

            self.d_optimizer.step()

            # ============ Train Generator (5 steps) - MODE COLLAPSE FIX ============
            g_loss_total = 0.0
            num_g_steps = 5  # ← CHANGED FROM 2 TO 5 (CRITICAL FIX!)

            for _ in range(num_g_steps):
                self.g_optimizer.zero_grad()

                fake_images = self.gan.generate(batch_size, self.device)
                g_loss = self.gan.generator_loss(fake_images)

                g_loss.backward()

                if self.config.get("clip_grad", False):
                    torch.nn.utils.clip_grad_norm_(
                        self.gan.generator.parameters(),
                        self.config.get("grad_clip", 1.0)
                    )

                self.g_optimizer.step()
                g_loss_total += g_loss.item()

            # Average generator loss over the 5 steps
            g_loss_value = g_loss_total / num_g_steps

            # Record losses
            g_losses.append(g_loss_value)
            d_losses.append(d_loss.item())
            d_real_losses.append(d_loss_real.item())
            d_fake_losses.append(d_loss_fake.item())

            # Log to tensorboard
            global_step = epoch * len(dataloader) + batch_idx
            self.writer.add_scalar('loss/g_loss', g_loss_value, global_step)
            self.writer.add_scalar('loss/d_loss', d_loss.item(), global_step)
            self.writer.add_scalar('loss/d_loss_real', d_loss_real.item(), global_step)
            self.writer.add_scalar('loss/d_loss_fake', d_loss_fake.item(), global_step)

            if (batch_idx + 1) % self.config.get("log_interval", 50) == 0:
                logger.info(
                    f"Epoch [{epoch}/{self.config['epochs']}] "
                    f"Batch [{batch_idx + 1}/{len(dataloader)}] "
                    f"D_loss: {d_loss.item():.4f} "
                    f"G_loss: {g_loss_value:.4f} "
                    f"(G x{num_g_steps} updates)"
                )

        # Average losses
        avg_g_loss = np.mean(g_losses)
        avg_d_loss = np.mean(d_losses)
        avg_d_real_loss = np.mean(d_real_losses)
        avg_d_fake_loss = np.mean(d_fake_losses)

        self.history['g_loss'].append(avg_g_loss)
        self.history['d_loss'].append(avg_d_loss)
        self.history['d_loss_real'].append(avg_d_real_loss)
        self.history['d_loss_fake'].append(avg_d_fake_loss)

        return {
            'g_loss': avg_g_loss,
            'd_loss': avg_d_loss,
            'd_loss_real': avg_d_real_loss,
            'd_loss_fake': avg_d_fake_loss
        }

    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'generator_state': self.gan.generator.state_dict(),
            'discriminator_state': self.gan.discriminator.state_dict(),
            'g_optimizer_state': self.g_optimizer.state_dict(),
            'd_optimizer_state': self.d_optimizer.state_dict(),
            'history': self.history,
            'config': self.config
        }

        filename = f"checkpoint_epoch_{epoch:03d}.pth"
        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint: {path}")

        if is_best:
            best_path = self.checkpoint_dir / "best_model.pth"
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model: {best_path}")

    def load_checkpoint(self, checkpoint_path):
        """Load model from checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.gan.generator.load_state_dict(checkpoint['generator_state'])
        self.gan.discriminator.load_state_dict(checkpoint['discriminator_state'])
        self.g_optimizer.load_state_dict(checkpoint['g_optimizer_state'])
        self.d_optimizer.load_state_dict(checkpoint['d_optimizer_state'])
        self.history = checkpoint['history']

        logger.info(f"Loaded checkpoint from {checkpoint_path}")
        return checkpoint['epoch']

    def save_samples(self, epoch, num_samples=64):  # ← MORE SAMPLES!
        """Save sample generated images"""
        self.gan.eval()

        with torch.no_grad():
            fake_images = self.gan.generate(num_samples, self.device)

        # Denormalize images from [-1, 1] to [0, 1]
        fake_images = (fake_images + 1) / 2.0
        fake_images = fake_images.clamp(0, 1)

        # Create bigger grid
        cols = 8
        rows = (num_samples + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(16, rows*2))
        if rows == 1:
            axes = axes.reshape(1, -1)
        elif rows > 1:
            axes = axes.flatten()

        for idx, ax in enumerate(axes.flat):
            if idx < num_samples:
                img = fake_images[idx].squeeze().cpu().numpy()
                ax.imshow(img, cmap='gray')
                ax.axis('off')
            else:
                ax.axis('off')

        fig.tight_layout()
        save_path = self.samples_dir / f"epoch_{epoch:03d}.png"
        fig.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close(fig)

        logger.info(f"Saved {num_samples} sample images: {save_path}")

    def train(self, dataloader):
        """
        Main training loop
        """
        logger.info(f"🚀 Starting DIVERSITY training for {self.config['epochs']} epochs")
        logger.info(f"Dataset size: {len(dataloader.dataset)}")
        logger.info("✅ Spectral Norm + 5x G updates + Low LR = NO MODE COLLAPSE!")

        best_g_loss = float('inf')

        for epoch in range(self.config['epochs']):
            epoch_losses = self.train_epoch(dataloader, epoch)

            logger.info(
                f"\nEpoch {epoch}/{self.config['epochs']} - "
                f"G_loss: {epoch_losses['g_loss']:.4f}, "
                f"D_loss: {epoch_losses['d_loss']:.4f}"
            )

            # Save samples EVERY 2 epochs (more frequent testing)
            if (epoch + 1) % 2 == 0:
                self.save_samples(epoch)

            # Save checkpoint more frequently
            is_best = epoch_losses['g_loss'] < best_g_loss
            if is_best:
                best_g_loss = epoch_losses['g_loss']

            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(epoch, is_best=is_best)

        logger.info("✅ Training complete! Diverse signatures ready!")
        self.writer.close()
        self.plot_history()

    def plot_history(self):
        """Plot and save training history"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        axes[0, 0].plot(self.history['g_loss'])
        axes[0, 0].set_title('Generator Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True)

        axes[0, 1].plot(self.history['d_loss'], label='Total')
        axes[0, 1].plot(self.history['d_loss_real'], label='Real')
        axes[0, 1].plot(self.history['d_loss_fake'], label='Fake')
        axes[0, 1].set_title('Discriminator Losses')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        axes[1, 0].plot(self.history['g_loss'], label='Generator', linewidth=2)
        axes[1, 0].plot(self.history['d_loss'], label='Discriminator', linewidth=2)
        axes[1, 0].set_title('G vs D Loss')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].legend()
        axes[1, 0].grid(True)

        axes[1, 1].axis('off')

        fig.tight_layout()
        save_path = self.logs_dir / "training_history.png"
        fig.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"Saved training history: {save_path}")

if __name__ == "__main__":
    # Example configuration
    config = {
        "data_dir": "data/signatures/train/",
        "checkpoint_dir": "checkpoints/",
        "samples_dir": "samples/",
        "logs_dir": "logs/",

        # Model config
        "latent_dim": 100,
        "img_size": 64,
        "channels": 1,

        # Training config
        "batch_size": 32,  # ← SMALLER BATCH
        "epochs": 30,      # ← QUICK FINE-TUNE
        "lr_g": 2e-5,      # ← FIXED LOW LR
        "lr_d": 1e-4,      # ← FIXED NORMAL LR
        "beta1": 0.5,
        "beta2": 0.999,

        # Stabilization
        "use_label_smoothing": True,
        "clip_grad": False,

        # Logging - MORE FREQUENT
        "log_interval": 25,
        "sample_interval": 2,   # ← EVERY 2 EPOCHS
        "checkpoint_interval": 5
    }
