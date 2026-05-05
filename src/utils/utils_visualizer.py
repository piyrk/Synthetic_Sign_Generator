"""
Utility Modules: Visualization and Logging
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SignatureVisualizer:
    """Visualize signature images and training progress"""

    @staticmethod
    def denormalize(images):
        """Convert images from [-1, 1] to [0, 1]"""
        if isinstance(images, torch.Tensor):
            images = images.cpu().detach().numpy()
        images = (images + 1) / 2.0
        images = np.clip(images, 0, 1)
        return images

    @staticmethod
    def plot_batch(images, title="Signatures", figsize=(10, 10), save_path=None):
        """
        Plot a batch of signature images

        Args:
            images: torch tensor or numpy array (B, C, H, W) or (B, H, W)
            title: title for the plot
            figsize: figure size
            save_path: if provided, save figure here
        """
        images = SignatureVisualizer.denormalize(images)

        # Handle channel dimension
        if len(images.shape) == 4:
            images = images.squeeze(1)

        batch_size = len(images)
        grid_size = int(np.ceil(np.sqrt(batch_size)))

        fig, axes = plt.subplots(grid_size, grid_size, figsize=figsize)
        axes = axes.flatten()

        for idx, ax in enumerate(axes):
            if idx < batch_size:
                ax.imshow(images[idx], cmap='gray')
                ax.set_title(f"Image {idx + 1}")
            ax.axis('off')

        fig.suptitle(title, fontsize=16, fontweight='bold')
        fig.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved figure: {save_path}")

        return fig

    @staticmethod
    def plot_real_vs_fake(real_images, fake_images, save_path=None):
        """
        Compare real and fake signatures side by side

        Args:
            real_images: real signature batch
            fake_images: generated signature batch
            save_path: if provided, save figure
        """
        real_images = SignatureVisualizer.denormalize(real_images)
        fake_images = SignatureVisualizer.denormalize(fake_images)

        # Handle channel dimension
        if len(real_images.shape) == 4:
            real_images = real_images.squeeze(1)
        if len(fake_images.shape) == 4:
            fake_images = fake_images.squeeze(1)

        num_samples = min(len(real_images), len(fake_images), 8)

        fig, axes = plt.subplots(num_samples, 2, figsize=(6, 12))

        for idx in range(num_samples):
            axes[idx, 0].imshow(real_images[idx], cmap='gray')
            axes[idx, 0].set_title(f"Real {idx + 1}")
            axes[idx, 0].axis('off')

            axes[idx, 1].imshow(fake_images[idx], cmap='gray')
            axes[idx, 1].set_title(f"Fake {idx + 1}")
            axes[idx, 1].axis('off')

        fig.suptitle("Real vs Generated Signatures", fontsize=14, fontweight='bold')
        fig.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved comparison: {save_path}")

        return fig

    @staticmethod
    def plot_training_curves(history, save_path=None):
        """
        Plot training loss curves

        Args:
            history: dictionary with 'g_loss', 'd_loss', etc.
            save_path: if provided, save figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # G loss
        axes[0, 0].plot(history['g_loss'], linewidth=2, color='blue')
        axes[0, 0].set_title('Generator Loss', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True, alpha=0.3)

        # D loss components
        if 'd_loss_real' in history and 'd_loss_fake' in history:
            axes[0, 1].plot(history['d_loss_real'], label='Real Loss', linewidth=2)
            axes[0, 1].plot(history['d_loss_fake'], label='Fake Loss', linewidth=2)
            axes[0, 1].plot(history['d_loss'], label='Total Loss', linewidth=2, linestyle='--')
        else:
            axes[0, 1].plot(history['d_loss'], linewidth=2)

        axes[0, 1].set_title('Discriminator Loss', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # G vs D
        axes[1, 0].plot(history['g_loss'], label='Generator', linewidth=2)
        axes[1, 0].plot(history['d_loss'], label='Discriminator', linewidth=2)
        axes[1, 0].set_title('G vs D Loss', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # Summary statistics
        axes[1, 1].axis('off')
        summary_text = f"""
        Training Summary:
        ─────────────────
        Final G Loss: {history['g_loss'][-1]:.6f}
        Final D Loss: {history['d_loss'][-1]:.6f}
        
        G Loss Range: [{min(history['g_loss']):.6f}, {max(history['g_loss']):.6f}]
        D Loss Range: [{min(history['d_loss']):.6f}, {max(history['d_loss']):.6f}]
        
        Total Epochs: {len(history['g_loss'])}
        """
        axes[1, 1].text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
                        verticalalignment='center')

        fig.suptitle('Vanilla GAN Training Progress', fontsize=14, fontweight='bold')
        fig.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved training curves: {save_path}")

        return fig


class TrainingLogger:
    """Custom logger for training progress"""

    def __init__(self, log_dir=None):
        """
        Args:
            log_dir: directory to save logs
        """
        self.log_dir = Path(log_dir) if log_dir else Path('logs')
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.log_file = self.log_dir / f"training_log.txt"
        self.log_file.touch()

    def log(self, message):
        """Write message to log file and console"""
        timestamp = logging.Formatter().formatTime(
            logging.LogRecord(
                name="",
                level=0,
                pathname="",
                lineno=0,
                msg="",
                args=(),
                exc_info=None
            )
        )

        full_message = f"[{timestamp}] {message}"

        # Console
        logger.info(message)

        # File
        with open(self.log_file, 'a') as f:
            f.write(full_message + '\n')

    def log_epoch(self, epoch, g_loss, d_loss, d_real_loss, d_fake_loss):
        """Log epoch statistics"""
        message = (
            f"Epoch {epoch:3d} | "
            f"G_loss: {g_loss:8.6f} | "
            f"D_loss: {d_loss:8.6f} | "
            f"D_real: {d_real_loss:8.6f} | "
            f"D_fake: {d_fake_loss:8.6f}"
        )
        self.log(message)

    def log_config(self, config):
        """Log training configuration"""
        self.log("=" * 60)
        self.log("Training Configuration")
        self.log("=" * 60)

        for key, value in config.items():
            self.log(f"{key:20s}: {value}")

        self.log("=" * 60)


if __name__ == "__main__":
    # Test visualizer
    batch_size = 16

    # Create dummy images
    real_images = torch.randn(batch_size, 1, 64, 64)
    fake_images = torch.randn(batch_size, 1, 64, 64)

    # Plot
    visualizer = SignatureVisualizer()
    # visualizer.plot_batch(real_images, title="Real Signatures", save_path="test_real.png")
    # visualizer.plot_batch(fake_images, title="Fake Signatures", save_path="test_fake.png")
    # visualizer.plot_real_vs_fake(real_images, fake_images, save_path="test_comparison.png")

    logger.info("Visualizer test complete")