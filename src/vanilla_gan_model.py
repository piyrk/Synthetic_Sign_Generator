"""
Module 2: Vanilla GAN Model
Combines Generator and Discriminator into a complete GAN
"""

import torch
import torch.nn as nn
from generator_vanilla_gan import Generator
from discriminator_vanilla_gan import Discriminator
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VanillaGAN(nn.Module):
    """
    Complete Vanilla GAN model combining Generator and Discriminator
    """

    def __init__(self, latent_dim=100, img_size=64, channels=1):
        """
        Args:
            latent_dim: dimension of latent vector
            img_size: size of generated images (64x64)
            channels: number of channels (1 for grayscale)
        """
        super(VanillaGAN, self).__init__()

        self.latent_dim = latent_dim
        self.img_size = img_size
        self.channels = channels

        # Initialize generator and discriminator
        self.generator = Generator(
            latent_dim=latent_dim,
            img_size=img_size,
            channels=channels
        )

        self.discriminator = Discriminator(
            img_size=img_size,
            channels=channels,
            dropout_rate=0.3
        )

        # Loss function
        self.criterion = nn.BCELoss()

        logger.info(f"VanillaGAN initialized with latent_dim={latent_dim}, img_size={img_size}")

    def generate(self, batch_size, device):
        """
        Generate synthetic images

        Args:
            batch_size: number of images to generate
            device: torch device (cpu or cuda)

        Returns:
            generated images (batch_size, channels, img_size, img_size)
        """
        z = torch.randn(batch_size, self.latent_dim, device=device)
        return self.generator(z)

    def discriminate(self, images):
        """
        Discriminate real vs fake images

        Args:
            images: input images (batch_size, channels, img_size, img_size)

        Returns:
            probability of being real (batch_size, 1)
        """
        return self.discriminator(images)

    def discriminator_loss(self, real_images, fake_images):
        """
        Calculate discriminator loss

        Args:
            real_images: real signature images
            fake_images: generated signature images

        Returns:
            total discriminator loss
        """
        batch_size = real_images.size(0)
        device = real_images.device

        # Real images loss
        real_labels = torch.ones(batch_size, 1, device=device)
        real_output = self.discriminator(real_images)
        d_loss_real = self.criterion(real_output, real_labels)

        # Fake images loss
        fake_labels = torch.zeros(batch_size, 1, device=device)
        fake_output = self.discriminator(fake_images.detach())
        d_loss_fake = self.criterion(fake_output, fake_labels)

        # Total loss
        d_loss = d_loss_real + d_loss_fake

        return d_loss, d_loss_real, d_loss_fake

    def generator_loss(self, fake_images):
        """
        Calculate generator loss

        Args:
            fake_images: generated signature images

        Returns:
            generator loss
        """
        batch_size = fake_images.size(0)
        device = fake_images.device

        # Generator wants discriminator to output ~1 for fake images
        real_labels = torch.ones(batch_size, 1, device=device)
        fake_output = self.discriminator(fake_images)
        g_loss = self.criterion(fake_output, real_labels)

        return g_loss

    def get_parameter_counts(self):
        """Return parameter counts for G and D"""
        g_params = sum(p.numel() for p in self.generator.parameters())
        d_params = sum(p.numel() for p in self.discriminator.parameters())
        return g_params, d_params


class VanillaGANWithLabelSmoothing(VanillaGAN):
    """
    Vanilla GAN with label smoothing for more stable training
    Instead of hard labels (0, 1), use soft labels (0.1, 0.9)
    """

    def __init__(self, latent_dim=100, img_size=64, channels=1,
                 real_label=0.9, fake_label=0.1):
        """
        Args:
            latent_dim: dimension of latent vector
            img_size: size of generated images
            channels: number of channels
            real_label: soft label for real images
            fake_label: soft label for fake images
        """
        super().__init__(latent_dim, img_size, channels)
        self.real_label = real_label
        self.fake_label = fake_label
        logger.info(f"Using label smoothing: real={real_label}, fake={fake_label}")

    def discriminator_loss(self, real_images, fake_images):
        """Discriminator loss with label smoothing"""
        batch_size = real_images.size(0)
        device = real_images.device

        # Real images loss
        real_labels = torch.full((batch_size, 1), self.real_label, device=device)
        real_output = self.discriminator(real_images)
        d_loss_real = self.criterion(real_output, real_labels)

        # Fake images loss
        fake_labels = torch.full((batch_size, 1), self.fake_label, device=device)
        fake_output = self.discriminator(fake_images.detach())
        d_loss_fake = self.criterion(fake_output, fake_labels)

        d_loss = d_loss_real + d_loss_fake

        return d_loss, d_loss_real, d_loss_fake

    def generator_loss(self, fake_images):
        """Generator loss with label smoothing"""
        batch_size = fake_images.size(0)
        device = fake_images.device

        real_labels = torch.full((batch_size, 1), self.real_label, device=device)
        fake_output = self.discriminator(fake_images)
        g_loss = self.criterion(fake_output, real_labels)

        return g_loss


if __name__ == "__main__":
    # Test VanillaGAN
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create model
    gan = VanillaGAN(latent_dim=100, img_size=64, channels=1).to(device)

    # Print parameter counts
    g_params, d_params = gan.get_parameter_counts()
    logger.info(f"Generator parameters: {g_params}")
    logger.info(f"Discriminator parameters: {d_params}")
    logger.info(f"Total parameters: {g_params + d_params}")

    # Test generation
    batch_size = 8
    fake_images = gan.generate(batch_size, device)
    logger.info(f"\nGenerated images shape: {fake_images.shape}")
    logger.info(f"Generated image pixel range: [{fake_images.min():.4f}, {fake_images.max():.4f}]")

    # Test discriminator
    real_images = torch.randn(batch_size, 1, 64, 64, device=device)
    real_output = gan.discriminate(real_images)
    fake_output = gan.discriminate(fake_images)

    logger.info(f"\nReal images discriminator output: {real_output.mean():.4f}")
    logger.info(f"Fake images discriminator output: {fake_output.mean():.4f}")

    # Test losses
    d_loss, d_loss_real, d_loss_fake = gan.discriminator_loss(real_images, fake_images)
    g_loss = gan.generator_loss(fake_images)

    logger.info(f"\nDiscriminator loss: {d_loss:.4f}")
    logger.info(f"  - Real loss: {d_loss_real:.4f}")
    logger.info(f"  - Fake loss: {d_loss_fake:.4f}")
    logger.info(f"Generator loss: {g_loss:.4f}")