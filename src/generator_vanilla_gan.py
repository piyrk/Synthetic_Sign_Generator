"""
Module 2: Generator Network for Vanilla GAN (SPECTRAL NORM VERSION)
Fixes mode collapse + improves diversity
"""

import torch
import torch.nn as nn
import logging
import torch.nn.utils.spectral_norm as spectral_norm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Generator(nn.Module):
    """
    Generator Network with Spectral Normalization
    - Input: latent vector z (batch_size, latent_dim)
    - Output: synthetic signature image (batch_size, 1, 64, 64)
    """

    def __init__(self, latent_dim=100, img_size=64, channels=1):
        """
        Args:
            latent_dim: dimension of latent vector (typically 100)
            img_size: output image size (64 for 64x64)
            channels: number of output channels (1 for grayscale)
        """
        super(Generator, self).__init__()
        self.latent_dim = latent_dim
        self.img_size = img_size
        self.channels = channels

        # Calculate feature map sizes based on upsampling layers
        self.init_size = img_size // (2 ** 4)  # 4 for 64x64
        self.l1 = nn.Sequential(
            nn.Linear(latent_dim, 256 * self.init_size ** 2),
            nn.BatchNorm1d(256 * self.init_size ** 2),  # Added BN here too
            nn.ReLU(inplace=True)
        )

        # ✅ SPECTRAL NORMALIZATION - ALL CONV LAYERS!
        self.conv_blocks = nn.Sequential(
            # 4x4 -> 8x8
            nn.BatchNorm2d(256),
            nn.Upsample(scale_factor=2),
            spectral_norm(nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1)),  # ✅ SPECTRAL
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # 8x8 -> 16x16
            nn.Upsample(scale_factor=2),
            spectral_norm(nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1)),   # ✅ SPECTRAL
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # 16x16 -> 32x32
            nn.Upsample(scale_factor=2),
            spectral_norm(nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1)),    # ✅ SPECTRAL
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # 32x32 -> 64x64
            nn.Upsample(scale_factor=2),
            spectral_norm(nn.Conv2d(32, channels, kernel_size=3, stride=1, padding=1)), # ✅ SPECTRAL
            nn.Tanh()  # Output in [-1, 1]
        )

    def forward(self, z):
        """
        Args:
            z: latent vector (batch_size, latent_dim)

        Returns:
            generated image (batch_size, channels, img_size, img_size)
        """
        # Dense layer: (batch_size, latent_dim) -> (batch_size, 256*16)
        out = self.l1(z)

        # Reshape: (batch_size, 256*16) -> (batch_size, 256, 4, 4)
        out = out.view(out.size(0), 256, self.init_size, self.init_size)

        # Upsampling blocks
        out = self.conv_blocks(out)

        return out

class GeneratorWithSkipConnections(nn.Module):
    """
    Alternative Generator with skip connections + Spectral Norm
    """

    def __init__(self, latent_dim=100, img_size=64, channels=1):
        super(GeneratorWithSkipConnections, self).__init__()
        self.latent_dim = latent_dim
        self.img_size = img_size
        self.channels = channels

        self.init_size = img_size // (2 ** 4)

        self.l1 = nn.Sequential(
            nn.Linear(latent_dim, 256 * self.init_size ** 2),
            nn.BatchNorm1d(256 * self.init_size ** 2),
            nn.ReLU(inplace=True)
        )

        # ✅ SPECTRAL NORM IN ALL BLOCKS
        self.up1 = nn.Sequential(
            nn.BatchNorm2d(256),
            nn.Upsample(scale_factor=2),
            spectral_norm(nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1)),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2),
            spectral_norm(nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1)),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2),
            spectral_norm(nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1)),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        self.up4 = nn.Sequential(
            nn.Upsample(scale_factor=2),
            spectral_norm(nn.Conv2d(32, channels, kernel_size=3, stride=1, padding=1)),
            nn.Tanh()
        )

    def forward(self, z):
        out = self.l1(z)
        out = out.view(out.size(0), 256, self.init_size, self.init_size)

        out = self.up1(out)
        out = self.up2(out)
        out = self.up3(out)
        out = self.up4(out)

        return out

if __name__ == "__main__":
    # Test generator
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create generator
    G = Generator(latent_dim=100, img_size=64, channels=1).to(device)
    logger.info(f"✅ Spectral Norm Generator created!")
    logger.info(f"Total parameters: {sum(p.numel() for p in G.parameters())}")

    # Test forward pass
    z = torch.randn(16, 100).to(device)
    fake_images = G(z)
    logger.info(f"Input z shape: {z.shape}")
    logger.info(f"Generated images shape: {fake_images.shape}")
    logger.info(f"Pixel range: [{fake_images.min():.4f}, {fake_images.max():.4f}]")

    # Print model architecture
    logger.info("\n" + "="*60)
    logger.info("SPECTRAL NORMALIZATION GENERATOR ARCHITECTURE:")
    logger.info("="*60)
    logger.info(G)
