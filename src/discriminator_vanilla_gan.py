"""
Module 2: Discriminator Network for Vanilla GAN
Classifies whether an image is real or fake
"""

import torch
import torch.nn as nn
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Discriminator(nn.Module):
    """
    Discriminator Network
    - Input: signature image (batch_size, 1, 64, 64)
    - Output: probability of being real (batch_size, 1)
    """

    def __init__(self, img_size=64, channels=1, dropout_rate=0.3):
        """
        Args:
            img_size: input image size (64 for 64x64)
            channels: number of input channels (1 for grayscale)
            dropout_rate: dropout probability for regularization
        """
        super(Discriminator, self).__init__()
        self.img_size = img_size
        self.channels = channels
        self.dropout_rate = dropout_rate

        # Downsampling blocks
        # 64x64 -> 32x32 -> 16x16 -> 8x8 -> 4x4
        self.conv_blocks = nn.Sequential(
            # 64x64 -> 32x32
            nn.Conv2d(channels, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout_rate),

            # 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout_rate),

            # 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout_rate),

            # 8x8 -> 4x4
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout2d(dropout_rate),
        )

        # Flatten and classification layer
        # Feature map size: 256 * 4 * 4 = 4096
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 1),
            nn.Sigmoid()  # Output probability in [0, 1]
        )

    def forward(self, img):
        """
        Args:
            img: input image (batch_size, channels, img_size, img_size)

        Returns:
            probability of being real (batch_size, 1)
        """
        # Downsampling blocks
        out = self.conv_blocks(img)

        # Classification
        out = self.fc(out)

        return out


class DiscriminatorWithoutBatchNorm(nn.Module):
    """
    Discriminator without BatchNorm for potentially more stable training
    """

    def __init__(self, img_size=64, channels=1, dropout_rate=0.3):
        super(DiscriminatorWithoutBatchNorm, self).__init__()
        self.img_size = img_size
        self.channels = channels
        self.dropout_rate = dropout_rate

        self.conv_blocks = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )

    def forward(self, img):
        out = self.conv_blocks(img)
        out = self.fc(out)
        return out


if __name__ == "__main__":
    # Test discriminator
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create discriminator
    D = Discriminator(img_size=64, channels=1, dropout_rate=0.3).to(device)
    logger.info(f"Discriminator created. Total parameters: {sum(p.numel() for p in D.parameters())}")

    # Test forward pass with real images
    real_images = torch.randn(8, 1, 64, 64).to(device)
    real_output = D(real_images)
    logger.info(f"Input images shape: {real_images.shape}")
    logger.info(f"Discriminator output shape: {real_output.shape}")
    logger.info(f"Discriminator output (should be ~0.5): {real_output.mean().item():.4f}")

    # Print model architecture
    logger.info("\n" + "="*50)
    logger.info("Discriminator Architecture:")
    logger.info("="*50)
    logger.info(D)