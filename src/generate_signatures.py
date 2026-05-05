"""
Module 5: Generate synthetic signatures from trained GAN
Inference script for generating synthetic signature datasets
"""

import torch
import numpy as np
from pathlib import Path
import logging
from vanilla_gan_model import VanillaGAN
from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SyntheticSignatureGenerator:
    """Generate synthetic signatures using trained GAN"""

    def __init__(self, checkpoint_path, device=None):
        """
        Args:
            checkpoint_path: path to saved GAN checkpoint
            device: torch device
        """
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load checkpoint
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False
            )


        # Recreate model
        config = checkpoint.get('config', {})
        self.gan = VanillaGAN(
            latent_dim=config.get('latent_dim', 100),
            img_size=config.get('img_size', 64),
            channels=config.get('channels', 1)
        ).to(self.device)

        # Load weights
        self.gan.generator.load_state_dict(checkpoint['generator_state'])
        self.gan.eval()

        self.latent_dim = config.get('latent_dim', 100)
        self.img_size = config.get('img_size', 64)

        logger.info(f"Loaded GAN from checkpoint: {checkpoint_path}")

    def generate(self, num_samples=100, batch_size=32, return_tensors=False):
        """
        Generate synthetic signatures

        Args:
            num_samples: number of signatures to generate
            batch_size: batch size for generation
            return_tensors: if True, return torch tensors; else return numpy arrays

        Returns:
            array of shape (num_samples, 1, img_size, img_size) in [-1, 1] range
        """
        all_images = []

        num_batches = (num_samples + batch_size - 1) // batch_size

        self.gan.eval()
        with torch.no_grad():
            for batch_idx in range(num_batches):
                current_batch_size = min(
                    batch_size,
                    num_samples - batch_idx * batch_size
                )

                z = torch.randn(
                    current_batch_size,
                    self.latent_dim,
                    device=self.device
                )

                fake_images = self.gan.generator(z)
                all_images.append(fake_images.cpu().numpy())

        # Always return numpy arrays for Streamlit compatibility
        result = np.concatenate(all_images, axis=0)
        return result[:num_samples]

    def generate_with_seed(self, num_samples=100, seed=42):
        """
        Generate signatures with fixed random seed for reproducibility
        """
        torch.manual_seed(seed)
        np.random.seed(seed)
        return self.generate(num_samples)

    def save_signatures(self, images, output_dir, format='png', normalize=True):
        """
        Save generated signatures as image files
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        if isinstance(images, torch.Tensor):
            images = images.numpy()

        for idx, img in enumerate(images):
            # Remove channel dimension if present
            if len(img.shape) == 3 and img.shape[0] == 1:
                img = img.squeeze(0)

            # Normalize to [0, 255]
            if normalize and img.min() < 0:  # Assume [-1, 1] range
                img = ((img + 1) / 2.0 * 255).astype(np.uint8)
            elif normalize:
                img = (img * 255).astype(np.uint8)

            if format == 'png':
                # Save as PNG
                pil_img = Image.fromarray(img, mode='L')
                save_path = output_path / f"signature_{idx:05d}.png"
                pil_img.save(save_path)
            else:
                # Save as NPY
                save_path = output_path / f"signature_{idx:05d}.npy"
                np.save(save_path, img)

            if (idx + 1) % 100 == 0:
                logger.info(f"Saved {idx + 1}/{len(images)} signatures")

        logger.info(f"Completed! Saved {len(images)} signatures to {output_dir}")


if __name__ == "__main__":
    # Example usage
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Generator instance
    generator = SyntheticSignatureGenerator(
        checkpoint_path="checkpoints/best_model.pth",
        device=device
    )

    # Generate 500 signatures
    logger.info("Generating 500 synthetic signatures...")
    images = generator.generate(num_samples=500, batch_size=64)
    logger.info(f"Generated images shape: {images.shape}")
    logger.info(f"Pixel range: [{images.min():.4f}, {images.max():.4f}]")

    # Save as PNG files
    logger.info("Saving signatures as PNG files...")
    generator.save_signatures(
        images,
        output_dir="synthetic_signatures/",
        format='png'
    )

    logger.info("Generation complete!")
