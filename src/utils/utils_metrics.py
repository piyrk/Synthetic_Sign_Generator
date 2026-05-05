"""
Utility Module: Metrics for evaluating GAN quality
Includes FID, diversity metrics, and signature-specific metrics
"""

import numpy as np
import torch
from scipy import stats
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SignatureMetrics:
    """Compute metrics for signature images"""

    @staticmethod
    def stroke_density(image):
        """
        Calculate stroke density (proportion of dark pixels)

        Args:
            image: grayscale image array [-1, 1] or [0, 1]

        Returns:
            stroke density ratio
        """
        # Convert to [0, 1] if needed
        if image.min() < 0:
            image = (image + 1) / 2.0

        # Threshold at 0.5
        dark_pixels = (image < 0.5).sum()
        total_pixels = image.size

        return dark_pixels / total_pixels

    @staticmethod
    def foreground_pixel_count(image):
        """Count number of dark (foreground) pixels"""
        if image.min() < 0:
            image = (image + 1) / 2.0
        return (image < 0.5).sum().item()

    @staticmethod
    def aspect_ratio(image):
        """Estimate aspect ratio of signature"""
        if image.min() < 0:
            image = (image + 1) / 2.0

        mask = image < 0.5
        if not mask.any():
            return 1.0

        coords = np.where(mask)
        height = coords[0].max() - coords[0].min()
        width = coords[1].max() - coords[1].min()

        if height == 0 or width == 0:
            return 1.0
        return width / (height + 1e-6)

    @staticmethod
    def compute_statistics(images):
        """
        Compute statistics across a batch of images

        Args:
            images: torch tensor or numpy array (B, 1, H, W) or (B, H, W)

        Returns:
            dictionary with statistics
        """
        if isinstance(images, torch.Tensor):
            images = images.cpu().numpy()

        # Flatten images
        images_flat = images.reshape(len(images), -1)

        stats_dict = {
            'mean': np.mean(images_flat),
            'std': np.std(images_flat),
            'min': np.min(images_flat),
            'max': np.max(images_flat),
            'median': np.median(images_flat)
        }

        return stats_dict


class FIDScore:
    """
    Fréchet Inception Distance (FID) Score
    Measures similarity between real and generated images
    Lower FID = more similar

    Note: This is a simplified version for signatures.
    For accurate FID, use InceptionV3 features.
    """

    @staticmethod
    def simple_fid(real_images, fake_images):
        """
        Simple FID based on image statistics

        Args:
            real_images: torch tensor or numpy array
            fake_images: torch tensor or numpy array

        Returns:
            simplified FID score
        """
        if isinstance(real_images, torch.Tensor):
            real_images = real_images.cpu().numpy()
        if isinstance(fake_images, torch.Tensor):
            fake_images = fake_images.cpu().numpy()

        # Flatten
        real_flat = real_images.reshape(len(real_images), -1)
        fake_flat = fake_images.reshape(len(fake_images), -1)

        # Compute statistics
        real_mean = np.mean(real_flat, axis=0)
        real_cov = np.cov(real_flat.T)

        fake_mean = np.mean(fake_flat, axis=0)
        fake_cov = np.cov(fake_flat.T)

        # Compute FID
        mean_diff = np.sum((real_mean - fake_mean) ** 2)

        # Matrix square root (simplified)
        cov_diff = np.trace(real_cov + fake_cov - 2 * np.sqrt(np.dot(real_cov, fake_cov)))

        fid = mean_diff + cov_diff

        return float(fid)


class DiversityMetrics:
    """Metrics for evaluating diversity of generated images"""

    @staticmethod
    def pixel_variance(images):
        """
        Compute variance across pixels for a batch of images
        Higher variance = more diversity
        """
        if isinstance(images, torch.Tensor):
            images = images.cpu().numpy()

        # Compute variance across images (for each pixel)
        pixel_var = np.var(images, axis=0).mean()
        return float(pixel_var)

    @staticmethod
    def feature_distance_matrix(images):
        """
        Compute pairwise distances between images (as features)
        """
        if isinstance(images, torch.Tensor):
            images = images.cpu().numpy()

        # Flatten images
        flat = images.reshape(len(images), -1)

        # Compute pairwise L2 distances
        n = len(flat)
        distances = np.zeros((n, n))

        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(flat[i] - flat[j])
                distances[i, j] = dist
                distances[j, i] = dist

        return distances

    @staticmethod
    def average_pairwise_distance(images):
        """Average pairwise distance between images (diversity measure)"""
        dist_matrix = DiversityMetrics.feature_distance_matrix(images)

        # Get upper triangular (avoid duplicates and diagonal)
        upper_tri = np.triu_indices(len(dist_matrix), k=1)
        distances = dist_matrix[upper_tri]

        return float(np.mean(distances))


if __name__ == "__main__":
    # Test metrics
    # Generate dummy images
    batch_size = 16
    real_images = np.random.randn(batch_size, 1, 64, 64)
    fake_images = np.random.randn(batch_size, 1, 64, 64)

    # Test signature metrics
    logger.info("Testing SignatureMetrics...")
    img = real_images[0]
    density = SignatureMetrics.stroke_density(img)
    logger.info(f"Stroke density: {density:.4f}")

    # Test FID
    logger.info("\nTesting FIDScore...")
    fid = FIDScore.simple_fid(real_images, fake_images)
    logger.info(f"Simple FID: {fid:.4f}")

    # Test diversity
    logger.info("\nTesting DiversityMetrics...")
    diversity = DiversityMetrics.average_pairwise_distance(fake_images)
    logger.info(f"Average pairwise distance: {diversity:.4f}")