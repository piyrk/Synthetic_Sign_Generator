"""
Module 1: Data Loading for Signature Images
Loads preprocessed signature images into batches for training
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SignatureDataset(Dataset):
    """PyTorch Dataset for loading signature images"""

    def __init__(self, data_dir, transform=None):
        """
        Args:
            data_dir: directory containing .npy files
            transform: optional image transformations
        """
        self.data_dir = Path(data_dir)
        self.transform = transform

        # Find all .npy files
        self.image_files = list(self.data_dir.glob('*.npy'))

        if not self.image_files:
            raise ValueError(f"No .npy files found in {data_dir}")

        logger.info(f"Found {len(self.image_files)} signature images")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        """
        Returns:
            image: tensor of shape (1, 64, 64) with values in [-1, 1]
        """
        # Load .npy file
        img = np.load(self.image_files[idx]).astype(np.float32)

        # Add channel dimension if missing
        if len(img.shape) == 2:
            img = np.expand_dims(img, axis=0)  # (1, H, W)

        # Convert to tensor
        img_tensor = torch.from_numpy(img)

        # Apply transformations if any
        if self.transform:
            img_tensor = self.transform(img_tensor)

        return img_tensor


class SignatureDataLoader:
    """Wrapper for creating data loaders"""

    @staticmethod
    def get_loader(data_dir, batch_size=64, shuffle=True, num_workers=2):
        """
        Create a DataLoader for signatures

        Args:
            data_dir: directory with preprocessed signatures
            batch_size: batch size
            shuffle: whether to shuffle data
            num_workers: number of parallel loading workers

        Returns:
            DataLoader
        """
        dataset = SignatureDataset(data_dir)

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True  # Faster transfer to GPU
        )

        logger.info(f"Created DataLoader with batch_size={batch_size}")
        return loader


if __name__ == "__main__":
    # Example usage
    # loader = SignatureDataLoader.get_loader(
    #     data_dir="data/signatures/train/",
    #     batch_size=64,
    #     shuffle=True
    # )

    # for batch_idx, images in enumerate(loader):
    #     print(f"Batch {batch_idx}: shape {images.shape}")
    #     print(f"Pixel range: [{images.min()}, {images.max()}]")
    #     if batch_idx == 0:
    #         break
    pass