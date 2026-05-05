"""
Main Script: Complete Training Pipeline for Vanilla GAN Signature Verification
Run this script to start the complete training workflow
"""

import torch
import argparse
import yaml
from pathlib import Path
import logging
# BILKUL AISA HI RAKHNA HAI:
from data_loader_signatures import SignatureDataLoader
from utils.utils_visualizer import TrainingLogger, SignatureVisualizer
# from src.utils.utils_visualizer import TrainingLogger, SignatureVisualizer

from train_vanilla_gan_signatures import GANTrainer
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path):
    """Load configuration from YAML file"""
    if config_path and Path(config_path).exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    else:
        # Default configuration
        return {
            "data_dir": "data/signatures/train/",
            "checkpoint_dir": "checkpoints/",
            "samples_dir": "samples/",
            "logs_dir": "logs/",

            # Model config
            "latent_dim": 100,
            "img_size": 64,
            "channels": 1,

            # Training config
            "batch_size": 64,
            "epochs": 100,
            "lr_g": 2e-4,
            "lr_d": 2e-4,
            "beta1": 0.5,
            "beta2": 0.999,

            # Stabilization
            "use_label_smoothing": True,
            "clip_grad": False,
            "grad_clip": 1.0,

            # Logging
            "log_interval": 50,
            "sample_interval": 5,
            "checkpoint_interval": 5,
            "num_workers": 2
        }


def main():
    parser = argparse.ArgumentParser(
        description="Train Vanilla GAN for Signature Verification"
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to configuration YAML file"
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to preprocessed signature data"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for training"
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to use for training"
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from"
    )

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Override config with command line arguments
    if args.data_dir:
        config['data_dir'] = args.data_dir
    if args.epochs:
        config['epochs'] = args.epochs
    if args.batch_size:
        config['batch_size'] = args.batch_size
    if args.lr:
        config['lr_g'] = args.lr
        config['lr_d'] = args.lr

    # Set device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    logger.info(f"Using device: {device}")
    logger.info(f"Configuration: {config}")

    # Create data loader
    logger.info(f"Loading data from {config['data_dir']}...")

    try:
        dataloader = SignatureDataLoader.get_loader(
            data_dir=config['data_dir'],
            batch_size=config['batch_size'],
            shuffle=True,
            num_workers=config.get('num_workers', 2)
        )
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        logger.info("Please ensure:")
        logger.info(f"  1. Data directory exists: {config['data_dir']}")
        logger.info("  2. Directory contains preprocessed .npy files")
        logger.info("  3. Use preprocess_signatures.py to prepare raw signature images")
        return

    # Initialize trainer
    trainer = GANTrainer(config)

    # Log configuration
    training_logger = TrainingLogger(log_dir=config['logs_dir'])
    training_logger.log_config(config)

    # Resume from checkpoint if provided
    start_epoch = 0
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        start_epoch = trainer.load_checkpoint(args.resume)
        logger.info(f"Resumed from epoch {start_epoch}")

    # Train
    logger.info("Starting training...")
    trainer.train(dataloader)

    logger.info("Training completed!")
    logger.info(f"Checkpoints saved in: {config['checkpoint_dir']}")
    logger.info(f"Sample images saved in: {config['samples_dir']}")
    logger.info(f"Logs saved in: {config['logs_dir']}")


if __name__ == "__main__":
    main()