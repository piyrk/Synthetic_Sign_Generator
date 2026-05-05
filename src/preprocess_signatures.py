"""
Module 1: Preprocessing signatures
Converts raw signature images to normalized format suitable for GAN training
"""

import cv2
import numpy as np
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SignaturePreprocessor:
    """Handles signature image preprocessing"""

    def __init__(self, target_size=(64, 64), normalize_range=(-1, 1)):
        """
        Args:
            target_size: tuple (height, width) for resizing
            normalize_range: tuple (min, max) for pixel normalization
        """
        self.target_size = target_size
        self.normalize_range = normalize_range

    def read_image(self, image_path):
        """Read image from file"""
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Failed to read image: {image_path}")
        return img

    def remove_margins(self, img, threshold=240):
        """Remove white margins around signature"""
        mask = img < threshold
        if not mask.any():
            return img

        coords = np.where(mask)
        x_min, x_max = coords[0].min(), coords[0].max()
        y_min, y_max = coords[1].min(), coords[1].max()

        cropped = img[x_min:x_max + 1, y_min:y_max + 1]
        return cropped

    def resize_image(self, img, pad_to_square=True):
        """
        Resize image to target size.
        If pad_to_square=True, maintain aspect ratio and pad with white.
        """
        h, w = img.shape
        target_h, target_w = self.target_size

        if pad_to_square:
            # Maintain aspect ratio
            scale = min(target_h / h, target_w / w)
            new_h, new_w = int(h * scale), int(w * scale)

            # Resize
            resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

            # Pad with white (255)
            padded = np.full((target_h, target_w), 255, dtype=np.uint8)
            start_y = (target_h - new_h) // 2
            start_x = (target_w - new_w) // 2
            padded[start_y:start_y + new_h, start_x:start_x + new_w] = resized
            return padded
        else:
            # Direct resize (may distort)
            return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)

    def binarize(self, img, threshold=127):
        """Convert to binary (black and white only)"""
        _, binary = cv2.threshold(img, threshold, 255, cv2.THRESH_BINARY)
        return binary

    def normalize_pixels(self, img):
        """Normalize pixel values to [-1, 1] range (for tanh activation)"""
        img_float = img.astype(np.float32) / 255.0  # [0, 1]
        normalized = img_float * 2.0 - 1.0          # [-1, 1]
        return normalized

    def preprocess(self, image_path, binarize=True, remove_margins=True):
        """
        Full preprocessing pipeline.

        Args:
            image_path: path to image
            binarize: whether to binarize image
            remove_margins: whether to crop margins

        Returns:
            preprocessed image (numpy array, float32, [-1, 1])
        """
        img = self.read_image(image_path)

        if remove_margins:
            img = self.remove_margins(img)

        if binarize:
            img = self.binarize(img)

        img = self.resize_image(img, pad_to_square=True)
        img_normalized = self.normalize_pixels(img)

        return img_normalized

    def batch_preprocess(
        self,
        input_dir,
        output_dir,
        extensions=(".png", ".jpg", ".jpeg"),
        max_images=None,
    ):
        """
        Preprocess all images in a directory and save them.

        Args:
            input_dir: directory with raw images
            output_dir: directory to save processed images
            extensions: image file extensions to process
            max_images: limit number of images (for testing)
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Find all image files (recursive)
        image_files = []
        for ext in extensions:
            image_files.extend(input_path.rglob(f"*{ext}"))
            image_files.extend(input_path.rglob(f"*{ext.upper()}"))

        if not image_files:
            logger.warning(f"No images found in {input_dir}")
            return

        if max_images:
            image_files = image_files[:max_images]

        logger.info(f"Processing {len(image_files)} images from {input_dir}...")

        successful = 0
        failed = 0

        for idx, img_path in enumerate(image_files):
            try:
                processed = self.preprocess(str(img_path))

                # Make filename UNIQUE: include parent folder + stem
                parent_name = img_path.parent.name  # e.g. "a_(123)"
                stem = img_path.stem               # e.g. "1"
                output_name = f"{parent_name}_{stem}"

                output_file = output_path / f"{output_name}.npy"
                np.save(str(output_file), processed)

                successful += 1
                if (idx + 1) % 50 == 0:
                    logger.info(
                        f"Processed {idx + 1}/{len(image_files)} "
                        f"(success: {successful}, failed: {failed})"
                    )

            except Exception as e:
                logger.error(f"Failed to process {img_path}: {e}")
                failed += 1

        logger.info(
            f"Preprocessing complete: {successful} successful, {failed} failed"
        )
        return successful, failed


if __name__ == "__main__":
    # Paths relative to project root
    raw_dir = "data/signatures/raw/"
    out_dir = "data/signatures/train/"

    logger.info(f"Starting preprocessing from {raw_dir} -> {out_dir}")

    preprocessor = SignaturePreprocessor(target_size=(64, 64))
    preprocessor.batch_preprocess(
        input_dir=raw_dir,
        output_dir=out_dir,
        max_images=None,  # set e.g. 100 for a quick test
    )

    logger.info("Done preprocessing.")
