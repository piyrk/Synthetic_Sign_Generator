"""
Module 4: Signature Verification Model Training
Trains a CNN to distinguish genuine signatures from forged ones
This is used to evaluate the impact of synthetic signatures on verification accuracy
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import logging
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SignatureVerifierCNN(nn.Module):
    """Simple CNN for signature verification (genuine vs forged)"""

    def __init__(self, img_size=64, channels=1):
        super(SignatureVerifierCNN, self).__init__()

        self.features = nn.Sequential(
            # Conv block 1
            nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Conv block 2
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Conv block 3
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Conv block 4
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        features = self.features(x)
        features = features.view(features.size(0), -1)
        output = self.classifier(features)
        return output


class VerificationDataset(Dataset):
    """Dataset for signature verification"""

    def __init__(self, genuine_images, forged_images):
        """
        Args:
            genuine_images: list or tensor of genuine signature images
            forged_images: list or tensor of forged signature images
        """
        self.genuine_images = genuine_images
        self.forged_images = forged_images

        # Create labels: 1 for genuine, 0 for forged
        self.images = list(genuine_images) + list(forged_images)
        self.labels = [1] * len(genuine_images) + [0] * len(forged_images)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]

        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()

        # Ensure 4D format
        if len(image.shape) == 2:
            image = image.unsqueeze(0)

        label = torch.tensor(label, dtype=torch.float32)

        return image, label


class VerificationTrainer:
    """Trainer for signature verification model"""

    def __init__(self, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None

    def train(self, train_loader, val_loader, epochs=50, lr=1e-3):
        """
        Train the verification model

        Args:
            train_loader: training DataLoader
            val_loader: validation DataLoader
            epochs: number of epochs
            lr: learning rate

        Returns:
            trained model and history
        """
        self.model = SignatureVerifierCNN().to(self.device)

        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )

        history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }

        best_val_loss = float('inf')
        best_model_state = None

        for epoch in range(epochs):
            # Training
            train_loss, train_acc = self._train_epoch(train_loader, criterion, optimizer)

            # Validation
            val_loss, val_acc = self._validate(val_loader, criterion)

            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)

            logger.info(
                f"Epoch {epoch+1}/{epochs} | "
                f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}"
            )

            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = self.model.state_dict()

        # Load best model
        if best_model_state:
            self.model.load_state_dict(best_model_state)

        return self.model, history

    def _train_epoch(self, dataloader, criterion, optimizer):
        """Train one epoch"""
        self.model.train()

        total_loss = 0
        total_correct = 0
        total_samples = 0

        for images, labels in dataloader:
            images = images.to(self.device)
            labels = labels.to(self.device).unsqueeze(1)

            outputs = self.model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)

            preds = (outputs > 0.5).float()
            total_correct += (preds == labels).sum().item()
            total_samples += images.size(0)

        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples

        return avg_loss, avg_acc

    def _validate(self, dataloader, criterion):
        """Validate model"""
        self.model.eval()

        total_loss = 0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device).unsqueeze(1)

                outputs = self.model(images)
                loss = criterion(outputs, labels)

                total_loss += loss.item() * images.size(0)

                preds = (outputs > 0.5).float()
                total_correct += (preds == labels).sum().item()
                total_samples += images.size(0)

        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples

        return avg_loss, avg_acc

    def evaluate(self, test_loader):
        """
        Evaluate on test set and compute metrics

        Returns:
            metrics dictionary with FAR, FRR, EER, AUC, etc.
        """
        self.model.eval()

        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)

                outputs = self.model(images)
                probs = outputs.cpu().numpy().flatten()

                all_probs.extend(probs)
                all_labels.extend(labels.numpy().flatten())
                all_preds.extend((probs > 0.5).astype(int))

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)

        # Compute metrics
        tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()

        far = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Acceptance Rate
        frr = fn / (fn + tp) if (fn + tp) > 0 else 0  # False Rejection Rate

        # Find EER (Equal Error Rate)
        fpr, tpr, thresholds = roc_curve(all_labels, all_probs)
        fnr = 1 - tpr
        eer_idx = np.argmin(np.abs(fpr - fnr))
        eer = fpr[eer_idx]

        auc = roc_auc_score(all_labels, all_probs)

        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0

        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'FAR': far,
            'FRR': frr,
            'EER': eer,
            'AUC': auc,
            'confusion_matrix': (tn, fp, fn, tp)
        }

        logger.info("\n" + "="*50)
        logger.info("Verification Model Evaluation Metrics")
        logger.info("="*50)
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Precision: {precision:.4f}")
        logger.info(f"Recall: {recall:.4f}")
        logger.info(f"FAR (False Acceptance Rate): {far:.4f}")
        logger.info(f"FRR (False Rejection Rate): {frr:.4f}")
        logger.info(f"EER (Equal Error Rate): {eer:.4f}")
        logger.info(f"AUC: {auc:.4f}")
        logger.info("="*50 + "\n")

        return metrics


if __name__ == "__main__":
    logger.info("Signature Verification Module Test")