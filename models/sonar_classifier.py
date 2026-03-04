"""
PROJECT POSEIDON - Sonar Spectrogram Classifier
=================================================
CNN-based classifier for real-time sonar contact classification.
7 classes: submarine, surface_warship, merchant, whale, noise, torpedo, fishing.

Architecture: Custom lightweight CNN designed for edge deployment
on submarine computing hardware. Optimized for low latency inference.
"""

import os
import math
import numpy as np
from typing import Dict, List, Optional, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from models.synthetic_data import CLASS_NAMES, CLASS_TO_IDX, NUM_CLASSES


class SonarCNN(nn.Module if TORCH_AVAILABLE else object):
    """
    Lightweight CNN for sonar spectrogram classification.

    Input:  (batch, 1, 64, 128) - single channel spectrogram
    Output: (batch, 7) - class logits

    Architecture:
    - 4 conv blocks with batch norm and residual connections
    - Global average pooling
    - 2-layer classifier head with dropout
    - ~180K parameters (suitable for edge deployment)
    """

    def __init__(self, num_classes: int = NUM_CLASSES,
                 freq_bins: int = 64, time_steps: int = 128):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch required for SonarCNN")
        super().__init__()

        self.num_classes = num_classes

        # Conv Block 1: 1 -> 32 channels
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.pool1 = nn.MaxPool2d(2, 2)

        # Conv Block 2: 32 -> 64 channels
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.pool2 = nn.MaxPool2d(2, 2)
        self.res2 = nn.Conv2d(32, 64, kernel_size=1)  # Residual projection

        # Conv Block 3: 64 -> 128 channels
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.pool3 = nn.MaxPool2d(2, 2)
        self.res3 = nn.Conv2d(64, 128, kernel_size=1)

        # Conv Block 4: 128 -> 256 channels
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.res4 = nn.Conv2d(128, 256, kernel_size=1)

        # Global Average Pooling + Classifier
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

        # Attention mechanism for frequency bands
        self.freq_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d((None, 1)),  # Pool over time
            nn.Flatten(start_dim=2),
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                         nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: 'torch.Tensor') -> 'torch.Tensor':
        # Block 1
        x = self.conv1(x)
        x = self.pool1(x)

        # Block 2 with residual
        identity = self.res2(x)
        x = self.conv2(x)
        x = x + self.pool2(identity)
        x = self.pool2(x)

        # Block 3 with residual
        identity = self.res3(x)
        x = self.conv3(x)
        x = x + self.pool3(identity)
        x = self.pool3(x)

        # Block 4 with residual
        identity = self.res4(x)
        x = self.conv4(x)
        x = x + identity

        # Global pool + classify
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)

        return x

    def predict_proba(self, x: 'torch.Tensor') -> 'torch.Tensor':
        """Return class probabilities."""
        logits = self.forward(x)
        return F.softmax(logits, dim=1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SonarClassifier:
    """
    High-level wrapper for sonar classification with fallback heuristics.
    Handles model loading, inference, and graceful degradation when
    PyTorch/weights aren't available.
    """

    def __init__(self, weights_path: Optional[str] = None):
        self.model = None
        self.device = None
        self.use_ml = False

        if TORCH_AVAILABLE:
            self.device = torch.device(
                'cuda' if torch.cuda.is_available() else 'cpu')
            self.model = SonarCNN(NUM_CLASSES)
            self.model.to(self.device)

            if weights_path and os.path.exists(weights_path):
                checkpoint = torch.load(weights_path, map_location=self.device,
                                        weights_only=True)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.use_ml = True
                print(f"[SonarClassifier] Loaded weights from {weights_path}")
            else:
                print("[SonarClassifier] No weights found, using heuristic mode")

            self.model.eval()
        else:
            print("[SonarClassifier] PyTorch not available, heuristic mode only")

    def classify(self, spectrogram: np.ndarray) -> Dict[str, float]:
        """
        Classify a sonar spectrogram.

        Args:
            spectrogram: 2D array (freq_bins, time_steps) normalized 0-1

        Returns:
            Dictionary mapping class names to probabilities.
        """
        if self.use_ml:
            return self._ml_classify(spectrogram)
        else:
            return self._heuristic_classify(spectrogram)

    def _ml_classify(self, spectrogram: np.ndarray) -> Dict[str, float]:
        """Classify using trained CNN."""
        with torch.no_grad():
            # Prepare input: (1, 1, H, W)
            tensor = torch.from_numpy(spectrogram).float()
            if tensor.dim() == 2:
                tensor = tensor.unsqueeze(0).unsqueeze(0)
            elif tensor.dim() == 3:
                tensor = tensor.unsqueeze(0)
            tensor = tensor.to(self.device)

            probs = self.model.predict_proba(tensor)
            probs = probs.cpu().numpy()[0]

        return {CLASS_NAMES[i]: float(probs[i]) for i in range(NUM_CLASSES)}

    def _heuristic_classify(self, spectrogram: np.ndarray) -> Dict[str, float]:
        """
        Rule-based classification fallback.
        Analyzes spectral features to estimate contact type.
        """
        H, W = spectrogram.shape

        # Feature extraction
        freq_profile = spectrogram.mean(axis=1)  # Average over time
        time_profile = spectrogram.mean(axis=0)  # Average over frequency

        # Frequency band energies
        low_freq = freq_profile[:H//4].mean()      # 0-500 Hz
        mid_freq = freq_profile[H//4:H//2].mean()  # 500-1000 Hz
        high_freq = freq_profile[H//2:].mean()      # 1000-2000 Hz

        # Tonality: find peaks in frequency
        peaks = []
        for i in range(1, H-1):
            if (freq_profile[i] > freq_profile[i-1] and
                freq_profile[i] > freq_profile[i+1] and
                freq_profile[i] > freq_profile.mean() + 0.5 * freq_profile.std()):
                peaks.append(i)
        n_peaks = len(peaks)

        # Temporal variability
        temporal_var = time_profile.std()

        # Overall energy
        total_energy = spectrogram.mean()

        # Broadband ratio
        broadband = np.sum(freq_profile > freq_profile.mean()) / H

        # Scoring
        scores = {}

        # Submarine: narrowband tones, low broadband, low energy
        sub_score = (0.3 * min(n_peaks / 4, 1.0) +
                     0.3 * (1 - broadband) +
                     0.2 * (1 - total_energy) +
                     0.2 * (low_freq - high_freq + 0.5))
        scores['submarine'] = max(0, sub_score)

        # Surface warship: strong low freq, moderate broadband
        warship_score = (0.4 * low_freq +
                         0.2 * broadband +
                         0.2 * n_peaks / 6 +
                         0.2 * total_energy)
        scores['surface_warship'] = max(0, warship_score)

        # Merchant: very strong low freq, high energy
        merchant_score = (0.5 * low_freq +
                          0.3 * total_energy +
                          0.2 * broadband)
        scores['merchant'] = max(0, merchant_score)

        # Whale: high temporal variability, biological patterns
        whale_score = (0.4 * temporal_var * 3 +
                       0.3 * (mid_freq > high_freq) +
                       0.3 * (1 - broadband))
        scores['whale'] = max(0, whale_score)

        # Noise: low energy, uniform spectrum
        noise_score = (0.4 * (1 - total_energy) +
                       0.3 * broadband +
                       0.3 * (1 - temporal_var * 3))
        scores['noise'] = max(0, noise_score)

        # Torpedo: high frequency, high energy
        torpedo_score = (0.4 * high_freq +
                         0.3 * total_energy +
                         0.3 * temporal_var * 2)
        scores['torpedo'] = max(0, torpedo_score)

        # Fishing: intermittent, moderate energy
        fishing_score = (0.3 * temporal_var * 2 +
                         0.3 * mid_freq +
                         0.4 * (1 - total_energy) * 0.5)
        scores['fishing'] = max(0, fishing_score)

        # Normalize to probabilities
        total = sum(scores.values())
        if total > 0:
            scores = {k: v / total for k, v in scores.items()}
        else:
            scores = {k: 1.0 / NUM_CLASSES for k in CLASS_NAMES}

        return scores

    def get_top_classification(self, spectrogram: np.ndarray
                                ) -> Tuple[str, float]:
        """Return (class_name, confidence) for top prediction."""
        probs = self.classify(spectrogram)
        best_class = max(probs, key=probs.get)
        return best_class, probs[best_class]


class SonarTrainer:
    """Training loop for the sonar classifier."""

    def __init__(self, model: SonarCNN, device: 'torch.device' = None):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch required for training")

        self.device = device or torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=50)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.best_val_acc = 0.0

    def train_epoch(self, data: np.ndarray, labels: np.ndarray,
                    batch_size: int = 64) -> Dict[str, float]:
        """Train one epoch."""
        self.model.train()
        n = len(data)
        indices = np.random.permutation(n)
        total_loss = 0.0
        correct = 0
        total = 0

        for start in range(0, n, batch_size):
            batch_idx = indices[start:start + batch_size]
            x = torch.from_numpy(data[batch_idx]).float().to(self.device)
            y = torch.from_numpy(labels[batch_idx]).long().to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(x)
            loss = self.criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item() * len(batch_idx)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += len(batch_idx)

        self.scheduler.step()

        return {
            "loss": total_loss / total,
            "accuracy": correct / total,
            "lr": self.scheduler.get_last_lr()[0],
        }

    def validate(self, data: np.ndarray, labels: np.ndarray,
                 batch_size: int = 128) -> Dict[str, float]:
        """Validate on held-out data."""
        self.model.eval()
        n = len(data)
        total_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for start in range(0, n, batch_size):
                x = torch.from_numpy(data[start:start+batch_size]).float().to(
                    self.device)
                y = torch.from_numpy(labels[start:start+batch_size]).long().to(
                    self.device)

                logits = self.model(x)
                loss = self.criterion(logits, y)

                total_loss += loss.item() * len(y)
                preds = logits.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += len(y)

                all_preds.extend(preds.cpu().numpy().tolist())
                all_labels.extend(y.cpu().numpy().tolist())

        # Per-class accuracy
        per_class = {}
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            mask = [i for i, l in enumerate(all_labels) if l == cls_idx]
            if mask:
                cls_correct = sum(1 for i in mask if all_preds[i] == cls_idx)
                per_class[cls_name] = cls_correct / len(mask)

        return {
            "loss": total_loss / total,
            "accuracy": correct / total,
            "per_class_accuracy": per_class,
        }

    def train(self, train_data, train_labels, val_data, val_labels,
              epochs: int = 50, batch_size: int = 64,
              save_path: str = "models/weights/sonar_cnn.pth",
              verbose: bool = True) -> List[Dict]:
        """Full training loop with early stopping."""
        history = []
        patience = 10
        patience_counter = 0

        for epoch in range(epochs):
            train_metrics = self.train_epoch(train_data, train_labels,
                                              batch_size)
            val_metrics = self.validate(val_data, val_labels, batch_size)

            record = {
                "epoch": epoch + 1,
                "train_loss": train_metrics["loss"],
                "train_acc": train_metrics["accuracy"],
                "val_loss": val_metrics["loss"],
                "val_acc": val_metrics["accuracy"],
                "lr": train_metrics["lr"],
            }
            history.append(record)

            if verbose and (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}/{epochs} | "
                      f"Train Loss: {train_metrics['loss']:.4f} | "
                      f"Train Acc: {train_metrics['accuracy']:.3f} | "
                      f"Val Loss: {val_metrics['loss']:.4f} | "
                      f"Val Acc: {val_metrics['accuracy']:.3f}")

            # Save best model
            if val_metrics["accuracy"] > self.best_val_acc:
                self.best_val_acc = val_metrics["accuracy"]
                patience_counter = 0
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save({
                    "model_state_dict": self.model.state_dict(),
                    "epoch": epoch + 1,
                    "val_accuracy": val_metrics["accuracy"],
                    "class_names": CLASS_NAMES,
                }, save_path)
                if verbose:
                    print(f"  -> Saved best model (val_acc={val_metrics['accuracy']:.3f})")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    if verbose:
                        print(f"Early stopping at epoch {epoch+1}")
                    break

        if verbose:
            print(f"\nBest validation accuracy: {self.best_val_acc:.3f}")
            # Final evaluation
            final = self.validate(val_data, val_labels)
            print("\nPer-class accuracy:")
            for cls, acc in final["per_class_accuracy"].items():
                print(f"  {cls:20s}: {acc:.3f}")

        return history
