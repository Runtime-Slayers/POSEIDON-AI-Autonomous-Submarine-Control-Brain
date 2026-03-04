"""
PROJECT POSEIDON - Training Script
====================================
Train the sonar CNN classifier on synthetic data.
Can run locally or on Kaggle with GPU.

Usage:
    python training/train_sonar.py
    python training/train_sonar.py --epochs 100 --batch-size 128
"""

import os
import sys
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.synthetic_data import generate_train_val_test, CLASS_NAMES
from models.sonar_classifier import SonarCNN, SonarTrainer, TORCH_AVAILABLE

if not TORCH_AVAILABLE:
    print("ERROR: PyTorch is required for training.")
    print("Install: pip install torch")
    sys.exit(1)

import torch


def main():
    parser = argparse.ArgumentParser(description="Train POSEIDON Sonar Classifier")
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--samples-per-class', type=int, default=500)
    parser.add_argument('--save-path', type=str, default='models/weights/sonar_cnn.pth')
    parser.add_argument('--device', type=str, default=None)
    args = parser.parse_args()

    print("=" * 60)
    print("  PROJECT POSEIDON - Sonar Classifier Training")
    print("=" * 60)

    # Device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    # Generate data
    print(f"\nGenerating synthetic training data ({args.samples_per_class} samples/class)...")
    start = time.time()
    dataset = generate_train_val_test(
        samples_per_class=args.samples_per_class,
        val_ratio=0.15,
        test_ratio=0.15,
    )
    elapsed = time.time() - start
    print(f"Generated in {elapsed:.1f}s")
    print(f"Train: {len(dataset['train'][0])} | Val: {len(dataset['val'][0])} | Test: {len(dataset['test'][0])}")
    print(f"Classes: {', '.join(CLASS_NAMES)}")

    # Model
    model = SonarCNN()
    print(f"\nModel parameters: {model.count_parameters():,}")

    # Train
    trainer = SonarTrainer(model, device)
    print(f"\nTraining for {args.epochs} epochs (batch size {args.batch_size})...\n")

    history = trainer.train(
        train_data=dataset["train"][0],
        train_labels=dataset["train"][1],
        val_data=dataset["val"][0],
        val_labels=dataset["val"][1],
        epochs=args.epochs,
        batch_size=args.batch_size,
        save_path=args.save_path,
        verbose=True,
    )

    # Final test evaluation
    print("\n" + "=" * 60)
    print("  TEST SET EVALUATION")
    print("=" * 60)
    test_results = trainer.validate(dataset["test"][0], dataset["test"][1])
    print(f"\nTest Accuracy: {test_results['accuracy']:.3f}")
    print(f"Test Loss: {test_results['loss']:.4f}")
    print("\nPer-class accuracy:")
    for cls, acc in test_results["per_class_accuracy"].items():
        bar = "█" * int(acc * 30) + "░" * (30 - int(acc * 30))
        print(f"  {cls:20s} |{bar}| {acc:.3f}")

    print(f"\nModel saved to: {args.save_path}")
    print("Training complete.")


if __name__ == "__main__":
    main()
