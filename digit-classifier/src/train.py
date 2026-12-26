from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset import build_dataset, split_dataset
from model import DigitMLP


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a local NumPy neural network for digit classification.")
    parser.add_argument("--samples-per-class", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    MODEL_DIR.mkdir(exist_ok=True)
    x, y = build_dataset(samples_per_class=args.samples_per_class)
    x_train, y_train, x_val, y_val, x_test, y_test = split_dataset(x, y)

    model = DigitMLP(hidden_size=args.hidden_size)
    history = model.fit(
        x_train,
        y_train,
        x_val,
        y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )

    test_loss, test_accuracy = model.loss_and_accuracy(x_test, y_test)
    model.save(str(MODEL_DIR / "digit_mlp.npz"))

    metrics = {
        "samples": int(len(y)),
        "train_samples": int(len(y_train)),
        "validation_samples": int(len(y_val)),
        "test_samples": int(len(y_test)),
        "hidden_size": args.hidden_size,
        "epochs": args.epochs,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "history": history.__dict__,
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved model: {MODEL_DIR / 'digit_mlp.npz'}")
    print(f"Test accuracy: {test_accuracy:.3f}")


if __name__ == "__main__":
    main()
