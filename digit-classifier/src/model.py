from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def one_hot(labels: np.ndarray, classes: int = 10) -> np.ndarray:
    encoded = np.zeros((labels.shape[0], classes), dtype=np.float32)
    encoded[np.arange(labels.shape[0]), labels] = 1.0
    return encoded


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


@dataclass
class TrainHistory:
    train_loss: list[float]
    train_accuracy: list[float]
    validation_loss: list[float]
    validation_accuracy: list[float]


class DigitMLP:
    def __init__(
        self,
        input_size: int = 784,
        hidden_size: int = 128,
        output_size: int = 10,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.w1 = (rng.standard_normal((input_size, hidden_size)) * np.sqrt(2 / input_size)).astype(np.float32)
        self.b1 = np.zeros((1, hidden_size), dtype=np.float32)
        self.w2 = (rng.standard_normal((hidden_size, output_size)) * np.sqrt(2 / hidden_size)).astype(np.float32)
        self.b2 = np.zeros((1, output_size), dtype=np.float32)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = x @ self.w1 + self.b1
        a1 = np.maximum(z1, 0)
        logits = a1 @ self.w2 + self.b2
        probs = softmax(logits)
        return z1, a1, probs

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        _, _, probs = self.forward(x.astype(np.float32))
        return probs

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=1)

    def loss_and_accuracy(self, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        probs = self.predict_proba(x)
        eps = 1e-8
        loss = -np.mean(np.log(probs[np.arange(y.shape[0]), y] + eps))
        accuracy = float(np.mean(np.argmax(probs, axis=1) == y))
        return float(loss), accuracy

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 25,
        batch_size: int = 64,
        learning_rate: float = 0.05,
        seed: int = 7,
    ) -> TrainHistory:
        rng = np.random.default_rng(seed)
        history = TrainHistory([], [], [], [])

        for _ in range(epochs):
            order = rng.permutation(x_train.shape[0])
            x_train = x_train[order]
            y_train = y_train[order]

            for start in range(0, x_train.shape[0], batch_size):
                end = start + batch_size
                xb = x_train[start:end]
                yb = y_train[start:end]
                y_onehot = one_hot(yb)

                z1, a1, probs = self.forward(xb)
                batch_count = xb.shape[0]

                dlogits = (probs - y_onehot) / batch_count
                dw2 = a1.T @ dlogits
                db2 = np.sum(dlogits, axis=0, keepdims=True)

                da1 = dlogits @ self.w2.T
                dz1 = da1 * (z1 > 0)
                dw1 = xb.T @ dz1
                db1 = np.sum(dz1, axis=0, keepdims=True)

                self.w1 -= learning_rate * dw1
                self.b1 -= learning_rate * db1
                self.w2 -= learning_rate * dw2
                self.b2 -= learning_rate * db2

            train_loss, train_acc = self.loss_and_accuracy(x_train, y_train)
            val_loss, val_acc = self.loss_and_accuracy(x_val, y_val)
            history.train_loss.append(train_loss)
            history.train_accuracy.append(train_acc)
            history.validation_loss.append(val_loss)
            history.validation_accuracy.append(val_acc)

        return history

    def save(self, path: str) -> None:
        np.savez(path, w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2)

    @classmethod
    def load(cls, path: str) -> "DigitMLP":
        data = np.load(path)
        model = cls()
        model.w1 = data["w1"].astype(np.float32)
        model.b1 = data["b1"].astype(np.float32)
        model.w2 = data["w2"].astype(np.float32)
        model.b2 = data["b2"].astype(np.float32)
        return model
