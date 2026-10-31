from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report

from data_preprocessing import load_data


class LogisticRegression:
    def __init__(self, learning_rate=0.1, epochs=500):
        self.learning_rate = learning_rate
        self.epochs = epochs

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def loss_function(self, y, p):
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def fit(self, X, y):
        self.w = np.zeros(X.shape[1], dtype=np.float32)
        self.b = 0.0
        self.losses = [float(self.loss_function(y, self.predict_proba(X)))]

        for epoch in range(self.epochs):
            p = self.predict_proba(X)
            error = p - y
            dw = X.T @ error / len(X)
            db = np.mean(error)
            self.w = self.w - self.learning_rate * dw
            self.b = self.b - self.learning_rate * db

            loss = self.loss_function(y, self.predict_proba(X))
            self.losses.append(float(loss))
        return self

    def predict_proba(self, X):
        return self.sigmoid(X @ self.w + self.b)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


def main():
    X_train, X_test, y_train, y_test = load_data(binary=True)
    Path('results/bai1_logistic_numpy').mkdir(parents=True, exist_ok=True)

    model = LogisticRegression(learning_rate=0.1, epochs=500)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, digits=4, zero_division=0)
    print(report)

    plt.figure(figsize=(8, 4))
    plt.plot(range(model.epochs + 1), model.losses)
    plt.xlabel('Epoch')
    plt.ylabel('Train loss')
    plt.title('Logistic Regression - MNIST 0 va 1')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/bai1_logistic_numpy/training_loss.png', dpi=160)
    plt.close()
    return report


if __name__ == '__main__':
    main()
