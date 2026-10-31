from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report

from data_preprocessing import load_data


class SoftmaxRegression:
    def __init__(self, learning_rate=0.1, epochs=500, n_classes=10):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.n_classes = n_classes

    def softmax(self, z):
        z = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def loss_function(self, Y, P):
        P = np.clip(P, 1e-15, 1)
        return -np.sum(Y * np.log(P)) / len(Y)

    def fit(self, X, y):
        Y = np.eye(self.n_classes, dtype=np.float32)[y]
        self.W = np.zeros((X.shape[1], self.n_classes), dtype=np.float32)
        self.b = np.zeros(self.n_classes, dtype=np.float32)
        self.losses = [float(self.loss_function(Y, self.predict_proba(X)))]

        for epoch in range(self.epochs):
            P = self.predict_proba(X)
            error = P - Y
            dW = X.T @ error / len(X)
            db = np.mean(error, axis=0)
            self.W = self.W - self.learning_rate * dW
            self.b = self.b - self.learning_rate * db

            loss = self.loss_function(Y, self.predict_proba(X))
            self.losses.append(float(loss))
        return self

    def predict_proba(self, X):
        return self.softmax(X @ self.W + self.b)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


def main():
    X_train, X_test, y_train, y_test = load_data()
    Path('results/bai2_softmax_numpy').mkdir(parents=True, exist_ok=True)

    model = SoftmaxRegression(learning_rate=0.1, epochs=500, n_classes=10)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, digits=4, zero_division=0)
    print(report)

    plt.figure(figsize=(8, 4))
    plt.plot(range(model.epochs + 1), model.losses)
    plt.xlabel('Epoch')
    plt.ylabel('Train loss')
    plt.title('Softmax Regression - MNIST 0 den 9')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/bai2_softmax_numpy/training_loss.png', dpi=160)
    plt.close()
    return report


if __name__ == '__main__':
    main()
