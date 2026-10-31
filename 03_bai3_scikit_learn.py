from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from data_preprocessing import load_data


def main():
    X_train, X_test, y_train, y_test = load_data(binary=True)
    logistic_model = LogisticRegression(max_iter=1000)
    logistic_model.fit(X_train, y_train)
    y_pred = logistic_model.predict(X_test)
    binary_report = classification_report(y_test, y_pred, digits=4, zero_division=0)
    print('Logistic Regression - MNIST 0-1')
    print(binary_report)

    X_train, X_test, y_train, y_test = load_data()
    softmax_model = LogisticRegression(max_iter=1000)
    softmax_model.fit(X_train, y_train)
    y_pred = softmax_model.predict(X_test)
    multi_report = classification_report(y_test, y_pred, digits=4, zero_division=0)
    print('Softmax Regression - MNIST 0-9')
    print(multi_report)

    return binary_report, multi_report


if __name__ == '__main__':
    main()
