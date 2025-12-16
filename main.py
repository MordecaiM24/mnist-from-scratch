from tensorflow import keras
import numpy as np
from keras.datasets import mnist

(X_train, y_train), (X_test, y_test) = mnist.load_data()

x_train = X_train.reshape(X_train.shape[0], -1)
x_train = x_train / 255

w_1 = np.random.randn(784, 128) * np.sqrt(
    2.0 / 784
)  # He normalization to prevent exploding gradients
b_1 = np.zeros(128)
w_2 = np.random.randn(128, 10) * np.sqrt(2.0 / 128)
b_2 = np.zeros(10)


def relu(x):
    return np.maximum(0, x)


def relu_prime(x):
    return (x > 0).astype(x.dtype)


def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def forward_pass(X):
    z_1 = (X @ w_1) + b_1
    a_1 = relu(z_1)
    z_2 = (a_1 @ w_2) + b_2
    a_2 = softmax(z_2)

    return a_2, z_2, a_1, z_1


a_2, z_2, a_1, z_1 = forward_pass(x_train)
a_2.shape, z_2.shape, a_1.shape, z_1.shape
y_training = np.zeros((y_train.shape[0], 10))

# for i in range(y_training.shape[0]):
#     idx = y_train[i]
#     y_training[i][idx] = 1

## alternatively:
# y_training[np.arange(len(y_train)), y_train] = 1

## also alternatively:
y_training = np.eye(10)[y_train]


def backprop(X, a_2, z_2, a_1, z_1, y):
    pred = np.argmax(a_2, axis=1)
    labels = np.argmax(y, axis=1)
    acc = np.mean(pred == labels)
    cost = -np.mean(np.sum(y * np.log(a_2 + 1e-8), axis=1))
    m = X.shape[0]

    dz_2 = a_2 - y
    dw_2 = a_1.T @ dz_2 / m
    db_2 = np.sum(dz_2, axis=0) / m

    da_1 = dz_2 @ w_2.T
    dz_1 = da_1 * relu_prime(z_1)
    dw_1 = X.T @ dz_1 / m
    db_1 = np.sum(dz_1, axis=0) / m

    return dw_2, db_2, dw_1, db_1, cost, acc


batches = np.array_split(x_train, 100)
y_batches = np.array_split(y_training, 100)
epochs = 0

while epochs < 20:
    for i in range(len(batches)):
        lr = 0.1
        batch = batches[i]
        a_2, z_2, a_1, z_1 = forward_pass(batch)
        dw_2, db_2, dw_1, db_1, cost, accuracy = backprop(
            batch, a_2, z_2, a_1, z_1, y_batches[i]
        )

        w_2 -= dw_2 * lr
        b_2 -= db_2 * lr
        w_1 -= dw_1 * lr
        b_1 -= db_1 * lr
    print(f"COST AT EPOCH {epochs} = {cost}")
    print(f"ACCURACY AT EPOCH {epochs} = {accuracy}")
    epochs += 1


x_test = X_test.reshape(X_test.shape[0], -1)
x_test = x_test / 255

y_testing = np.zeros((y_test.shape[0], 10))
y_testing[np.arange(len(y_test)), y_test] = 1

a_2, _, _, _ = forward_pass(x_test)
pred = np.argmax(a_2, axis=1)
labels = np.argmax(y_testing, axis=1)
acc = np.mean(pred == labels)

print(f"Test set accuracy: {acc}")
