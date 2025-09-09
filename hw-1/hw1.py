import matplotlib
import numpy as np

matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from tqdm import tqdm

# The Given Small Dataset
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
Y = np.array([[0], [1], [1], [1]])


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# Initialize weights for visualization
# Please note the dimensions and data types of both weights between input and
# hidden layer, and
# between hidden layer and output layer
np.random.seed(42)
hidden_size = 2
input_size = 2
output_size = 1
W1 = np.random.randn(input_size, hidden_size) * 0.01
b1 = np.zeros((1, hidden_size))
W2 = np.random.randn(hidden_size, output_size) * 0.01
b2 = np.zeros((1, output_size))


# this function computes forward propagation of the input X through the network.
# Inputs:
# X: input,
# W1: weights between input and hidden layer
# b1: bias weights between input and hidden layer.
# W2: weights between hidden layer and output layer
# b2: bias weights between hidden layer and output layer.
# Returns:
# Z1: net weighted sum at hidden layer neurons
# A1: activated outputs by the hidden layer neurons
# Z2: net weighted sum at output layer neuron
# A2: activated output by the output layer neuron.


def forward_propagation(X, W1, b1, W2, b2):
    n = X.shape[0]  # num of samples
    Z1 = np.zeros((n, hidden_size))
    A1 = np.zeros((n, hidden_size))
    Z2 = np.zeros((n, output_size))
    A2 = np.zeros((n, output_size))
    # @TODO: Your code begins here...
    Z1 = np.matmul(X, W1) + b1
    A1 = sigmoid(Z1)
    Z2 = np.matmul(A1, W2) + b2
    A2 = sigmoid(Z2)
    return Z1, A1, Z2, A2


def backward(Z1, A1, Z2, A2, Y):
    m = X.shape[1]  # number of features per sample
    dW1 = np.zeros((m, hidden_size))
    db1 = np.zeros((m, hidden_size))
    dW2 = np.zeros((m, output_size))
    db2 = np.zeros((m, output_size))
    # @TODO: Your code begins here...
    dZ2 = (A2 - Y) * (A2 * (1 - A2)) / m  # (n,1)
    dW2 = A1.T @ dZ2  # (hidden_size, output_size)
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    # Backprop to hidden layer
    dA1 = dZ2 @ W2.T  # (n, hidden_size)
    dZ1 = dA1 * (A1 * (1 - A1))  # (n, hidden_size)
    dW1 = X.T @ dZ1  # (input_size, hidden_size)
    db1 = np.sum(dZ1, axis=0, keepdims=True)
    return dW1, db1, dW2, db2


def update_weights(W1, b1, W2, b2, dW1, db1, dW2, db2):
    # @TODO: Your code begins here...
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2
    return W1, b1, W2, b2


def mse_loss(Y_true, Y_pred):
    return 0.5 * np.mean((Y_pred - Y_true) ** 2)


losses = []

# The training loop for visualization
learning_rate = 0.1
epochs = 10000
for epoch in tqdm(range(epochs)):
    # Forward propagation
    Z1, A1, Z2, A2 = forward_propagation(X, W1, b1, W2, b2)

    # after forward_propagation
    losses.append(mse_loss(Y, A2))

    # Backward propagation
    dW1, db1, dW2, db2 = backward(Z1, A1, Z2, A2, Y)
    # Update parameters
    W1, b1, W2, b2 = update_weights(W1, b1, W2, b2, dW1, db1, dW2, db2)

# Generate a grid of points to visualize decision boundary
x1 = np.linspace(-0.5, 1.5, 100)
x2 = np.linspace(-0.5, 1.5, 100)
xx1, xx2 = np.meshgrid(x1, x2)
grid = np.c_[xx1.ravel(), xx2.ravel()]
# Predict on the grid
_, _, _, Y_pred = forward_propagation(grid, W1, b1, W2, b2)
Y_pred = Y_pred.reshape(xx1.shape)
# Plot decision boundary
plt.figure(figsize=(8, 6))
plt.contourf(xx1, xx2, Y_pred, levels=[0, 0.5, 1], alpha=0.6, cmap="coolwarm")
plt.scatter(X[:, 0], X[:, 1], c=Y.ravel(), edgecolors="k", cmap="coolwarm", s=100)
plt.title("Decision Boundary for the Small Data Problem")
plt.xlabel("x1")
plt.ylabel("x2")
plt.colorbar(label="Prediction Confidence")
plt.show()
# @TODO: Please draw epoch-loss plot here...

plt.figure(figsize=(7, 4))
plt.plot(losses)
plt.title("Training Loss (MSE) over Epochs")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.show()

# Predictions on training data after training
_, _, _, final_preds = forward_propagation(X, W1, b1, W2, b2)

print("\nFinal predictions vs targets:")
for x, y, p in zip(X, Y, final_preds):
    print(f"Input: {x}  Target: {y[0]}  Predicted: {p[0]:.4f}")
