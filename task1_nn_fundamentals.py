import matplotlib.pyplot as plt
import numpy as np
import torch

# =========================================================
# 1. Activation & Loss Functions in NumPy
# =========================================================
def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    return (z > 0).astype(float)

def sigmoid(z):
    z = np.clip(z, -500, 500)  # Prevent overflow for large learning rates
    return 1.0 / (1.0 + np.exp(-z))

def softmax(z):
    z = np.array(z, dtype=float)
    exp_z = np.exp(z - np.max(z))  # Numerical stability shift
    return exp_z / np.sum(exp_z)

def mse(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    return np.mean((y_true - y_pred) ** 2)

def cross_entropy(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.clip(y_pred, 1e-12, 1.0 - 1e-12)  # Avoid log(0)
    return -np.mean(y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred))

print("=== 1. Softmax Check ===")
sm_out = softmax([2.0, 1.0, 0.1])
print(f"softmax([2.0, 1.0, 0.1]) = {np.round(sm_out, 3)}\n")

# =========================================================
# 2. Gradient Verification with PyTorch Autograd
# =========================================================
w = torch.tensor(1.0, requires_grad=True)
x = torch.tensor(2.0)
b = torch.tensor(0.0, requires_grad=True)
t = torch.tensor(10.0)

loss = (w * x + b - t) ** 2
loss.backward()

print("=== 2. PyTorch Autograd Check ===")
print(f"Autograd: w.grad = {w.grad.item()}, b.grad = {b.grad.item()}\n")

# =========================================================
# 3. 2-4-1 Neural Network on XOR in NumPy
# =========================================================
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

def train_xor_network(lr=0.5, epochs=5000, seed=42):
    rng = np.random.default_rng(seed)

    # Xavier/He-style initialization for 2 -> 4 -> 1
    W1 = rng.normal(0, 0.8, size=(2, 4))
    b1 = np.zeros((1, 4))
    W2 = rng.normal(0, 0.8, size=(4, 1))
    b2 = np.zeros((1, 1))

    losses = []
    m = X.shape[0]

    for _ in range(epochs):
        # Forward pass
        z1 = X @ W1 + b1
        a1 = relu(z1)
        z2 = a1 @ W2 + b2
        y_hat = sigmoid(z2)

        # Binary Cross-Entropy Loss
        loss_val = cross_entropy(y, y_hat)
        losses.append(loss_val)

        # Backward pass (BCE + Sigmoid simplifies to y_hat - y)
        dz2 = (y_hat - y) / m
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ W2.T
        dz1 = da1 * relu_derivative(z1)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # Gradient Descent update
        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

    # Final forward pass
    final_preds = sigmoid(relu(X @ W1 + b1) @ W2 + b2)
    return losses, final_preds.flatten()

# Train with lr=0.5 for 5000 epochs
losses_05, preds_05 = train_xor_network(lr=0.5, epochs=5000)

print("=== 3. XOR Predictions (lr=0.5, 5000 epochs) ===")
print(f"XOR predictions after training: {np.round(preds_05, 2)}\n")

# =========================================================
# 4. Plot Loss Curves for lr = 0.01, 0.5, and 5.0
# =========================================================
losses_001, _ = train_xor_network(lr=0.01, epochs=5000)
losses_5, _ = train_xor_network(lr=5.0, epochs=5000)

plt.figure(figsize=(10, 5))
plt.plot(losses_001, label="lr = 0.01 (Slow Learning)", linewidth=2)
plt.plot(losses_05, label="lr = 0.5 (Optimal Convergence)", linewidth=2)
plt.plot(losses_5, label="lr = 5.0 (Overshooting / Divergence)", linewidth=2, alpha=0.8)
plt.title("XOR 2-4-1 Neural Network: BCE Loss Across Learning Rates")
plt.xlabel("Epochs")
plt.ylabel("Binary Cross-Entropy Loss")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("task1_xor_loss_curves.png", dpi=150)
plt.show()
print("Saved loss curve plot to 'task1_xor_loss_curves.png'")