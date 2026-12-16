import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# =========================================================
# 1. Load Breast Cancer Data, Scale Features & Create Dataset
# =========================================================
data = load_breast_cancer()
X, y = data.data, data.target

# Stratified 80/20 train-validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize features (fit only on train to prevent data leakage)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

class CsvDataset(Dataset):
    def __init__(self, features, labels):
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_dataset = CsvDataset(X_train_scaled, y_train)
val_dataset = CsvDataset(X_val_scaled, y_val)

# =========================================================
# 2. Create Train / Validation DataLoaders
# =========================================================
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# =========================================================
# 3. Build MLP(nn.Module) & Print Parameter Count
# =========================================================
class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

model = MLP(input_dim=X_train_scaled.shape[1])
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

# =========================================================
# 4. Training Loop (40 Epochs, Adam, Early Stopping)
# =========================================================
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

epochs = 40
patience = 8
best_val_loss = float("inf")
best_val_acc = 0.0
best_epoch = 0
epochs_no_improve = 0
best_weights = None

def evaluate(net, loader):
    net.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for features, labels in loader:
            logits = net(features)
            loss = criterion(logits, labels)
            total_loss += loss.item() * len(labels)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += len(labels)
    return total_loss / total, correct / total

for epoch in range(1, epochs + 1):
    model.train()
    running_loss = 0.0

    for features, labels in train_loader:
        optimizer.zero_grad()          # 1. Clear gradients
        logits = model(features)       # 2. Forward pass
        loss = criterion(logits, labels)  # 3. Compute loss
        loss.backward()                # 4. Backpropagation
        optimizer.step()               # 5. Update weights
        running_loss += loss.item() * len(labels)

    train_loss = running_loss / len(train_dataset)
    val_loss, val_acc = evaluate(model, val_loader)

    print(
        f"Epoch {epoch:02d}/{epochs:02d} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.4f}"
    )

    # Track best model and apply early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_val_acc = val_acc
        best_epoch = epoch
        best_weights = copy.deepcopy(model.state_dict())
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= patience:
            print(f"\nEarly stopping triggered at epoch {epoch} (no improvement for {patience} epochs).")
            break

# =========================================================
# 5. Save Best state_dict, Reload in eval() Mode & Verify
# =========================================================
save_path = "best_mlp_breast_cancer.pt"
torch.save(best_weights, save_path)

reloaded_model = MLP(input_dim=X_train_scaled.shape[1])
reloaded_model.load_state_dict(torch.load(save_path, weights_only=True))
reloaded_model.eval()

_, reloaded_acc = evaluate(reloaded_model, val_loader)

# =========================================================
# 6. Compare with Scikit-Learn Logistic Regression
# =========================================================
sk_clf = LogisticRegression(max_iter=1000, random_state=42)
sk_clf.fit(X_train_scaled, y_train)
sk_preds = sk_clf.predict(X_val_scaled)
sk_acc = accuracy_score(y_val, sk_preds)

print("\n=== Expected Output Summary ===")
print(f"Params: {total_params:,} | Best val accuracy {best_val_acc:.2f} at epoch {best_epoch}")
print(f"Reloaded model accuracy: {reloaded_acc:.2f} (identical: {np.isclose(best_val_acc, reloaded_acc)})")
print(f"Scikit-Learn Logistic Regression val accuracy: {sk_acc:.2f}")