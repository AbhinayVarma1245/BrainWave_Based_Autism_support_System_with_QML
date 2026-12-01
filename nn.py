

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# 📂 LOAD DATA


data = np.load("p300_nn.npy", allow_pickle=True).item()
X, y = data["data"], data["labels"]

print("Shape:", X.shape)
print("Label distribution:", np.bincount(y))


# 🔥 SPLIT


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)


# 🔥 CONVERT TO TENSOR


X_train = torch.tensor(X_train, dtype=torch.float32)
X_test  = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
y_test  = torch.tensor(y_test, dtype=torch.float32)


# 🧠 CLASSICAL CNN


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(8, 16, kernel_size=5)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=5)
        self.pool = nn.MaxPool1d(2)

        self.fc1 = nn.Linear(32 * 47, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

cnn_model = CNN()

# Loss + Optimizer
pos_weight = torch.tensor([(y_train == 0).sum() / (y_train == 1).sum()])
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(cnn_model.parameters(), lr=0.001)


# 🧠 TRAIN CNN


print("\n🧠 Training CNN...")

epochs = 20

for epoch in range(epochs):
    optimizer.zero_grad()
    outputs = cnn_model(X_train).squeeze()
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")


# 🧠 EVALUATE CNN


with torch.no_grad():
    preds = torch.sigmoid(cnn_model(X_test).squeeze())
    y_pred_cnn = (preds > 0.7)

cnn_results = {
    "accuracy": accuracy_score(y_test, y_pred_cnn),
    "precision": precision_score(y_test, y_pred_cnn, zero_division=0),
    "recall": recall_score(y_test, y_pred_cnn, zero_division=0),
    "f1": f1_score(y_test, y_pred_cnn, zero_division=0)
}

print("\n🧠 CNN Results:", cnn_results)


# ⚛️ QNN (FINAL FIXED — NO TorchLayer)


import pennylane as qml

# Reduce dataset (IMPORTANT)
n_qnn = 300
X_train_qnn = X_train[:n_qnn]
y_train_qnn = y_train[:n_qnn]

X_test_qnn = X_test[:150]
y_test_qnn = y_test[:150]

n_qubits = 4
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def circuit(inputs, weights):
    for i in range(n_qubits):
        qml.RY(inputs[i], wires=i)
    qml.templates.BasicEntanglerLayers(weights, wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

# Trainable weights
weights = torch.randn(2, n_qubits, requires_grad=True)

# Classical layers
fc_in = nn.Linear(8 * 200, n_qubits)
fc_out = nn.Linear(n_qubits, 1)

params = list(fc_in.parameters()) + [weights] + list(fc_out.parameters())

optimizer_q = optim.Adam(params, lr=0.01)
pos_weight_q = torch.tensor([len(y_train_qnn) / y_train_qnn.sum()])
criterion_q = nn.BCEWithLogitsLoss(pos_weight=pos_weight_q)

print("\n⚛️ Training QNN...")

epochs_q = 15

for epoch in range(epochs_q):
    total_loss = 0

    for i in range(len(X_train_qnn)):
        optimizer_q.zero_grad()

        x = X_train_qnn[i].view(1, -1)
        x = torch.relu(fc_in(x)).squeeze()  # → shape (4,)

        q_out = circuit(x, weights)  # quantum layer
        q_out = torch.stack(q_out).float()

        output = fc_out(q_out)
        y_true = y_train_qnn[i].view(1)

        loss = criterion_q(output, y_true)
        loss.backward()
        optimizer_q.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")


# ⚛️ EVALUATE


y_pred_qnn = []

with torch.no_grad():
    for i in range(len(X_test_qnn)):
        x = X_test_qnn[i].view(1, -1)
        x = torch.relu(fc_in(x)).squeeze()

        q_out = circuit(x, weights)
        q_out = torch.stack(q_out).float()

        pred = torch.sigmoid(fc_out(q_out)).item()
        y_pred_qnn.append(1 if pred > 0.5 else 0)

y_pred_qnn = np.array(y_pred_qnn)

qnn_results = {
    "accuracy": accuracy_score(y_test_qnn, y_pred_qnn),
    "precision": precision_score(y_test_qnn, y_pred_qnn, zero_division=0),
    "recall": recall_score(y_test_qnn, y_pred_qnn, zero_division=0),
    "f1": f1_score(y_test_qnn, y_pred_qnn, zero_division=0)
}

print("\n⚛️ QNN Results:", qnn_results)

# 💾 SAVE MODELS


torch.save(cnn_model.state_dict(), "cnn_model.pth")
torch.save({
    "fc_in": fc_in.state_dict(),
    "fc_out": fc_out.state_dict(),
    "weights": weights.detach()
}, "qnn_model.pth")
print("\n💾 Models saved:")
print(" - cnn_model.pth")
print(" - qnn_model.pth")

# Shape: (33583, 8, 200)
# Label distribution: [27988  5595]

# 🧠 Training CNN...
# Epoch 1, Loss: 1.1585
# Epoch 2, Loss: 1.1507
# Epoch 3, Loss: 1.1433
# Epoch 4, Loss: 1.1335
# Epoch 5, Loss: 1.1225
# Epoch 6, Loss: 1.1107
# Epoch 7, Loss: 1.0996
# Epoch 8, Loss: 1.0893
# Epoch 9, Loss: 1.0812
# Epoch 10, Loss: 1.0760
# Epoch 11, Loss: 1.0722
# Epoch 12, Loss: 1.0679
# Epoch 13, Loss: 1.0620
# Epoch 14, Loss: 1.0550
# Epoch 15, Loss: 1.0487
# Epoch 16, Loss: 1.0433
# Epoch 17, Loss: 1.0390
# Epoch 18, Loss: 1.0350
# Epoch 19, Loss: 1.0307
# Epoch 20, Loss: 1.0262

# 🧠 CNN Results: {'accuracy': 0.8329611433675748, 'precision': 0.4971537001897533, 'recall': 0.23413762287756926, 'f1': 0.3183475091130012}

# ⚛️ Training QNN...
# Epoch 1, Loss: 390.6898
# Epoch 2, Loss: 372.9435
# Epoch 3, Loss: 364.4313
# Epoch 4, Loss: 370.3761
# Epoch 5, Loss: 372.8212
# Epoch 6, Loss: 371.6658
# Epoch 7, Loss: 366.9943
# Epoch 8, Loss: 374.6422
# Epoch 9, Loss: 364.7991
# Epoch 10, Loss: 373.9648
# Epoch 11, Loss: 368.0194
# Epoch 12, Loss: 369.0491
# Epoch 13, Loss: 375.4958
# Epoch 14, Loss: 370.0816
# Epoch 15, Loss: 358.6522

# ⚛️ QNN Results: {'accuracy': 0.89333333333333335, 'precision': 00.26881720430107525, 'recall': 0.7575757575757576, 'f1': 0.3968253968253968}
