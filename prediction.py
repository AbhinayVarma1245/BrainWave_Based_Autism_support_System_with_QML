
import numpy as np
import joblib
import torch
import torch.nn as nn
import pennylane as qml

print("🔄 Loading models...")


# 🔵 LOAD SVM


svm = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")


# 📂 LOAD DATA


data_svm = np.load("p300_svm.npy", allow_pickle=True).item()
X_svm, y = data_svm["data"], data_svm["labels"]

data_nn = np.load("p300_nn.npy", allow_pickle=True).item()
X_nn = data_nn["data"]


# ⚛️ LOAD QSVM (FINAL FIX)


qsvm = joblib.load("qsvm_model.pkl")

from sklearn.decomposition import PCA
from qiskit.circuit.library import zz_feature_map
from qiskit_machine_learning.kernels import FidelityQuantumKernel

# 🔥 MUST MATCH TRAINING (you used PCA=6 earlier)
feature_dim = 6

# Fast PCA recreation
pca_qsvm = PCA(n_components=feature_dim)
pca_qsvm.fit(X_svm[:2000])

# 🔥 Build reference set (size must match QSVM training)
n_train = 300   # because you trained on 150+150

X_ref = X_svm[:n_train]
X_ref_scaled = scaler.transform(X_ref)
X_ref_q = pca_qsvm.transform(X_ref_scaled)

# Quantum kernel
feature_map = zz_feature_map(feature_dimension=feature_dim, reps=1)
kernel = FidelityQuantumKernel(feature_map=feature_map)


# 🧠 LOAD CNN


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(8, 16, 5)
        self.conv2 = nn.Conv1d(16, 32, 5)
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
cnn_model.load_state_dict(torch.load("cnn_model.pth"))
cnn_model.eval()


# ⚛️ LOAD QNN


n_qubits = 4
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def circuit(inputs, weights):
    for i in range(n_qubits):
        qml.RY(inputs[i], wires=i)
    qml.templates.BasicEntanglerLayers(weights, wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

qnn_data = torch.load("qnn_model.pth")

fc_in = nn.Linear(8 * 200, n_qubits)
fc_out = nn.Linear(n_qubits, 1)

fc_in.load_state_dict(qnn_data["fc_in"])
fc_out.load_state_dict(qnn_data["fc_out"])
weights = qnn_data["weights"].float()

fc_in.eval()
fc_out.eval()


# 🔢 INPUT


idx = int(input(f"Enter sample index (0 to {len(X_nn)-1}): "))

sample_svm = X_svm[idx].reshape(1, -1)
sample_nn = X_nn[idx]
true_label = y[idx]


# 🔵 SVM


sample_scaled = scaler.transform(sample_svm)
pred_svm = svm.predict(sample_scaled)[0]


# ⚛️ QSVM (FINAL WORKING)


sample_q = pca_qsvm.transform(sample_scaled)
K_test = kernel.evaluate(x_vec=sample_q, y_vec=X_ref_q)

pred_qsvm = qsvm.predict(K_test)[0]


# 🧠 CNN


with torch.no_grad():
    x = torch.tensor(sample_nn, dtype=torch.float32).unsqueeze(0)
    pred = torch.sigmoid(cnn_model(x)).item()
    pred_cnn = int(pred > 0.6)


# ⚛️ QNN


with torch.no_grad():
    x = torch.tensor(sample_nn, dtype=torch.float32).view(1, -1)
    x = torch.relu(fc_in(x)).squeeze()

    q_out = circuit(x, weights)
    q_out = torch.stack(q_out).float()

    pred = torch.sigmoid(fc_out(q_out)).item()
    pred_qnn = int(pred > 0.5)


# OUTPUT


label_map = {
    0: "No Response ❌",
    1: "P300 Detected ✅"
}

print("\n🔮 Predictions:")
print("SVM  :", label_map[pred_svm])
print("QSVM :", label_map[pred_qsvm])
print("CNN  :", label_map[pred_cnn])
print("QNN  :", label_map[pred_qnn])

print("\n🎯 True Label:", label_map[int(true_label)])
print("\n✅ Done")