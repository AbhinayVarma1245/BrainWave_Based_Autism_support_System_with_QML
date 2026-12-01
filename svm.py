
import numpy as np
import time
import json
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.utils import shuffle


# 📂 LOAD DATA


data = np.load("p300_svm.npy", allow_pickle=True).item()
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


# 🔥 BALANCE TRAINING DATA (IMPORTANT)



# 🔥 BALANCE TRAINING DATA (FIXED)


from sklearn.utils import shuffle

X_train, y_train = shuffle(X_train, y_train, random_state=42)

X_pos = X_train[y_train == 1]
X_neg = X_train[y_train == 0]

# Take maximum possible equal samples
n = min(len(X_pos), len(X_neg))

X_pos = X_pos[:n]
X_neg = X_neg[:n]

X_train_bal = np.vstack([X_pos, X_neg])
y_train_bal = np.hstack([np.ones(n), np.zeros(n)])

print("\nBalanced training:", X_train_bal.shape)
print("Balanced labels:", np.bincount(y_train_bal.astype(int)))

# 🔥 SCALE


scaler = StandardScaler()
X_train_bal = scaler.fit_transform(X_train_bal)
X_test = scaler.transform(X_test)


# 🔵 CLASSICAL SVM


print("\n🔵 Training Classical SVM...")

start = time.time()

svm = SVC(
    kernel="rbf",
    class_weight="balanced",
    probability=False,
    cache_size=1000,
    gamma="scale"
)

svm.fit(X_train_bal, y_train_bal)

svm_time = time.time() - start

y_pred = svm.predict(X_test)

svm_results = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred, zero_division=0),
    "recall": recall_score(y_test, y_pred, zero_division=0),
    "f1": f1_score(y_test, y_pred, zero_division=0),
    "time": svm_time
}

print("🔵 Classical SVM:", svm_results)


# ⚛️ QSVM (SMALL BALANCED SUBSET)


print("\n⚛️ Training Quantum SVM...")

n_q = 150

X_pos_q = X_train[y_train == 1][:n_q]
X_neg_q = X_train[y_train == 0][:n_q]

X_q = np.vstack([X_pos_q, X_neg_q])
y_q = np.hstack([np.ones(n_q), np.zeros(n_q)])

print("QSVM subset shape:", X_q.shape)
print("QSVM labels:", np.bincount(y_q.astype(int)))

# Scale
scaler_q = StandardScaler()
X_q = scaler_q.fit_transform(X_q)

# PCA
pca = PCA(n_components=6)
X_q = pca.fit_transform(X_q)
# AFTER PCA (QSVM part)
np.save("X_train_q.npy", X_q)
# Quantum kernel
from qiskit.circuit.library import zz_feature_map
from qiskit_machine_learning.kernels import FidelityQuantumKernel

feature_map = zz_feature_map(feature_dimension=6, reps=1)
kernel = FidelityQuantumKernel(feature_map=feature_map)

start = time.time()

K_train = kernel.evaluate(x_vec=X_q)

qsvm = SVC(kernel="precomputed", class_weight="balanced")
qsvm.fit(K_train, y_q)

y_pred_q = qsvm.predict(K_train)

qsvm_time = time.time() - start

qsvm_results = {
    "accuracy": accuracy_score(y_q, y_pred_q),
    "precision": precision_score(y_q, y_pred_q),
    "recall": recall_score(y_q, y_pred_q),
    "f1": f1_score(y_q, y_pred_q),
    "time": qsvm_time
}

print("⚛️ Quantum SVM:", qsvm_results)


# 💾 SAVE


joblib.dump(svm, "svm_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(pca, "pca_qsvm.pkl")
joblib.dump(qsvm, "qsvm_model.pkl")


# 📊 SAVE METRICS


with open("classical_svm_metrics.json", "w") as f:
    json.dump(svm_results, f)

with open("quantum_svm_metrics.json", "w") as f:
    json.dump(qsvm_results, f)


# 📊 PLOTS


models = ["SVM", "QSVM"]

plt.figure()
plt.bar(models, [svm_results["accuracy"], qsvm_results["accuracy"]])
plt.title("Accuracy")
plt.savefig("accuracy.png")

plt.figure()
plt.bar(models, [svm_results["f1"], qsvm_results["f1"]])
plt.title("F1 Score")
plt.savefig("f1.png")

plt.figure()
plt.bar(models, [svm_results["time"], qsvm_results["time"]])
plt.title("Training Time")
plt.savefig("time.png")

print("\n✅ Done")
