

import os
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt

# ---------------- CONFIG ---------------- #
DATA_PATH = "data"
FS = 250

WINDOW = int(0.8 * FS)      # 800 ms
BASELINE = int(0.2 * FS)    # 200 ms

# ---------------- FILTER ---------------- #
def bandpass_filter(data, low=0.1, high=30, fs=250, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [low/nyq, high/nyq], btype='band')
    return filtfilt(b, a, data, axis=0)

# ---------------- FEATURE EXTRACTION ---------------- #
def extract_features(epoch):
    # epoch: (channels, time)
    features = []

    # mean
    features.extend(np.mean(epoch, axis=1))

    # std
    features.extend(np.std(epoch, axis=1))

    # P300 peak (~250–500 ms)
    start = int(0.25 * FS)
    end   = int(0.5 * FS)
    features.extend(np.max(epoch[:, start:end], axis=1))

    # energy
    features.extend(np.sum(epoch**2, axis=1))

    return np.array(features)

# ---------------- STORAGE ---------------- #
all_epochs = []
all_labels = []

files = sorted([f for f in os.listdir(DATA_PATH) if f.endswith(".mat")])
print("📂 Found files:", files)

# ---------------- MAIN LOOP ---------------- #
for file in files:
    print(f"\n🔵 Processing {file}")

    mat = loadmat(os.path.join(DATA_PATH, file))
    data_struct = mat['data'][0, 0]

    X_raw = data_struct['X']      # (time, channels)
    flash = data_struct['flash']  # (events, 4)

    # 🔥 FILTER FIRST
    X_raw = bandpass_filter(X_raw)

    epochs = []
    labels = []

    for f in flash:
        t = int(f[0])
        label = int(f[-1])  # original: 1 or 2

        # skip invalid
        if t < BASELINE or t + WINDOW >= X_raw.shape[0]:
            continue

        # extract
        segment = X_raw[t:t+WINDOW, :]
        baseline = X_raw[t-BASELINE:t, :]

        # baseline correction
        segment = segment - np.mean(baseline, axis=0)

        # normalize per channel
        segment = (segment - np.mean(segment, axis=0)) / (np.std(segment, axis=0) + 1e-8)

        epochs.append(segment)
        labels.append(label)

    epochs = np.array(epochs)
    labels = np.array(labels)

    print("  Extracted:", epochs.shape)

    # (samples, time, channels) → (samples, channels, time)
    epochs = epochs.transpose(0, 2, 1)

    all_epochs.append(epochs)
    all_labels.append(labels)

# ---------------- MERGE ---------------- #
X_nn = np.vstack(all_epochs)
y = np.hstack(all_labels)

print("\n📊 BEFORE LABEL FIX")
print("X_nn:", X_nn.shape)
print("y:", y.shape)
print("Raw labels:", np.bincount(y))

# ---------------- LABEL FIX ---------------- #
# 1 → non-target (0), 2 → target (1)
y = np.where(y == 2, 1, 0)

print("\n📊 AFTER LABEL FIX")
print("Labels:", np.bincount(y))

# ---------------- CLEAN ---------------- #
X_nn = np.nan_to_num(X_nn)

# ---------------- SVM FEATURES ---------------- #
print("\n⚙️ Extracting SVM features...")

X_svm = np.array([extract_features(ep) for ep in X_nn])
X_svm = np.nan_to_num(X_svm)

print("X_svm:", X_svm.shape)

# ---------------- SAVE ---------------- #
np.save("p300_nn.npy", {
    "data": X_nn,
    "labels": y
})

np.save("p300_svm.npy", {
    "data": X_svm,
    "labels": y
})

print("\n✅ Saved:")
print(" - p300_nn.npy (for NN)")
print(" - p300_svm.npy (for SVM)")