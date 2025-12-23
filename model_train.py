"""
Hybrid CRNN–Transformer for CAS vs non-CAS classification
=========================================================

Assumptions:
- A folder with .wav files: data/utterances/
- A labels file: data/labels.txt, with lines like:
    filename.wav,1
    filename2.wav,0

This script:
1. Loads audio + labels
2. Extracts MFCC + log-mel + WPD features
3. Learns a global NMF basis on training data
4. Builds a Hybrid CNN + GRU + Transformer model
5. Trains for binary CAS classification
"""

import os
import csv
from typing import List, Tuple, Dict

import numpy as np
import librosa
import pywt
from sklearn.decomposition import NMF
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             recall_score, confusion_matrix,
                             classification_report, roc_curve)


# ----------------------------------------------------------------------
# 1. CONFIG
# ----------------------------------------------------------------------

DATA_DIR = "data/utterances"
LABELS_FILE = "data/labels.txt"
SR = 16000  # target sampling rate
N_MFCC = 13
N_MELS = 40
WPD_LEVEL = 3
N_NMF_COMPONENTS = 32
MAX_UTTERANCES = None  # set to int to limit for debugging

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 8
EPOCHS = 30
LR = 1e-4


# ----------------------------------------------------------------------
# 2. DATA LOADING
# ----------------------------------------------------------------------

def load_labels(labels_file: str) -> Dict[str, int]:
    """
    Load labels from a CSV- or text-like file.
    Expected format per line: filename,label  (comma or whitespace separated)
    """
    mapping = {}
    with open(labels_file, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) == 0:
                continue
            if len(row) == 1:
                parts = row[0].replace(",", " ").split()
            else:
                parts = row
            if len(parts) < 2:
                continue
            fname = parts[0].strip()
            label = int(parts[1])
            mapping[fname] = label
    return mapping


# ----------------------------------------------------------------------
# 3. FEATURE EXTRACTION
# ----------------------------------------------------------------------

def compute_mfcc_features(y: np.ndarray, sr: int) -> np.ndarray:
    """Compute MFCC + delta + delta-delta (frames x feat_dim)."""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    feat = np.concatenate([mfcc, d1, d2], axis=0)  # (3*N_MFCC, T)
    return feat.T  # (T, 3*N_MFCC)


def compute_logmel(y: np.ndarray, sr: int) -> np.ndarray:
    """Compute log-mel spectrogram (frames x mels)."""
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
    logS = librosa.power_to_db(S + 1e-6)
    return logS.T  # (T, N_MELS)


def compute_wpd_features(y: np.ndarray, sr: int, level: int = WPD_LEVEL) -> np.ndarray:
    """
    Simple WPD feature: decompose signal, compute energy per node,
    then interpolate to frame-rate length.

    This is a simplification; in the paper you treat WPD as a multiresolution
    time–frequency representation feeding into NMF.
    """
    wp = pywt.WaveletPacket(data=y, wavelet='db4', mode='symmetric', maxlevel=level)
    nodes = [node.path for node in wp.get_level(level, order='freq')]
    energies = np.array([np.sum(np.abs(wp[node].data)**2) for node in nodes], dtype=np.float32)
    # Normalize and tile along time to roughly match frame count
    energies = energies / (np.linalg.norm(energies) + 1e-8)
    # Just tile to approximate frame-wise features
    # More exact alignment would use frame-wise WPD, but this keeps code simple.
    wpd_feat = np.tile(energies[None, :], (100, 1))  # (fake_T, n_nodes)
    return wpd_feat  # (T', n_nodes)


def pad_or_trim_to_match(X: np.ndarray, T_target: int) -> np.ndarray:
    """Pad or trim along time axis to match target frames."""
    T, D = X.shape
    if T == T_target:
        return X
    if T > T_target:
        return X[:T_target, :]
    # Pad
    pad = np.zeros((T_target - T, D), dtype=X.dtype)
    return np.vstack([X, pad])


def extract_raw_features_for_file(path: str) -> np.ndarray:
    """Extract concatenated frame-level features: MFCC + logmel + WPD."""
    y, sr = librosa.load(path, sr=SR)
    mfcc = compute_mfcc_features(y, sr)          # (T1, 3*N_MFCC)
    logmel = compute_logmel(y, sr)               # (T2, N_MELS)
    # simple WPD sequence with fake time resolution
    wpd = compute_wpd_features(y, sr)            # (T3, n_nodes)
    # Align time dimensions: take max T and pad others
    T_max = max(mfcc.shape[0], logmel.shape[0], wpd.shape[0])
    mfcc = pad_or_trim_to_match(mfcc, T_max)
    logmel = pad_or_trim_to_match(logmel, T_max)
    wpd = pad_or_trim_to_match(wpd, T_max)
    feat = np.concatenate([mfcc, logmel, wpd], axis=-1)  # (T_max, D_total)
    return feat


# ----------------------------------------------------------------------
# 4. BUILD NMF BASIS (GLOBAL) AND TRANSFORM FEATURES
# ----------------------------------------------------------------------

def build_global_nmf(features_list: List[np.ndarray], n_components: int = N_NMF_COMPONENTS) -> NMF:
    """
    Learn an NMF basis on stacked log-mel features (or here, full features).
    For simplicity, we vectorize all frames across utterances.
    """
    # Stack all utterances along time
    X_all = np.vstack(features_list)  # (sum_T, D)
    # Ensure non-negativity by shifting
    X_min = X_all.min()
    if X_min < 0:
        X_all = X_all - X_min
    model = NMF(n_components=n_components, init='nndsvda', max_iter=200, l1_ratio=0.3, solver='cd', random_state=42)
    model.fit(X_all)
    return model, X_min


def nmf_transform_utterance(feat: np.ndarray, nmf_model: NMF, x_min_shift: float) -> np.ndarray:
    """
    Apply fitted NMF to one utterance's features.
    Returns activations H (T, K) as the SS-NMF-style features.
    """
    X = feat
    if x_min_shift < 0:
        X = X - x_min_shift
    H = nmf_model.transform(X)  # (T, K)
    return H.astype(np.float32)


# ----------------------------------------------------------------------
# 5. DATASET + DATALOADER
# ----------------------------------------------------------------------

class CASDataset(Dataset):
    def __init__(self, feature_tensors: List[torch.Tensor], labels: List[int]):
        self.features = feature_tensors
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], torch.tensor(self.labels[idx], dtype=torch.long)


def collate_fn(batch):
    """
    Pad variable-length sequences for batch training.
    batch: list of (seq, label), where seq is (T_i, D)
    Returns: padded_seqs (B, T_max, D), lengths, labels
    """
    seqs, labels = zip(*batch)
    lengths = [s.shape[0] for s in seqs]
    D = seqs[0].shape[1]
    T_max = max(lengths)
    B = len(seqs)
    padded = torch.zeros(B, T_max, D, dtype=torch.float32)
    for i, s in enumerate(seqs):
        padded[i, :s.shape[0], :] = s
    return padded, torch.tensor(lengths), torch.stack(labels)


# ----------------------------------------------------------------------
# 6. MODEL: CNN + GRU + TRANSFORMER
# ----------------------------------------------------------------------

class CRNNTransformer(nn.Module):
    def __init__(self, input_dim: int, cnn_channels: int = 64,
                 gru_hidden: int = 128, n_heads: int = 4, n_layers: int = 2,
                 num_classes: int = 2):
        super().__init__()
        # CNN over time axis: input (B, T, D) -> (B, C, T)
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=cnn_channels,
                               kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(cnn_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(in_channels=cnn_channels, out_channels=cnn_channels,
                               kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(cnn_channels)

        # GRU: input (B, T, C) -> (B, T, H)
        self.gru = nn.GRU(input_size=cnn_channels, hidden_size=gru_hidden,
                          num_layers=1, batch_first=True, bidirectional=True)
        transformer_layer = nn.TransformerEncoderLayer(d_model=2 * gru_hidden,
                                                       nhead=n_heads,
                                                       dim_feedforward=4 * gru_hidden,
                                                       batch_first=True)
        self.transformer = nn.TransformerEncoder(transformer_layer, num_layers=n_layers)

        self.fc = nn.Sequential(
            nn.Linear(2 * gru_hidden, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        """
        x: (B, T, D)
        lengths: (B,)
        """
        B, T, D = x.shape
        # CNN expects (B, C_in, T)
        x = x.transpose(1, 2)  # (B, D, T)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)       # (B, C, T)
        x = x.transpose(1, 2)  # (B, T, C)

        # Pack sequences for GRU
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)  # (B, T, 2H)

        # Transformer: we will use padding mask
        # Create mask: True where padding, False where real data
        max_len = out.size(1)
        mask = torch.arange(max_len, device=lengths.device).unsqueeze(0) >= lengths.unsqueeze(1)
        # (B, T)
        out = self.transformer(out, src_key_padding_mask=mask)

        # Global average pooling over time (masking pads)
        mask_float = (~mask).float().unsqueeze(-1)  # (B, T, 1)
        out_sum = (out * mask_float).sum(dim=1)     # (B, 2H)
        lengths_float = lengths.float().clamp(min=1.0).unsqueeze(-1)
        out_mean = out_sum / lengths_float

        logits = self.fc(out_mean)  # (B, num_classes)
        return logits


# ----------------------------------------------------------------------
# 7. TRAINING LOOP
# ----------------------------------------------------------------------

def train_model(model, train_loader, val_loader, epochs: int = EPOCHS):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    model.to(DEVICE)
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for xb, lengths, yb in train_loader:
            xb = xb.to(DEVICE)
            lengths = lengths.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()
            logits = model(xb, lengths)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += xb.size(0)

        train_loss = total_loss / total
        train_acc = correct / total

        # Quick validation accuracy per epoch
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for xb, lengths, yb in val_loader:
                xb = xb.to(DEVICE)
                lengths = lengths.to(DEVICE)
                yb = yb.to(DEVICE)
                logits = model(xb, lengths)
                preds = logits.argmax(dim=1)
                val_correct += (preds == yb).sum().item()
                val_total += xb.size(0)
        val_acc = val_correct / val_total if val_total > 0 else 0.0

        print(f"Epoch {epoch:02d}: "
              f"train_loss={train_loss:.4f}, "
              f"train_acc={train_acc:.3f}, "
              f"val_acc={val_acc:.3f}")

# ----------------------------------------------------------------------
# 8. Evaluation metrics
# ----------------------------------------------------------------------
def evaluate_model(model, data_loader, device=DEVICE, verbose=True):
    """
    Run model on a dataset and compute:
    - Accuracy
    - F1-score (binary, average='binary')
    - AUC (ROC)
    - UAR (macro recall)
    - Confusion matrix

    Returns a dict of metrics and the raw arrays (y_true, y_prob, y_pred).
    """
    model.eval()
    all_labels = []
    all_probs = []
    all_preds = []

    with torch.no_grad():
        for xb, lengths, yb in data_loader:
            xb = xb.to(device)
            lengths = lengths.to(device)
            yb = yb.to(device)

            logits = model(xb, lengths)             # (B, 2)
            probs = torch.softmax(logits, dim=1)    # (B, 2)
            prob_cas = probs[:, 1]                  # probability of class 1 (CAS)
            preds = torch.argmax(probs, dim=1)

            all_labels.append(yb.cpu().numpy())
            all_probs.append(prob_cas.cpu().numpy())
            all_preds.append(preds.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    y_pred = np.concatenate(all_preds)

    # Metrics
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='binary')
    # AUC – must handle case where only one class is present
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float('nan')
    uar = recall_score(y_true, y_pred, average='macro')
    cm = confusion_matrix(y_true, y_pred)

    if verbose:
        print("\n=== Evaluation Metrics ===")
        print(f"Accuracy: {acc:.4f}")
        print(f"F1-score: {f1:.4f}")
        print(f"AUC:      {auc:.4f}")
        print(f"UAR:      {uar:.4f}")
        print("\nConfusion Matrix (rows=true, cols=pred):")
        print(cm)
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, digits=4))

    metrics = {
        "accuracy": acc,
        "f1": f1,
        "auc": auc,
        "uar": uar,
        "confusion_matrix": cm,
    }
    return metrics, y_true, y_prob, y_pred


def plot_roc_curve(y_true, y_prob, out_path="roc_curve.png"):
    """
    Plot ROC curve given ground-truth labels and predicted probabilities for the positive class.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve for CAS Detection")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle=":")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"ROC curve saved to {out_path}")

# ----------------------------------------------------------------------
# 8. MAIN PIPELINE
# ----------------------------------------------------------------------

def main():
    # 1. Load labels
    labels_map = load_labels(LABELS_FILE)

    # 2. Collect wav paths and corresponding labels
    wav_files = []
    y_labels = []
    for fname, lab in labels_map.items():
        path = os.path.join(DATA_DIR, fname)
        if os.path.isfile(path):
            wav_files.append(path)
            y_labels.append(lab)
    if MAX_UTTERANCES is not None:
        wav_files = wav_files[:MAX_UTTERANCES]
        y_labels = y_labels[:MAX_UTTERANCES]

    print(f"Found {len(wav_files)} labeled utterances.")

    # 3. Extract raw features for each wav
    raw_feats = []
    for i, path in enumerate(wav_files):
        print(f"[{i+1}/{len(wav_files)}] Extracting features for {os.path.basename(path)}")
        feat = extract_raw_features_for_file(path)  # (T, D_raw)
        raw_feats.append(feat)

    # 4. Learn global NMF (approximate SS-NMF)
    print("Learning global NMF basis...")
    nmf_model, x_min_shift = build_global_nmf(raw_feats, n_components=N_NMF_COMPONENTS)

    # 5. Transform features using NMF and build final feature sequences
    feature_tensors = []
    for feat in raw_feats:
        H = nmf_transform_utterance(feat, nmf_model, x_min_shift)  # (T, K)
        # Here we simply use H as our final feature representation,
        # but you could also concatenate it with MFCC/logmel if desired.
        seq = torch.from_numpy(H)  # (T, K)
        feature_tensors.append(seq)

    # 6. Train/val split
    X_train, X_val, y_train, y_val = train_test_split(
        feature_tensors, y_labels, test_size=0.2, stratify=y_labels, random_state=42
    )

    train_ds = CASDataset(X_train, y_train)
    val_ds = CASDataset(X_val, y_val)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE,
                            shuffle=False, collate_fn=collate_fn)

    input_dim = feature_tensors[0].shape[1]
    model = CRNNTransformer(input_dim=input_dim)

    train_model(model, train_loader, val_loader, epochs=EPOCHS)

    torch.save(model.state_dict(), "cas_crnn_transformer.pt")
    print("Model saved to cas_crnn_transformer.pt")
    train_model(model, train_loader, val_loader, epochs=EPOCHS)

    print("\nRunning detailed evaluation on validation set...")
    metrics, y_true, y_prob, y_pred = evaluate_model(model, val_loader, device=DEVICE, verbose=True)

    plot_roc_curve(y_true, y_prob, out_path="roc_curve_cas_vs_nocas.png")

    torch.save(model.state_dict(), "cas_crnn_transformer.pt")
    print("Model saved to cas_crnn_transformer.pt")


if __name__ == "__main__":
    main()
