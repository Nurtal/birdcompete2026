"""
CNN pipeline — mel-spectrogram (1×64×216) → MelCNN → softmax
Évaluation : StratifiedKFold k=5
"""

import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR   = Path("data/train_audio")
SPECIES    = ["banana", "fepowl", "houspa", "osprey", "coffal1",
              "compau", "bobfly1", "bncfly", "bbwduc", "roahaw",
              "grekis", "greyel", "greant1", "brnowl", "barant1"]
MAX_FILES  = 200
SR         = 22050
DURATION   = 5.0
N_MELS     = 64
N_FFT      = 1024
HOP_LENGTH = 512
T          = int(SR * DURATION)

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS     = 60
BATCH_SIZE = 32
LR         = 3e-4


# ── Data ──────────────────────────────────────────────────────────────────────

def load_mel(path: Path) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR, mono=True, duration=DURATION)
    if len(y) < T:
        y = np.pad(y, (0, T - len(y)))
    y = y[:T]
    S = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS,
                                       n_fft=N_FFT, hop_length=HOP_LENGTH)
    S_db = librosa.power_to_db(S, ref=np.max)
    S_db = (S_db - S_db.mean()) / (S_db.std() + 1e-8)
    return S_db[np.newaxis].astype(np.float32)   # (1, 64, T_frames)


def load_dataset():
    X, y = [], []
    for idx, species in enumerate(SPECIES):
        files = sorted((DATA_DIR / species).glob("*.ogg"))[:MAX_FILES]
        print(f"  {species}: {len(files)} files")
        for f in files:
            try:
                X.append(load_mel(f))
                y.append(idx)
            except Exception as e:
                print(f"    [skip] {f.name}: {e}")
    return np.stack(X), np.array(y)


# ── Model ─────────────────────────────────────────────────────────────────────

class MelCNN(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128 * 16, 256), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ── Training ──────────────────────────────────────────────────────────────────

def train_fold(X_tr, y_tr, X_val, y_val, n_classes) -> tuple[float, np.ndarray]:
    model = MelCNN(n_classes).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    criterion = nn.CrossEntropyLoss()

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr).long()),
        batch_size=BATCH_SIZE, shuffle=True)

    model.train()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(X_val).to(DEVICE)).argmax(1).cpu().numpy()
    return accuracy_score(y_val, preds), preds


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Device : {DEVICE}")
    print(f"Classes ({len(SPECIES)}) : {SPECIES}\n")

    print("Chargement des mel-spectrogrammes...")
    X, y = load_dataset()
    print(f"\nDataset : {X.shape[0]} samples, shape mel = {X.shape[1:]}")

    cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    all_preds  = np.zeros(len(y), dtype=int)
    all_labels = y.copy()

    print(f"\nCross-validation (k=5) — {EPOCHS} epochs/fold :")
    print(f"  {'Fold':<6} {'Acc':>7}  {'N train':>8}  {'N val':>6}")
    print("  " + "-" * 32)

    for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y), 1):
        acc, preds = train_fold(X[tr_idx], y[tr_idx],
                                X[val_idx], y[val_idx], len(SPECIES))
        scores.append(acc)
        all_preds[val_idx] = preds
        print(f"  {fold:<6} {acc:.3f}    {len(tr_idx):>8}    {len(val_idx):>6}")

    scores = np.array(scores)
    print(f"\n  Accuracy : {scores.mean():.3f} ± {scores.std():.3f}"
          f"   folds={np.round(scores, 3)}")

    print("\nClassification report (agrégé sur tous les folds OOF) :")
    print(classification_report(all_labels, all_preds, target_names=SPECIES))

    return scores


if __name__ == "__main__":
    scores = main()
