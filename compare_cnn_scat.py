"""
Comparaison CNN vs Scattering1D + GradientBoosting
---------------------------------------------------
CNN      : mel-spectrogram (1×64×216) → 3× Conv+BN+ReLU → FC → softmax
Scat+GBM : Scattering1D + features librosa/temporelles → GradientBoosting

Évaluation : StratifiedKFold k=5, 200 fichiers/espèce, mêmes splits.
"""

import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from kymatio.torch import Scattering1D
from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR   = Path("data/train_audio")
SPECIES    = ["banana", "fepowl", "houspa", "osprey", "coffal1",
              "compau", "bobfly1", "bncfly", "bbwduc", "roahaw",
              "grekis", "greyel", "greant1", "brnowl", "barant1"]
MAX_FILES  = 200
SR         = 22050
DURATION   = 5.0
N_MELS     = 64
N_MFCC     = 20
N_FFT      = 1024
HOP_LENGTH = 512
N_BANDS    = 4

T          = int(SR * DURATION)   # 110250
J, Q       = 6, 8
T_FRAMES   = T // HOP_LENGTH + 1  # ~216

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CNN training
EPOCHS     = 60
BATCH_SIZE = 32
LR         = 3e-4


# ── Audio loading ─────────────────────────────────────────────────────────────

def load_audio(path: Path) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR, mono=True, duration=DURATION)
    if len(y) < T:
        y = np.pad(y, (0, T - len(y)))
    return y[:T].astype(np.float32)


# ── Feature extraction : mel 2D (CNN) ─────────────────────────────────────────

def mel_2d(y: np.ndarray) -> np.ndarray:
    """log-mel spectrogram normalisé → (1, N_MELS, T_FRAMES)."""
    S = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS,
                                       n_fft=N_FFT, hop_length=HOP_LENGTH)
    S_db = librosa.power_to_db(S, ref=np.max)   # (64, T_FRAMES)
    # normalisation globale par sample
    S_db = (S_db - S_db.mean()) / (S_db.std() + 1e-8)
    return S_db[np.newaxis]                      # (1, 64, T_FRAMES)


# ── Feature extraction : vecteur mixte (Scat+GBM) ────────────────────────────

def _stats1d(arr: np.ndarray) -> np.ndarray:
    slope = np.polyfit(np.arange(len(arr)), arr, 1)[0]
    return np.array([arr.mean(), arr.std(), arr.min(), arr.max(),
                     arr.max() - arr.min(), slope])


def freq_features(y: np.ndarray, scat: Scattering1D) -> np.ndarray:
    def stats2d(M):
        return np.concatenate([M.mean(axis=1), M.std(axis=1)])

    x = torch.from_numpy(y).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        scat_vec = scat(x).squeeze(0).mean(dim=-1).cpu().numpy()

    mel = librosa.power_to_db(
        librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS,
                                       n_fft=N_FFT, hop_length=HOP_LENGTH),
        ref=np.max)
    mfcc     = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC,
                                    n_fft=N_FFT, hop_length=HOP_LENGTH)
    chroma   = librosa.feature.chroma_stft(y=y, sr=SR,
                                           n_fft=N_FFT, hop_length=HOP_LENGTH)
    contrast = librosa.feature.spectral_contrast(y=y, sr=SR,
                                                 n_fft=N_FFT, hop_length=HOP_LENGTH)
    return np.concatenate([scat_vec,
                           stats2d(mel), stats2d(mfcc),
                           stats2d(chroma), stats2d(contrast)])


def temporal_features(y: np.ndarray) -> np.ndarray:
    feats = []
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC,
                                 n_fft=N_FFT, hop_length=HOP_LENGTH)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    feats.extend([d1.mean(axis=1), d1.std(axis=1),
                  d2.mean(axis=1), d2.std(axis=1)])

    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)[0]
    feats.append(_stats1d(rms))

    zcr = librosa.feature.zero_crossing_rate(y=y, hop_length=HOP_LENGTH)[0]
    feats.append(_stats1d(zcr))

    onset_frames = librosa.onset.onset_detect(y=y, sr=SR, hop_length=HOP_LENGTH)
    density = len(onset_frames) / DURATION
    if len(onset_frames) > 1:
        ioi = np.diff(librosa.frames_to_time(onset_frames, sr=SR,
                                             hop_length=HOP_LENGTH))
        mean_ioi, std_ioi = ioi.mean(), ioi.std()
        regularity = 1.0 - std_ioi / (mean_ioi + 1e-8)
    else:
        mean_ioi, std_ioi, regularity = 0.0, 0.0, 0.0
    feats.append(np.array([density, mean_ioi, std_ioi, regularity]))

    f0 = librosa.yin(y, fmin=librosa.note_to_hz('C2'),
                     fmax=librosa.note_to_hz('C7'), sr=SR, hop_length=HOP_LENGTH)
    feats.append(_stats1d(f0))

    mel_pow = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS,
                                             n_fft=N_FFT, hop_length=HOP_LENGTH)
    band_w = N_MELS // N_BANDS
    for i in range(N_BANDS):
        env = mel_pow[i * band_w:(i + 1) * band_w].sum(axis=0)
        feats.append(_stats1d(env))

    return np.concatenate(feats)


# ── Dataset loading ───────────────────────────────────────────────────────────

def load_dataset(scat: Scattering1D):
    mels, feats, labels = [], [], []
    for idx, species in enumerate(SPECIES):
        files = sorted((DATA_DIR / species).glob("*.ogg"))[:MAX_FILES]
        print(f"  {species}: {len(files)} files")
        for f in files:
            try:
                y = load_audio(f)
                mels.append(mel_2d(y))
                feats.append(np.concatenate([freq_features(y, scat),
                                             temporal_features(y)]))
                labels.append(idx)
            except Exception as e:
                print(f"    [skip] {f.name}: {e}")
    return (np.stack(mels).astype(np.float32),
            np.array(feats).astype(np.float32),
            np.array(labels))


# ── CNN model ─────────────────────────────────────────────────────────────────

class MelCNN(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            # bloc 1
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2, 2),
            # bloc 2
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2, 2),
            # bloc 3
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


def train_fold(X_tr, y_tr, X_val, y_val) -> float:
    model = MelCNN(len(SPECIES)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    criterion = nn.CrossEntropyLoss()

    ds_tr = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr).long())
    loader = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True)

    model.train()
    for epoch in range(EPOCHS):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        scheduler.step()

    # validation
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X_val).to(DEVICE))
        preds = logits.argmax(1).cpu().numpy()
    return accuracy_score(y_val, preds)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Device : {DEVICE}")
    print(f"\nBuilding Scattering1D (J={J}, Q={Q}, T={T})...")
    scat = Scattering1D(J=J, shape=(T,), Q=Q).to(DEVICE)
    scat.eval()

    print("\nLoading audio & extracting features...")
    mels, feats, labels = load_dataset(scat)
    print(f"\n  mel 2D shape : {mels.shape}   feat vec shape : {feats.shape}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cnn_scores, scat_scores = [], []

    print("\nCross-validation (k=5) :")
    print(f"  {'Fold':<6} {'CNN':>8} {'Scat+GBM':>10}")
    print("  " + "-" * 28)

    for fold, (tr_idx, val_idx) in enumerate(cv.split(feats, labels), 1):
        # ── CNN ──
        acc_cnn = train_fold(mels[tr_idx], labels[tr_idx],
                             mels[val_idx], labels[val_idx])
        cnn_scores.append(acc_cnn)

        # ── Scat + GradientBoosting ──
        gbm = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42)),
        ])
        gbm.fit(feats[tr_idx], labels[tr_idx])
        acc_gbm = accuracy_score(labels[val_idx], gbm.predict(feats[val_idx]))
        scat_scores.append(acc_gbm)

        print(f"  {fold:<6} {acc_cnn:.3f}    {acc_gbm:.3f}")

    cnn_scores  = np.array(cnn_scores)
    scat_scores = np.array(scat_scores)

    print("\n" + "=" * 40)
    print(f"  CNN       : {cnn_scores.mean():.3f} ± {cnn_scores.std():.3f}"
          f"   folds={np.round(cnn_scores,3)}")
    print(f"  Scat+GBM  : {scat_scores.mean():.3f} ± {scat_scores.std():.3f}"
          f"   folds={np.round(scat_scores,3)}")
    winner = "CNN" if cnn_scores.mean() > scat_scores.mean() else "Scat+GBM"
    delta  = abs(cnn_scores.mean() - scat_scores.mean())
    print(f"  Meilleur  : {winner} (+{delta:.3f})")
    print("=" * 40)

    return cnn_scores, scat_scores


if __name__ == "__main__":
    cnn_scores, scat_scores = main()
