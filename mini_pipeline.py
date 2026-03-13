"""
Mini pipeline: 5 species, max N audio files each.
Feature extraction:
  Fréquentiel (332 dims):
    - Scattering1D kymatio → mean over time          (126)
    - Mel + MFCC + chroma + spectral contrast mean/std (206)
  Temporel (126 dims):
    - Delta & delta-delta MFCC mean/std               (80)
    - RMS energy stats                                  (6)
    - Zero-crossing rate stats                          (6)
    - Onset features                                    (4)
    - F0 contour stats (pyin)                           (6)
    - Band energy envelopes (4 bands × 6 stats)        (24)
  Total : 458 dims

Classifieurs : LR, SVM-RBF, SVM-Lin, RF, GradientBoosting, XGBoost, KNN
"""

import numpy as np
import librosa
import torch
from kymatio.torch import Scattering1D
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from xgboost import XGBClassifier

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR   = Path("data/train_audio")
SPECIES    = ["banana", "fepowl", "houspa", "osprey", "coffal1"]
MAX_FILES  = 200
SR         = 22050
DURATION   = 5.0
N_MELS     = 64
N_MFCC     = 20
N_FFT      = 1024
HOP_LENGTH = 512
N_BANDS    = 4          # bandes pour les enveloppes d'énergie

T = int(SR * DURATION)  # 110250 samples
J = 6
Q = 8


# ── Audio loading ─────────────────────────────────────────────────────────────

def load_audio(path: Path) -> np.ndarray:
    y, _ = librosa.load(path, sr=SR, mono=True, duration=DURATION)
    if len(y) < T:
        y = np.pad(y, (0, T - len(y)))
    return y[:T].astype(np.float32)


# ── Feature blocks ────────────────────────────────────────────────────────────

def _stats1d(arr: np.ndarray) -> np.ndarray:
    """mean, std, min, max, range, slope → 6 valeurs."""
    slope = np.polyfit(np.arange(len(arr)), arr, 1)[0]
    return np.array([arr.mean(), arr.std(), arr.min(), arr.max(),
                     arr.max() - arr.min(), slope])


def freq_features(y: np.ndarray, scat: Scattering1D) -> np.ndarray:
    """332 dims : scattering1D + mel/MFCC/chroma/contrast."""
    def stats2d(M):
        return np.concatenate([M.mean(axis=1), M.std(axis=1)])

    # Scattering 1D
    x = torch.from_numpy(y).unsqueeze(0)
    with torch.no_grad():
        Sx = scat(x)
    scat_vec = Sx.squeeze(0).mean(dim=-1).numpy()       # (126,)

    # Mel-spectrogram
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
    librosa_vec = np.concatenate([stats2d(mel), stats2d(mfcc),
                                  stats2d(chroma), stats2d(contrast)])  # (206,)

    return np.concatenate([scat_vec, librosa_vec])      # (332,)


def temporal_features(y: np.ndarray) -> np.ndarray:
    """126 dims : delta-MFCC + RMS + ZCR + onsets + F0 + band envelopes."""
    feats = []

    # 1. Delta & delta-delta MFCC → 4 × 20 = 80 dims
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC,
                                 n_fft=N_FFT, hop_length=HOP_LENGTH)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    feats.extend([d1.mean(axis=1), d1.std(axis=1),
                  d2.mean(axis=1), d2.std(axis=1)])

    # 2. RMS energy → 6 dims
    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)[0]
    feats.append(_stats1d(rms))

    # 3. Zero-crossing rate → 6 dims
    zcr = librosa.feature.zero_crossing_rate(y=y, hop_length=HOP_LENGTH)[0]
    feats.append(_stats1d(zcr))

    # 4. Onset features → 4 dims
    onset_frames = librosa.onset.onset_detect(y=y, sr=SR, hop_length=HOP_LENGTH)
    density = len(onset_frames) / DURATION
    if len(onset_frames) > 1:
        ioi = np.diff(librosa.frames_to_time(onset_frames, sr=SR,
                                             hop_length=HOP_LENGTH))
        mean_ioi = ioi.mean()
        std_ioi  = ioi.std()
        regularity = 1.0 - std_ioi / (mean_ioi + 1e-8)
    else:
        mean_ioi, std_ioi, regularity = 0.0, 0.0, 0.0
    feats.append(np.array([density, mean_ioi, std_ioi, regularity]))

    # 5. F0 contour (yin, beaucoup plus rapide que pyin) → 6 dims
    f0 = librosa.yin(y, fmin=librosa.note_to_hz('C2'),
                     fmax=librosa.note_to_hz('C7'), sr=SR,
                     hop_length=HOP_LENGTH)
    feats.append(_stats1d(f0))

    # 6. Band energy envelopes → 4 × 6 = 24 dims
    mel_pow = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS,
                                             n_fft=N_FFT, hop_length=HOP_LENGTH)
    band_w = N_MELS // N_BANDS
    for i in range(N_BANDS):
        env = mel_pow[i * band_w:(i + 1) * band_w].sum(axis=0)
        feats.append(_stats1d(env))

    return np.concatenate(feats)    # (126,)


def extract_features(y: np.ndarray, scat: Scattering1D) -> np.ndarray:
    return np.concatenate([freq_features(y, scat), temporal_features(y)])


# ── Dataset loading ───────────────────────────────────────────────────────────

def load_dataset(scat: Scattering1D):
    X, labels = [], []
    for idx, species in enumerate(SPECIES):
        files = sorted((DATA_DIR / species).glob("*.ogg"))[:MAX_FILES]
        print(f"  {species}: {len(files)} files")
        for f in files:
            try:
                feats = extract_features(load_audio(f), scat)
                X.append(feats)
                labels.append(idx)
            except Exception as e:
                print(f"    [skip] {f.name}: {e}")
    return np.array(X), np.array(labels)


# ── Classifiers ───────────────────────────────────────────────────────────────

def build_classifiers():
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10, gamma="scale", random_state=42)),
        ]),
        "SVM (Linear)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="linear", C=1.0, random_state=42)),
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.1,
            eval_metric="mlogloss", random_state=42, n_jobs=-1),
        "KNN (k=5)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Building Scattering1D (J={J}, Q={Q}, T={T})...")
    scat = Scattering1D(J=J, shape=(T,), Q=Q)
    scat.eval()
    with torch.no_grad():
        n_scat = scat(torch.zeros(1, T)).shape[1]
    print(f"  → {n_scat} scattering coefficients")

    print("\nLoading audio & extracting features (freq + temporal)...")
    X, y = load_dataset(scat)
    n_freq, n_temp = 332, X.shape[1] - 332
    print(f"\nDataset : {X.shape[0]} samples × {X.shape[1]} features"
          f"  ({n_freq} fréquentiels + {n_temp} temporels)")

    classifiers = build_classifiers()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    print("\nCross-validation (StratifiedKFold, k=5):")
    print(f"  {'Classifier':<22} {'Fold1':>7} {'Fold2':>7} {'Fold3':>7}"
          f" {'Fold4':>7} {'Fold5':>7}   {'Mean':>6}  {'Std':>6}")
    print("  " + "-" * 78)
    for name, clf in classifiers.items():
        scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
        results[name] = scores
        folds = "  ".join(f"{s:.3f}" for s in scores)
        print(f"  {name:<22} {folds}   {scores.mean():.3f}   {scores.std():.3f}")

    best_name = max(results, key=lambda k: results[k].mean())
    best_scores = results[best_name]
    print(f"\nBest: {best_name}  →  {best_scores.mean():.3f} ± {best_scores.std():.3f}")

    print(f"\nClassification report ({best_name}, fit sur tout le dataset) :")
    best_clf = classifiers[best_name]
    best_clf.fit(X, y)
    print(classification_report(best_clf.predict(X), y, target_names=SPECIES))

    return results


if __name__ == "__main__":
    results = main()
