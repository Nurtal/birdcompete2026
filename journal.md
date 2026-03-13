# Journal des expériences

## 2026-03-13

### Exp 1 — Mini pipeline, 10 fichiers/espèce, features librosa uniquement

**Config**
- 5 espèces : banana, fepowl, houspa, osprey, coffal1
- 10 fichiers/espèce → 50 samples
- Features (206 dims) : mel-spectrogram (64 bandes) + MFCC (20) + chroma (12) + contraste spectral (7), mean+std
- Classifieur : LogisticRegression (C=1.0), StandardScaler
- CV : StratifiedKFold k=5

**Résultats**
| Fold | Acc |
|------|-----|
| 1    | 0.300 |
| 2    | 0.600 |
| 3    | 0.800 |
| 4    | 0.700 |
| 5    | 0.500 |
| **Moy ± std** | **0.580 ± 0.172** |

---

### Exp 2 — Mini pipeline, 10 fichiers/espèce, + Scattering1D (kymatio)

**Config** (diff vs Exp 1)
- Features (332 dims) : 126 coefficients scattering 1D (J=6, Q=8, T=110250) + 206 librosa
- Venv dédié `.venv/` avec scipy==1.14.1 (requis pour kymatio 0.3.0)

**Résultats**
| Fold | Acc |
|------|-----|
| 1    | 0.500 |
| 2    | 0.600 |
| 3    | 0.900 |
| 4    | 0.800 |
| 5    | 0.500 |
| **Moy ± std** | **0.660 ± 0.162** |

**Note** : +8 points vs Exp 1 grâce aux scattering transforms, mais variance très élevée (petit dataset).

---

### Exp 3 — Mini pipeline, 100 fichiers/espèce, + Scattering1D (kymatio)

**Config** (diff vs Exp 2)
- 100 fichiers/espèce → 500 samples

**Résultats**
| Fold | Acc |
|------|-----|
| 1    | 0.820 |
| 2    | 0.820 |
| 3    | 0.750 |
| 4    | 0.780 |
| 5    | 0.700 |
| **Moy ± std** | **0.774 ± 0.045** |

**Note** : +11 points vs Exp 2, variance divisée par ~4. Le modèle généralise bien mieux avec plus de données.

---

### Exp 4 — 200 fichiers/espèce, comparaison de classifieurs

**Config** (diff vs Exp 3)
- 200 fichiers/espèce → 1000 samples
- 7 classifieurs testés, même features (332 dims : 126 scat + 206 librosa)

**Résultats CV k=5**

| Classifieur         | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Moy ± std         |
|---------------------|--------|--------|--------|--------|--------|-------------------|
| LogisticRegression  | 0.795  | 0.820  | 0.725  | 0.800  | 0.795  | **0.787 ± 0.032** |
| GradientBoosting    | 0.765  | 0.845  | 0.775  | 0.755  | 0.755  | 0.779 ± 0.034     |
| XGBoost             | 0.780  | 0.840  | 0.765  | 0.775  | 0.735  | 0.779 ± 0.034     |
| SVM (RBF)           | 0.750  | 0.780  | 0.745  | 0.785  | 0.805  | 0.773 ± 0.022     |
| RandomForest        | 0.750  | 0.800  | 0.735  | 0.765  | 0.815  | 0.773 ± 0.030     |
| SVM (Linear)        | 0.745  | 0.770  | 0.705  | 0.775  | 0.740  | 0.747 ± 0.025     |
| KNN (k=5)           | 0.595  | 0.650  | 0.595  | 0.680  | 0.645  | 0.633 ± 0.033     |

**Note** : LogisticRegression meilleur (0.787), les modèles ensemblistes (GradientBoosting, XGBoost) et SVM RBF sont très proches (~0.773–0.779). KNN nettement en retrait. La variance est faible (~0.03) pour tous : le dataset à 1000 samples stabilise les estimations.

---

### Exp 5 — 200 fichiers/espèce, vecteur mixte fréquentiel + temporel

**Config** (diff vs Exp 4)
- Features enrichies : **458 dims** = 332 fréquentiels + 126 temporels
- Features temporelles ajoutées :
  - Delta & delta-delta MFCC mean/std → 80 dims
  - RMS energy stats (mean, std, min, max, range, slope) → 6 dims
  - Zero-crossing rate stats → 6 dims
  - Onset features (densité, IOI mean/std, régularité) → 4 dims
  - F0 contour via `librosa.yin` stats → 6 dims
  - Enveloppes d'énergie par bande (4 bandes × 6 stats) → 24 dims
- Note : `pyin` remplacé par `yin` (0.04s/fichier vs >2s/fichier)

**Résultats CV k=5**

| Classifieur         | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Moy ± std         |
|---------------------|--------|--------|--------|--------|--------|-------------------|
| GradientBoosting    | 0.775  | 0.860  | 0.780  | 0.800  | 0.795  | **0.802 ± 0.030** |
| XGBoost             | 0.805  | 0.860  | 0.780  | 0.805  | 0.745  | 0.799 ± 0.038     |
| LogisticRegression  | 0.775  | 0.815  | 0.805  | 0.800  | 0.770  | 0.793 ± 0.017     |
| SVM (RBF)           | 0.780  | 0.805  | 0.775  | 0.765  | 0.790  | 0.783 ± 0.014     |
| RandomForest        | 0.775  | 0.810  | 0.735  | 0.800  | 0.795  | 0.783 ± 0.027     |
| SVM (Linear)        | 0.755  | 0.790  | 0.755  | 0.800  | 0.740  | 0.768 ± 0.023     |
| KNN (k=5)           | 0.615  | 0.665  | 0.620  | 0.630  | 0.670  | 0.640 ± 0.023     |

**Progression vs Exp 4 (features fréquentielles seules)**

| Classifieur      | Exp 4 (332 dims) | Exp 5 (458 dims) | Δ      |
|------------------|------------------|------------------|--------|
| LR               | 0.787            | 0.793            | +0.006 |
| SVM (RBF)        | 0.773            | 0.783            | +0.010 |
| GradientBoosting | 0.779            | **0.802**        | +0.023 |
| XGBoost          | 0.779            | 0.799            | +0.020 |
| RandomForest     | 0.773            | 0.783            | +0.010 |

**Note** : Les features temporelles profitent surtout aux modèles ensemblistes (+2 points). GradientBoosting passe en tête. LR reste robuste mais l'avantage linéaire s'estompe : les patterns temporels apportent de la non-linéarité que les arbres exploitent mieux.

---

### Exp 6 — CNN vs Scattering1D + GradientBoosting

**Config**
- Mêmes données : 200 fichiers/espèce → 1000 samples, 5 espèces
- Mêmes splits StratifiedKFold k=5, random_state=42
- Script dédié : `compare_cnn_scat.py`
- Device : NVIDIA TITAN RTX

**CNN (`MelCNN`)**
- Input : log-mel spectrogram normalisé → `(1, 64, 216)`
- Architecture :
  - Conv2d(1→32) + BN + ReLU + MaxPool(2×2)
  - Conv2d(32→64) + BN + ReLU + MaxPool(2×2)
  - Conv2d(64→128) + BN + ReLU + AdaptiveAvgPool(4×4)
  - Flatten → Dropout(0.5) → Linear(2048→256) → ReLU → Dropout(0.3) → Linear(256→5)
- Entraînement : Adam (lr=3e-4, wd=1e-4), CosineAnnealing, 60 epochs, batch=32

**Scat+GBM** : Scattering1D + features mixtes (458 dims, identique Exp 5) + GradientBoosting

**Résultats CV k=5**

| Fold | CNN   | Scat+GBM |
|------|-------|----------|
| 1    | 0.830 | 0.800    |
| 2    | 0.895 | 0.840    |
| 3    | 0.835 | 0.775    |
| 4    | 0.820 | 0.810    |
| 5    | 0.840 | 0.795    |
| **Moy ± std** | **0.844 ± 0.026** | 0.804 ± 0.021 |

**Note** : Le CNN gagne de +4 points sur toutes les folds. Il exploite la structure 2D du spectrogramme (patterns spectro-temporels locaux) sans ingénierie de features manuelle. Scat+GBM reste compétitif et interprétable. Prochaine étape naturelle : augmentation de données (time-stretch, pitch-shift, mixup) pour améliorer la généralisation du CNN.

---

### Exp 7 — CNN, passage à 15 classes

**Config** (diff vs Exp 6)
- 15 espèces : banana, fepowl, houspa, osprey, coffal1, compau, bobfly1, bncfly, bbwduc, roahaw, grekis, greyel, greant1, brnowl, barant1
- 200 fichiers/espèce → 3000 samples (2400 train / 600 val par fold)
- Script : `cnn_pipeline.py` (CNN seul, chargement mel uniquement)

**Résultats CV k=5**

| Fold | Acc   |
|------|-------|
| 1    | 0.728 |
| 2    | 0.725 |
| 3    | 0.735 |
| 4    | 0.745 |
| 5    | 0.727 |
| **Moy ± std** | **0.732 ± 0.007** |

**F1 par espèce (OOF)**

| Espèce   | Precision | Recall | F1   |
|----------|-----------|--------|------|
| banana   | 0.77      | 0.85   | 0.81 |
| greant1  | 0.86      | 0.79   | 0.82 |
| fepowl   | 0.82      | 0.74   | 0.78 |
| houspa   | 0.74      | 0.81   | 0.78 |
| compau   | 0.76      | 0.80   | 0.78 |
| coffal1  | 0.77      | 0.76   | 0.76 |
| bncfly   | 0.73      | 0.79   | 0.76 |
| barant1  | 0.80      | 0.73   | 0.77 |
| greyel   | 0.74      | 0.74   | 0.74 |
| brnowl   | 0.63      | 0.77   | 0.69 |
| bbwduc   | 0.78      | 0.76   | 0.77 |
| bobfly1  | 0.65      | 0.61   | 0.63 |
| osprey   | 0.66      | 0.60   | 0.63 |
| roahaw   | 0.65      | 0.62   | 0.63 |
| grekis   | 0.64      | 0.59   | 0.62 |

**Note** : Accuracy baisse de 0.844 → 0.732 en passant de 5 à 15 classes (attendu). Variance très faible (0.007) : le modèle est stable. Les classes difficiles (osprey, roahaw, grekis, bobfly1) ont des F1 < 0.65 — possiblement des espèces acoustiquement proches. Prochaines pistes : augmentation de données, plus d'epochs, backbone pré-entraîné (EfficientNet/BirdNET).
