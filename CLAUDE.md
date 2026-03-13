# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Bestioles** — a Kaggle competition project for audio-based wildlife species classification in the Pantanal region (Mato Grosso do Sul, Brazil). The goal is to identify species present in audio recordings using frequency analysis, notably scattering transforms.

- **Task:** Multi-label classification (234 species: birds, amphibians, reptiles, insects, mammals)
- **Input:** OGG audio files from iNaturalist and Xeno-canto
- **Output:** Per-species probability scores in `sample_submission.csv` format

## Data Layout

```
data/
├── train.csv              # 35,549 rows × 235+ cols; row_id + binary species labels
├── taxonomy.csv           # 234 species: primary_label, scientific_name, common_name, class_name
├── sample_submission.csv  # Submission template (uniform 1/235 baseline)
├── recording_location.txt # Geographic metadata (Pantanal coordinates)
└── train_audio/           # 21,667 OGG files, one subdir per species label
    ├── <primary_label>/   # e.g. linwoo1/, ashgre1/, astcra1/
    └── ...
```

Audio files are named `iNat*.ogg` (iNaturalist) or `XC*.ogg` (Xeno-canto).

## Key Data Facts

- Species breakdown: ~215 Aves, 9 Amphibia, 7 Mammalia, 3 Insecta, 1 Reptilia
- `train.csv` row_id maps directly to a file path under `train_audio/`
- Submission probabilities are per-species floats (baseline ≈ 0.004273 = 1/235)

## Approach

The README specifies using **frequency analysis**, particularly **scattering transforms**, for feature extraction before classification. Audio processing pipeline expected:

1. Decode OGG → waveform
2. Apply scattering transform (or mel-spectrogram / MFCC as alternatives)
3. Train multi-label classifier
4. Generate submission probabilities
