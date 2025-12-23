# Hybrid CRNN–Transformer for Childhood Apraxia of Speech (CAS) Detection

This repository contains an end-to-end implementation of a hybrid 
**CNN → GRU → Transformer** architecture for automatic detection of 
**Childhood Apraxia of Speech (CAS)**. It includes:

- Feature extraction (MFCC, log-mel, WPD)
- Constrained feature learning with **NMF (approximation of SS-NMF)**
- Hybrid **CRNN + Transformer** classifier
- Full evaluation pipeline with:
  - Accuracy
  - F1-score
  - AUC (ROC)
  - UAR (macro recall)
  - Confusion Matrix
  - ROC curve plotting

This code supports **any dataset** consisting of:
- A folder of `.wav` files (`data/utterances/`)
- A `labels.txt` file mapping each file to label **1 (CAS)** or **0 (non-CAS)**

The architecture is based on the methodology proposed in  
*“Hybrid CRNN–Transformer Cascades for Reliable Diagnosis of Childhood Apraxia of Speech”*.


