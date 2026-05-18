# News Topic Classification with a Custom Transformer Encoder

A Transformer-based text classifier built from scratch using PyTorch for predicting the topic of a news article across four categories: World, Sports, Business, and Science/Technology.

![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red) ![Python](https://img.shields.io/badge/Python-3.8+-blue) ![Dataset](https://img.shields.io/badge/Dataset-AG%20News-green)

---

## Overview

This project implements a complete NLP classification pipeline without using any pretrained models. All components - vocabulary, positional encoding, Transformer encoder, and classifier head - are built from PyTorch primitives.

---

## Dataset

**AG News Classification Dataset**
[Kaggle Link](https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset)

| Split | Samples | Classes |
|-------|---------|---------|
| Train | 120,000 | 4 (30,000 each) |
| Test | 7,600 | 4 |

**Classes:** World (1) · Sports (2) · Business (3) · Science/Technology (4)

Input: `Title` + `Description` concatenated.

---

## Model Architecture

```
Input tokens (max_len=128)
       │
  nn.Embedding (vocab_size × 128)
       │
  PositionalEncoding (sinusoidal)
       │
  TransformerEncoder
    ├── Layer 1: MultiHeadAttention (4 heads) + FFN (256)
    └── Layer 2: MultiHeadAttention (4 heads) + FFN (256)
       │
  Mean Pooling over sequence
       │
  Linear (128 → 4)
       │
  Softmax → predicted class
```

### PositionalEncoding

Sinusoidal position embeddings following the original "Attention Is All You Need" formulation:

```python
pe[:, 0::2] = sin(position / 10000^(2i/d_model))
pe[:, 1::2] = cos(position / 10000^(2i/d_model))
```

---

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| `embed_dim` | 128 |
| `num_heads` | 4 |
| `ff_dim` | 256 |
| `num_layers` | 2 |
| `dropout` | 0.1 |
| `max_len` | 128 |
| `vocab_size` | 20,002 (top 20k + PAD + UNK) |
| `batch_size` | 32 |
| `epochs` | 5 |
| `optimizer` | Adam, lr=0.001 |
| `loss` | CrossEntropyLoss |

---

## Pipeline

1. **Load data** - `train.csv` / `test.csv`, inspect label distribution, combine title + description
2. **Preprocess** - lowercase, NLTK tokenize, build vocab (top 20k words), encode to integers, pad/truncate to 128
3. **Dataset & DataLoader** - custom `NewsDataset`, 90/10 train/val split, batched with `collate_fn`
4. **Train** - CrossEntropyLoss, Adam, 5 epochs, validation accuracy logged each epoch
5. **Evaluate** - accuracy, macro precision/recall/F1, confusion matrix on test set

---

## Evaluation Metrics

Reported on the held-out test set:
- Accuracy
- Precision (macro)
- Recall (macro)
- F1-score (macro)
- 4×4 Confusion Matrix

---

## Setup

```bash
pip install pandas nltk torch scikit-learn
python -m nltk.downloader punkt
```

Download the AG News dataset from Kaggle and place `train.csv` and `test.csv` in the working directory.

```bash
jupyter notebook Part1.ipynb
```

---

## Files

| File | Description |
|------|-------------|
| `Part1.ipynb` | Complete notebook: preprocessing → Transformer → train → evaluate |
| `train.csv` | Training data (download from Kaggle) |
| `test.csv` | Test data (download from Kaggle) |
