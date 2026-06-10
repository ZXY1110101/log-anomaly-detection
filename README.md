# System Log Anomaly Detection — 2nd Place (0.9789 IoU)

> Competition: System log anomaly detection
> Final score: **0.9789 IoU** | Rank: **2nd / 22 teams**

## Problem

Given a multi-line system log the model must:

1. **Detect** whether the log contains an anomaly (`has_anomaly`)
2. **Locate** the anomalous span — predict `primary_start_idx` and `primary_end_idx` (line indices)
3. **Classify** the anomaly type (10 categories, e.g. `timeout_retry`, `resource_exhaustion`)

Evaluation: mean IoU between predicted and ground-truth line spans.

## Architecture

```
Log text
   │
   ├─► char_wb 3–5 gram TF-IDF (512-dim, sublinear_tf)
   │
   └─► 8 hand-crafted features per line
           severity_score / is_ERROR / is_WARN / is_INFO
           relative_position (i/n) / is_first / is_last
           capped_signal (min(score,5)/5)
   │
   └──► concat → 520-dim line vector
           │
           └─► BiLSTM-CRF
                 LSTM: 2 layers, hidden 256, bidirectional
                 Head: Linear(256 → 3)   [B / I / O tags]
                 CRF:  enforces valid BIO transitions

5-seed ensemble  (seeds 42 · 123 · 777 · 2024 · 3407)
   └─► Median span voting on (start_idx, end_idx) pairs
```

| Component | Choice | Rationale |
|---|---|---|
| Feature extractor | char_wb n-gram TF-IDF | Captures log templates without a tokeniser |
| Sequence model | BiLSTM-CRF | CRF enforces valid span; outperforms regression head |
| Hand features | 8 signals | ERROR/WARN flags give strong positional prior |
| Ensemble | 5-seed median voting | Reduces per-seed variance; median robust to outlier seeds |
| Train split | GroupKFold (5 folds, group=log id) | Prevents sequence leakage across folds |

## Repository layout

```
.
├── log_anomaly_detection6.ipynb   ← final model (start here)
├── archive/
│   ├── log_anomaly_detection.ipynb    # v1: TF-IDF + rule classifier baseline
│   ├── log_anomaly_detection1.ipynb   # v2: DeepSeek API experiments
│   ├── log_anomaly_detection2.ipynb   # v3: Qwen LoRA fine-tuning attempt
│   ├── log_anomaly_detection3.ipynb   # v4: BiLSTM-CRF introduced
│   ├── log_anomaly_detection4.ipynb   # v5: full-data training + ablations
│   └── log_anomaly_detection5.ipynb   # v6: multi-seed ensemble (pre-final)
└── .gitignore
```

## Reproducing

```bash
pip install torch torchcrf scikit-learn pandas numpy

# Place competition data in the project root:
#   train.csv   test.csv

jupyter notebook log_anomaly_detection6.ipynb
```

Saved weights (`bilstm_seed*.pt`) are excluded via `.gitignore`.
Re-train (≈ 20 epochs × 5 seeds on a single GPU) or load from your own run.

## Results

| Configuration | CV IoU | Public LB |
|---|---|---|
| BiLSTM-CRF, single seed | ~0.963 | — |
| 5-seed median ensemble | — | **0.9789** |

## Development log

| Version | Notebook | Approach | Outcome |
|---|---|---|---|
| v1 | `log_anomaly_detection` | TF-IDF + rule-based classifier | Baseline established |
| v2 | `log_anomaly_detection1` | DeepSeek LLM via API | JSON parse failures too frequent |
| v3 | `log_anomaly_detection2` | Qwen-0.5B LoRA fine-tune | GPU bottleneck; IoU below baseline |
| v4 | `log_anomaly_detection3` | BiLSTM-CRF (first version) | First strong result |
| v5 | `log_anomaly_detection4` | Full-data training, hand-feature tuning | Steady improvement |
| v6 | `log_anomaly_detection5` | Multi-seed ensemble introduced | Near-final score |
| **v7** | **`log_anomaly_detection6`** | **5-seed median + fixed hand features** | **0.9789 — final submission** |
