# Multimodal Fake News Detection (CLIP + RA-Lite on r/Fakeddit)

Final course project repository for **Introduction to Machine Learning (`2026IE46`)** — Faculty of Pedagogy, **Quy Nhon University**.

- **Student:** Truong Quang Dai (`4651130008`) — Informatics Education K46
- **Advisor:** Dr. Le Quang Hung
- **Topic:** Machine Learning Applications for Multimodal Fake News Detection (Text + Image)

---

## 1. Overview & Motivation

This repository contains the experimental code, curated dataset splits, extracted CLIP feature embeddings, evaluation outputs, and a local Gradio web demo application for **Multimodal Fake News Detection (MFND)**.

Inspired by recent 2026 literature:
1. **Survey Paper:** W. Ai et al., *"The Paradigm Shift: A Comprehensive Survey on Large Vision Language Models for Multimodal Fake News Detection"*, arXiv:2601.15316 (2026).
2. **Method Paper:** Y. Li et al., *"Retrieval-Augmented Multimodal Model for Fake News Detection (RAMM)"*, arXiv:2604.18112 (2026).

We implement a lightweight, reproducible retrieval-augmented classifier (**RA-Lite**) built on frozen `openai/clip-vit-base-patch32` embeddings (`512-d` L2-normalized image & text vectors) and compare it against unimodal and early-fusion baselines on a balanced subset of **r/Fakeddit**.

---

## 2. Repository Structure

```text
multimodal-fake-news-detection-fakeddit/
├── app_tin_gia/                        # Local Gradio web demo application
│   ├── app.py                          # Gradio UI & RA-Lite inference script
│   ├── HUONG_DAN_APP.md                # Quick-start guide (Vietnamese)
│   ├── model_ra_lite.joblib            # Trained RA-Lite model (k=10, LR) + train index
│   └── requirements.txt                # Python dependencies
├── data/                               # Curated r/Fakeddit balanced splits (text + URLs + labels)
│   ├── du_lieu_train.csv               # 4,000 samples (2,367 Fake [0] / 1,633 Real [1])
│   ├── du_lieu_val.csv                 # 426 samples   (287 Fake [0] / 139 Real [1])
│   └── du_lieu_test.csv                # 857 samples   (564 Fake [0] / 293 Real [1])
├── notebooks/
│   └── Fakeddit_Thuc_nghiem.ipynb      # End-to-end Google Colab experiment notebook
├── outputs/                            # Saved features, metrics, and plots
│   ├── confusion_matrix.png            # Confusion matrices on Test set (N = 857)
│   ├── features.npz                    # Pre-extracted 512-d CLIP embeddings (train/val/test)
│   ├── ket_qua_test.csv                # Summary metrics table on Test set
│   └── results.json                    # Full Validation & Test metrics JSON
├── test_samples/                       # Sample image + title pairs for testing the web app
│   ├── Fake/                           # Sample Fake post (label 0)
│   └── Real/                           # Sample Real post (label 1)
├── .gitignore
└── README.md
```

> **Note on Raw Images Archive (`anh_da_tai.zip`, ~182 MB):** Because GitHub enforces a 100 MB per-file limit for Git pushes, the downloaded raw images archive (`anh_da_tai.zip`) is hosted under **GitHub Releases** (tag `v1.0`) rather than committed directly to the Git tree. All CSV metadata (`data/`) and pre-extracted CLIP embeddings (`outputs/features.npz`) are already included in the repository for immediate reproduction.

---

## 3. Dataset (`r/Fakeddit`)

We use the `multimodal_only_samples` subset of **r/Fakeddit** (Nakamura et al., LREC 2020) with `clean_title` as text input and `2_way_label` (`0` = Fake, `1` = Real).

| Split | Total Samples | Class `0` (Fake) | Class `1` (Real) | File |
| :--- | :---: | :---: | :---: | :--- |
| **Train** | 4,000 | 2,367 | 1,633 | `data/du_lieu_train.csv` |
| **Validation** | 426 | 287 | 139 | `data/du_lieu_val.csv` |
| **Test** | 857 | 564 | 293 | `data/du_lieu_test.csv` |
| **Total** | **5,283** | **3,218** | **2,065** | — |

---

## 4. Experimental Results (Test Set, `N = 857`)

All metrics are computed using **macro-averaging** across both classes (`SEED = 42`).

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Text-only (LR) | 0.8868 | 0.8818 | 0.8632 | 0.8712 |
| Image-only (LR) | 0.8716 | 0.8564 | 0.8598 | 0.8581 |
| Early Fusion (MLP, 256 hidden) | 0.9207 | 0.9099 | 0.9151 | 0.9124 |
| Early Fusion (LR) | 0.9242 | 0.9135 | 0.9194 | 0.9163 |
| **RA-Lite (`k = 10`, LR)** | **0.9277** | **0.9196** | **0.9196** | **0.9196** |

### Confusion Matrix (`Early Fusion LR` vs. `RA-Lite k=10`)

![Confusion Matrix](outputs/confusion_matrix.png)

- **Multimodal gain:** Combining CLIP text and image embeddings improves F1-Score by **+4.51 points** (`0.8712` -> `0.9163`) over the best unimodal baseline.
- **RA-Lite (`k = 10`):** Outperforms Early Fusion (LR) on all metrics (`0.9196` F1, `0.9277` Accuracy) and reduces Fake-as-Real misclassifications from `37` down to `31` out of `564` Fake samples.

---

## 5. How to Run

### Option A: Reproduce Experiments on Google Colab
1. Open `notebooks/Fakeddit_Thuc_nghiem.ipynb` in **Google Colab**.
2. Select **Runtime -> Change runtime type -> T4 GPU**.
3. Run cells sequentially from Step 1 to Step 10 to download Fakeddit `.tsv` files, fetch images, extract CLIP features, train all 5 models, and export results.

### Option B: Run the Local Gradio Demo App
1. Ensure **Python 3.10+** (tested on Python `3.12.10`) is installed.
2. Navigate to `app_tin_gia/` and install dependencies (using the exact `scikit-learn` version from Colab to match `model_ra_lite.joblib`):
   ```bash
   cd app_tin_gia
   python -m pip install -r requirements.txt
   python -m pip install scikit-learn==1.6.1
   python app.py
   ```
3. Open `http://127.0.0.1:7860` in your browser, upload an image and enter an English headline (sample test cases are provided in `test_samples/`), then click **Submit**.

---

## 6. References

- [1] W. Ai et al., *"The Paradigm Shift: A Comprehensive Survey on Large Vision Language Models for Multimodal Fake News Detection,"* arXiv:2601.15316, 2026.
- [2] Y. Li et al., *"Retrieval-Augmented Multimodal Model for Fake News Detection,"* arXiv:2604.18112, 2026.
- [3] K. Nakamura, S. Levy, and W. Y. Wang, *"r/Fakeddit: A New Multimodal Benchmark Dataset for Fine-grained Fake News Detection,"* Proc. LREC, 2020.
- [4] A. Radford et al., *"Learning Transferable Visual Models From Natural Language Supervision (CLIP),"* Proc. ICML, 2021.
