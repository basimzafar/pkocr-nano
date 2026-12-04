# PRD: PKoCR Nano 1.0 (Urdu + English OCR Model)

| | |
|---|---|
| **Status** | Draft v0.1 |
| **Owner** | Masood Zafar |
| **Developer** | Basim Zafar |
| **Hardware** | 1× NVIDIA RTX 3060 (12 GB or 8 GB) |
| **Last updated** | 2026-12-04 |

---

## 1. Problem

Existing OCR tools do a poor job on Urdu, especially the **Nastaliq** script used in most Urdu books, newspapers and documents. They also break on lines that mix Urdu and English, such as `میں نے iPhone 15 خریدا`. We want our own model that we can train, improve and run offline.

## 2. Goals

1. Recognise **printed Urdu** text in both Nastaliq and Naskh fonts.
2. Recognise **printed English** text.
3. Correctly handle **mixed Urdu + English lines**, including numbers (both `0-9` and `۰-۹`).
4. Take a full page image as input and return the text in the correct reading order.
5. Fit within an **RTX 3060** for both training and inference.

### Non-goals (for v1)
- Handwritten text. This is planned for v2.
- Complex layouts such as tables, forms or multi-column magazines. v1 handles single-column pages only.
- Other languages (Arabic, Persian, Hindi). The design should still make them easy to add later.
- A mobile app or cloud API.

## 3. Users and use cases

- Digitising Urdu books, newspapers and documents into searchable text.
- Extracting text from scanned or photographed pages that mix Urdu and English, such as official letters and bills.

## 4. Success metrics

Measured on a **held-out set of real scanned pages**, never on synthetic data.

| Metric | v1 target | Stretch target |
|---|---|---|
| CER, printed Nastaliq Urdu | ≤ 5% | ≤ 2% |
| CER, printed English | ≤ 2% | ≤ 1% |
| CER, mixed Urdu/English lines | ≤ 7% | ≤ 3% |
| WER, Urdu | ≤ 15% | ≤ 8% |
| Inference speed (RTX 3060) | ≥ 20 lines/sec | ≥ 50 lines/sec |
| Baseline | Must beat Tesseract `urd+eng` on the same test set | |

CER means Character Error Rate and WER means Word Error Rate. Both are computed after Unicode NFC normalisation.

## 5. Technical approach

### 5.1 Pipeline
```
Page image → Preprocess → Text-line detection → Line recognition → Bidi reordering → Text output
```

| Stage | v1 choice | Notes |
|---|---|---|
| Preprocess | Grayscale, deskew, binarise (optional) | OpenCV |
| Line detection | PaddleOCR DB detector, fine-tuned | Use projection profiles as a fallback for clean pages |
| Line recognition | **CRNN (CNN + BiLSTM + CTC)** as the baseline | Upgrade to a transformer recogniser (PARSeq / TrOCR-small) in Milestone 5 |
| Post-process | Unicode bidi algorithm (`python-bidi`) and NFC normalisation | Optional language-model spell correction later |

### 5.2 Key design decisions
- **Line-level recognition, no character segmentation.** Nastaliq ligatures cannot be segmented reliably.
- **Character set**: Urdu letters, diacritics (zer/zabar/pesh/shadd, etc.), Urdu and Arabic-Indic digits, Urdu punctuation (`۔ ، ؟ ؛`), English letters and digits, common symbols, and space. Store it as `configs/charset.txt`.
- **Label order for CTC**: labels are stored in **visual order** (left to right as they appear in the image). The bidi algorithm turns the output back into logical order. A transformer decoder can use logical order directly. This is an open question to decide in Milestone 5.
- **Input size**: line images resized to a height of 48 px with variable width, padded within each batch.

### 5.3 Data

| Source | Type | Target volume |
|---|---|---|
| Synthetic lines rendered from fonts | Main training data | 1–2M lines |
| UPTI / UPTI 2.0, CLE datasets | Real printed Urdu | As licensing allows |
| Our own scanned pages, labelled by hand | Fine-tuning and **test set** | ≥ 3,000 lines (test set ≥ 500 lines, never trained on) |

**Synthetic generator requirements:**
- Renders with a **HarfBuzz/Pango shaping engine**, because Nastaliq is broken without shaping. Plain PIL rendering is not acceptable.
- Fonts: Jameel Noori Nastaleeq, Noto Nastaliq Urdu, Alvi Nastaleeq, Noto Naskh Arabic, plus 5+ English fonts.
- Text from Urdu Wikipedia and news, English text, and generated mixed Urdu/English lines (about 20% of the data).
- Augmentations: blur, noise, JPEG artefacts, rotation ±3°, perspective, paper/scan textures, ink bleed, contrast changes.
- Output: images plus labels in LMDB or as a folder with `labels.tsv`.

**Licensing:** check every font and dataset license before use. Do not commit restricted data to this repository.

## 6. Hardware and training constraints
- Single RTX 3060. Must train with **mixed precision** (AMP) and fit in 8 GB of VRAM where possible.
- Expected training time: a few hours to a day for the CRNN baseline, 1–3 days for a transformer recogniser.
- Checkpoints, datasets and logs stay out of git (see `.gitignore`). Use TensorBoard or W&B for logging.

## 7. Tech stack
- Python 3.10+, PyTorch (CUDA), OpenCV, Pillow
- PaddleOCR (detection), `python-bidi`, `editdistance` / `jiwer` (metrics)
- Pango/HarfBuzz for rendering (`text2image` from Tesseract, or `pangocairo`)
- Export: ONNX for fast inference

## 8. Milestones

| # | Milestone | Deliverables | Done when |
|---|---|---|---|
| **M1** | Setup and baseline | `requirements.txt`, environment notes, Tesseract `urd+eng` baseline on the test set | Baseline CER/WER recorded in `docs/results.md` |
| **M2** | Synthetic data generator | `scripts/generate_synthetic.py`, charset file, sample of 1,000 images | Visual check confirms Nastaliq renders correctly; 1M lines generated |
| **M3** | CRNN recogniser | `src/` model, dataset, training loop, `scripts/evaluate.py` | Beats the Tesseract baseline on Urdu CER |
| **M4** | Real data and fine-tuning | Labelled real lines, fine-tuned checkpoint | Meets the v1 CER targets |
| **M5** | Mixed-script and transformer upgrade | PARSeq or TrOCR-small trained; bidi handling finalised | Mixed-line CER ≤ 7% |
| **M6** | End-to-end pipeline | Detection + recognition, `ocr.py page.jpg → text`, ONNX export | Full page to text works; speed target met |

## 9. Acceptance criteria (v1)
- [ ] `python ocr.py <image>` outputs UTF-8 text in the correct reading order for a single-column page.
- [ ] Meets the v1 targets in section 4 on the held-out real test set.
- [ ] Training is reproducible from a config file on an RTX 3060.
- [ ] README documents setup, data generation, training, evaluation and inference.

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Model trained on synthetic data fails on real scans | Heavy augmentation, fine-tuning on real data, and a real-only test set |
| Too little labelled real Urdu data | Use Tesseract or the model itself to pre-label lines, then correct them by hand |
| Mixed-direction lines confuse CTC | Visual-order labels plus bidi post-processing; transformer decoder fallback |
| Font or dataset licensing | Track sources and licenses in `docs/data_sources.md` |
| GPU memory limits | AMP, smaller batches, gradient accumulation |

## 11. Open questions
1. Is the target mainly books, newspapers or office documents? This decides which real data to collect first.
2. Does the deployed model need to run on CPU only?
3. Should handwriting move into v1?
4. Is `docs/results.md` enough for experiment tracking, or should we use W&B?

---
*Basim: please comment on this PRD (via issues or PR) before starting M1, especially section 5.2 and the open questions.*
