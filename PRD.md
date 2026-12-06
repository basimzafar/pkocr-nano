# PRD: PKoCR Nano 1.0 (Urdu + English OCR Model)

| | |
|---|---|
| **Status** | Draft v0.2 |
| **Owner** | Masood Zafar |
| **Developer** | Basim Zafar |
| **Hardware** | 1× NVIDIA RTX 3060 (12 GB or 8 GB) |
| **Last updated** | 2026-12-05 |

---

## 0. Ground rule: built and trained from scratch

PKoCR Nano is **our own model, trained from scratch**. This is a core requirement because we want to state publicly that the model is entirely ours.

**Allowed**
- Open-source **libraries and tools**: PyTorch, OpenCV, Pango/HarfBuzz, `python-bidi`, metric libraries.
- **Published architectures** (CRNN, DBNet, PARSeq-style transformer), **reimplemented in our own code** and initialised with random weights.
- **Fonts, text corpora and datasets** used as training data, within their licenses.
- **Public human-labelled datasets** (e.g. UPTI, UPTI 2.0, CLE) as training data. *(Decided 2026-12-05.)* These contain images and human transcriptions only. Any model weights shipped with them are still not allowed.
- Existing OCR tools (e.g. Tesseract) **only as an external benchmark** to compare against. They are never part of our pipeline.

**Not allowed**
- Any **pretrained weights**, including ImageNet backbones, PaddleOCR, TrOCR, EasyOCR, Tesseract models or vision-language models.
- Fine-tuning, distilling from, or copying layers out of someone else's model.
- Using another OCR model's output as **training labels**. Every training label comes from our own synthetic generator or from human transcription.

**Proof:** every training run is logged in `docs/provenance.md`. Each entry records the config, random seed, that initialisation was random (no checkpoint loaded), the data sources and versions, the git commit and the result. Released checkpoints must trace back to one of these entries.

## 1. Problem

Existing OCR tools do a poor job on Urdu, especially the **Nastaliq** script used in most Urdu books, newspapers and documents. They also break on lines that mix Urdu and English, such as `میں نے iPhone 15 خریدا`. We want our own model that we can train, improve and run offline.

## 2. Goals

1. Recognise **printed Urdu** text in both Nastaliq and Naskh fonts.
2. Recognise **printed English** text.
3. Correctly handle **mixed Urdu + English lines**, including numbers (both `0-9` and `۰-۹`).
4. Take a full page image as input and return the text in the correct reading order.
5. Fit within an **RTX 3060** for both training and inference.
6. Every model weight is **trained from scratch** by us (see section 0).

### Non-goals (for v1)
- Handwritten text. This is planned for v2.
- Complex layouts such as tables, forms or multi-column magazines. v1 handles single-column pages only.
- Other languages (Arabic, Persian, Hindi). The design should still make them easy to add later.
- A mobile app or cloud API.

## 3. Users and use cases

- **Primary (v1):** digitising printed Urdu **books and newspapers** into searchable text, including pages that mix Urdu and English.
- Later: office documents such as letters and bills.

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
| Preprocess | Grayscale, deskew, binarise (optional) | OpenCV, no learned weights |
| Line detection | **Projection profiles** first (classical, no training), then **our own DBNet-style detector trained from scratch** on synthetic pages | Projection profiles are enough for clean single-column pages. The learned detector handles noisy scans and photos. |
| Line recognition | **CRNN (CNN + BiLSTM + CTC)**, our own implementation, random init | Main v1 model |
| Line recognition (upgrade) | **Transformer recogniser** (PARSeq-style), our own implementation, random init | Milestone 5 |
| Post-process | Unicode bidi algorithm (`python-bidi`) and NFC normalisation | Optional character-level language model, also trained by us, for spell correction later |

### 5.2 Key design decisions
- **Line-level recognition, no character segmentation.** Nastaliq ligatures cannot be segmented reliably.
- **No pretrained weights anywhere** (section 0). Every model starts from random initialisation with a logged seed.
- **Character set**: Urdu letters, diacritics (zer/zabar/pesh/shadd, etc.), Urdu and Arabic-Indic digits, Urdu punctuation (`۔ ، ؟ ؛`), English letters and digits, common symbols, and space. Store it as `configs/charset.txt`.
- **Label order for CTC**: labels are stored in **visual order** (left to right as they appear in the image). The bidi algorithm turns the output back into logical order. A transformer decoder can use logical order directly. This is an open question to decide in Milestone 5.
- **Input size**: line images resized to a height of 48 px with variable width, padded within each batch.
- **Curriculum training**, which matters more without pretraining: start with clean, short, single-script lines, then add longer lines, mixed scripts and heavier augmentation.

### 5.3 Data

Training from scratch needs **more data** than fine-tuning would, so the synthetic generator is the most important piece of the project.

| Source | Type | Target volume |
|---|---|---|
| Synthetic text lines rendered from fonts | Recogniser training | **3–5M lines** |
| Synthetic full pages (lines placed on page backgrounds, with boxes) | Detector training | ~50k pages |
| UPTI 1.0 (CC BY 4.0) | **Synthetic** Nastaliq lines made by other researchers (Noori-style font we can't license ourselves) | 10,063 lines |
| CLE datasets, UTRSet-Real | Real printed Urdu (human-made labels) | As licensing allows (see `docs/data_sources.md`) |
| Our own scanned pages, transcribed by hand | Fine-tuning and **test set** | ≥ 5,000 lines (test set ≥ 500 lines, never trained on) |

**Synthetic generator requirements:**
- Renders with a **HarfBuzz/Pango shaping engine**, because Nastaliq is broken without shaping. Plain PIL rendering is not acceptable.
- Fonts: Jameel Noori Nastaleeq, Noto Nastaliq Urdu, Alvi Nastaleeq, Noto Naskh Arabic, plus 5+ English fonts. More fonts means better generalisation.
- Text from Urdu Wikipedia and news, English text, and generated mixed Urdu/English lines (about 20% of the data).
- Augmentations: blur, noise, JPEG artefacts, rotation ±2° (synth_v1), perspective, paper/scan textures, ink bleed, contrast changes, and simulated print-and-scan.
- Output: images plus labels in LMDB or as a folder with `labels.tsv`.
- *(M2 decisions)* Output is a folder of PNGs (1,000 per sub-folder) plus `labels.tsv`, stored at the model input height of 48 px. 3M lines take about **23 GB**. Labels are in logical (reading) order. The base direction is right-to-left for `urdu` and `mixed` lines and left-to-right for `english`. Sample *i* is fully determined by the config seed, so a dataset can be re-created exactly.

**Labelling real data:** humans transcribe it. Once our own model is good enough, **our model** may pre-fill transcriptions for humans to correct. Other OCR tools must not be used for this (section 0).

**Licensing:** check every font and dataset license before use and record it in `docs/data_sources.md`. Do not commit restricted data to this repository.

## 6. Hardware and training constraints
- Single RTX 3060. Must train with **mixed precision** (AMP) and fit in 8 GB of VRAM where possible.
- Expected training time from scratch: **1–3 days** for the CRNN, **3–7 days** for the transformer recogniser, **1–2 days** for the detector. Training must support resuming from checkpoints because runs will be long.
- Checkpoints, datasets and logs stay out of git (see `.gitignore`). Use TensorBoard or W&B for logging.

## 7. Tech stack
- Python 3.10+, PyTorch (CUDA), OpenCV, Pillow
- All models implemented in **our own PyTorch code** in `src/`. No model-zoo downloads.
- `python-bidi`, `editdistance` / `jiwer` (metrics)
- Pango/HarfBuzz for rendering (`pangocairo`)
- Tesseract: **benchmark only**, installed separately, never imported by the pipeline
- Export: ONNX for fast inference

## 8. Milestones

| # | Milestone | Deliverables | Done when |
|---|---|---|---|
| **M1** | Setup and baseline | `requirements.txt`, environment notes, `docs/provenance.md` template, labelled test set (≥ 500 real lines), Tesseract `urd+eng` benchmark | Benchmark CER/WER recorded in `docs/results.md` |
| **M2** | Synthetic data generator | `scripts/generate_synthetic.py`, charset file, sample of 1,000 images | Visual check confirms Nastaliq renders correctly; 3M+ lines generated |
| **M3** | CRNN recogniser from scratch | `src/` model, dataset, training loop with resume, `scripts/evaluate.py` | Beats the Tesseract benchmark on Urdu CER; run logged in provenance |
| **M4** | Real data and fine-tuning of **our own** checkpoint | Hand-labelled real lines, fine-tuned checkpoint | Meets the v1 CER targets |
| **M5** | Mixed-script and transformer upgrade | PARSeq-style recogniser trained from scratch; bidi handling finalised | Mixed-line CER ≤ 7% |
| **M6** | End-to-end pipeline | Projection-profile + learned detector, `ocr.py page.jpg → text`, ONNX export | Full page to text works; speed target met |

## 9. Acceptance criteria (v1)
- [ ] `python ocr.py <image>` outputs UTF-8 text in the correct reading order for a single-column page.
- [ ] Meets the v1 targets in section 4 on the held-out real test set.
- [ ] **No pretrained weights**: every released checkpoint traces to a run in `docs/provenance.md` that started from random initialisation.
- [ ] Training is reproducible from a config file and seed on an RTX 3060.
- [ ] README documents setup, data generation, training, evaluation and inference.

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| From-scratch model learns slowly or plateaus | Larger and more varied synthetic data, curriculum training, start with the small CRNN before the transformer |
| Model trained on synthetic data fails on real scans | Heavy augmentation, simulated print-and-scan, fine-tuning on real data, and a real-only test set |
| Too little labelled real Urdu data | Hand transcription, using our own model to pre-fill once it works; licensed human-labelled datasets |
| Mixed-direction lines confuse CTC | Visual-order labels plus bidi post-processing; transformer decoder fallback |
| Someone questions the "from scratch" claim | `docs/provenance.md`, fixed seeds, no pretrained-weight downloads in the code, reproducible training |
| Font or dataset licensing | Track sources and licenses in `docs/data_sources.md` |
| GPU memory limits / long runs | AMP, smaller batches, gradient accumulation, resumable checkpoints |

## 11. Open questions
1. Does the deployed model need to run on CPU only?
2. Should handwriting move into v1?
3. Is `docs/results.md` enough for experiment tracking, or should we use W&B?

### Decided
- **Target documents: printed books and newspapers** (2026-12-05). The test set, synthetic fonts, page layouts and augmentations focus on these. Office documents are out of scope for v1.
- **Public human-labelled datasets are allowed** as training data (2026-12-05, see section 0).

---
*Basim: please comment on this PRD (via issues or PR) before starting M1, especially sections 0 and 5.2 and the open questions.*
