# PKoCR Nano 1.0: Urdu + English OCR

A custom OCR model that reads printed Urdu (Nastaliq and Naskh), English, and lines that mix both languages,
built for **books and newspapers**. **Every model is trained from scratch** on a single RTX 3060, with no pretrained weights.

**Start with [PRD.md](PRD.md).** It covers the goals, scope, approach, milestones and acceptance criteria.

## Status

| Milestone | State |
|---|---|
| M1: Setup and baseline | 🟡 Code done; real test set and benchmark numbers pending |
| M2: Synthetic data generator | 🟡 Code done and tested; full 3M-line dataset to be generated on the PC |
| M3: CRNN recogniser from scratch | 🟡 Code done and tested on CPU; first real training run to be done on the RTX 3060 |
| M4–M6 | Not started |

## Quick start

Full instructions for Windows (WSL2) and Ubuntu: **[docs/SETUP.md](docs/SETUP.md)**.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt && pip install -e .
python scripts/check_env.py
pytest
```

## Repository layout

```
PRD.md                  product requirements (read first)
docs/SETUP.md           machine setup (driver, WSL2, CUDA PyTorch, Tesseract)
docs/provenance.md      log of every training run: evidence for the "from scratch" claim
docs/data_sources.md    every font / corpus / dataset and its license
docs/results.md         all reported CER/WER numbers
data/test/README.md     real test-set format + transcription rules (images are not in git)
src/pkocr/              our code: metrics, text normalisation, charset
src/pkocr/synth/        synthetic data: text sampling, Pango rendering, augmentation
src/pkocr/models/       CRNN model (our own implementation, random init)
src/pkocr/training.py   training loop; data.py batching; codec.py + bidi_order.py label order
src/pkocr/recognizer.py load a checkpoint and read line images
scripts/                check_env, benchmark_tesseract, download_fonts, prepare_corpus,
                        generate_synthetic, preview_synthetic, make_charset
tests/                  pytest tests
configs/                charset.txt, fonts.yaml, synth_v1.yaml, crnn_v1.yaml
runs/                   training runs: checkpoints, TensorBoard logs, provenance (not in git)
data/fonts, data/corpus downloaded fonts and text (not in git; see their READMEs)
```

## Milestone 1 checklist

- [x] `requirements.txt`, `pyproject.toml`, setup guide
- [x] `scripts/check_env.py`: GPU / CUDA / AMP / Tesseract check
- [x] CER/WER metrics with Urdu-aware normalisation (`src/pkocr/metrics.py`, `textnorm.py`) + tests
- [x] Test-set format and transcription rules (`data/test/README.md`)
- [x] Tesseract benchmark script (`scripts/benchmark_tesseract.py`)
- [x] `docs/provenance.md`, `docs/data_sources.md`, `docs/results.md` templates
- [ ] Run `check_env.py` on the RTX 3060 PC: all OK
- [ ] Collect and transcribe **≥ 500 real lines** from books and newspapers into `data/test/`
- [ ] Run the Tesseract benchmark (default and `tessdata_best`) and record it in `docs/results.md`

## Generating synthetic training data (Milestone 2)

```bash
python scripts/download_fonts.py
```

Build `data/corpus/ur.txt` and `data/corpus/en.txt` as described in [data/corpus/README.md](data/corpus/README.md). Then do a small test run and look at it:

```bash
python scripts/generate_synthetic.py --out data/synthetic/test --count 2000
```

```bash
python scripts/preview_synthetic.py --data data/synthetic/test --n 40 --out preview.png
```

Every image in `preview.png` has its label drawn cleanly underneath. They must say the same thing. Then generate the full set:

```bash
python scripts/generate_synthetic.py --out data/synthetic/v1 --count 3000000
```

This takes about 2–3 hours on 4 CPU cores (less with more cores) and needs about **23 GB** of disk.
If it is interrupted, run the same command again and it continues where it stopped.
Each sample is fully determined by the seed in `configs/synth_v1.yaml`, so the dataset can be re-created exactly.
`meta.json` records the config, git commit and font and corpus checksums for `docs/provenance.md`.

## Milestone 2 checklist

- [x] Character set: 179 characters (Urdu letters and diacritics, Urdu and Latin digits, punctuation, ASCII) in `configs/charset.txt`
- [x] Font manifest with checksums, and a download script (11 open-licensed fonts: 3 Nastaliq, 2 Naskh, 6 Latin)
- [x] Corpus builder for Wikipedia dumps and plain text (`scripts/prepare_corpus.py`)
- [x] Pango renderer with correct Nastaliq shaping, right-to-left order and mixed Urdu/English lines, using only our own fonts
- [x] Book and newspaper augmentation: newsprint, show-through, neighbouring lines, blur, low resolution, JPEG and more
- [x] Parallel, resumable, deterministic generator with provenance `meta.json`, plus a preview contact sheet
- [x] Tests (`tests/test_synth.py`)
- [ ] On the PC: build full corpora from the complete dumps, preview 40+ samples, then generate 3M lines
- [ ] Add Jameel Noori Nastaleeq (and other Nastaliq fonts) once licenses are checked, in `synth_v2`
- [ ] Add Urdu news text to the corpus

## Training the recogniser (Milestone 3)

Needs the synthetic dataset from Milestone 2 in `data/synthetic/v1/`. Start a run:

```bash
python scripts/train.py --config configs/crnn_v1.yaml --run-dir runs/crnn_v1_001
```

If it stops (power cut, Ctrl+C), continue exactly where it left off:

```bash
python scripts/train.py --run-dir runs/crnn_v1_001 --resume
```

Watch the loss and the validation error rate (CER) per script in TensorBoard at http://localhost:6006:

```bash
tensorboard --logdir runs
```

When it finishes, test it on the real test set and compare with the Tesseract benchmark:

```bash
python scripts/evaluate.py --checkpoint runs/crnn_v1_001/best.pt --labels data/test/labels.tsv
```

Then paste `runs/crnn_v1_001/provenance_entry.md` into `docs/provenance.md` and the table into `docs/results.md`.

**8 GB card or "CUDA out of memory":** lower `batch_size` to 32 and `max_pixels` to 2000000 in a copy of the config.
**Training speed:** the log prints `lines/s`. If the GPU is under-used, image loading is the bottleneck. Raise `num_workers` (up to the number of CPU cores) and keep the data on the Linux disk, not under `/mnt/c`.

**How labels work.** The model reads the image left to right, so it is trained on the **visual** order of the
characters (the `visual` column, taken from Pango when the image was drawn). Its output is converted back to normal
reading order by `pkocr.bidi_order.to_logical`, which checks its answer. A few mixed lines are genuinely ambiguous,
because two reading orders draw the same image (e.g. a number next to an English word inside an Urdu line).
This is a limit of right-to-left/left-to-right text itself, not a bug.
`evaluate.py` therefore reports the strict CER (**All**) and an *order-adjusted* CER that doesn't count those
unrecoverable orderings. **Report the strict number in `docs/results.md`.** The adjusted one only shows how much
of the error is due to ambiguity rather than misread characters.

**Provenance.** A run starts from random weights with the seed in its config, and writes `provenance.json`
(git commit, data checksums, GPU, "pretrained weights: none"). `--resume` only accepts our own run folders,
and there is no option to load any other weights.

## Milestone 3 checklist

- [x] Label order: Pango visual order stored in synthetic labels; verified visual-to-reading-order conversion
- [x] CRNN (CNN + BiLSTM + CTC), our own implementation, about 8.5M parameters, random initialisation
- [x] Width-bucketed, resumable batching with a short-lines-first curriculum
- [x] Training loop: mixed precision, warmup and cosine learning rate, gradient clipping, best/last checkpoints, TensorBoard
- [x] `scripts/evaluate.py` (same table layout as the Tesseract benchmark), `pkocr.recognizer.Recognizer`
- [x] Provenance record per run and a draft entry for `docs/provenance.md`
- [x] Tests; overfit check on CPU
- [ ] First full run on the RTX 3060 (`runs/crnn_v1_001`)
- [ ] Evaluate on the real test set: **beat Tesseract on Urdu CER** (the M3 goal)
