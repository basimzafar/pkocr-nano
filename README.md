# PKoCR Nano 1.0: Urdu + English OCR

A custom OCR model that reads printed Urdu (Nastaliq and Naskh), English, and lines that mix both languages,
built for **books and newspapers**. **Every model is trained from scratch** on a single RTX 3060, with no pretrained weights.

**Start with [PRD.md](PRD.md).** It covers the goals, scope, approach, milestones and acceptance criteria.

## Status

| Milestone | State |
|---|---|
| M1: Setup and baseline | 🟡 Code done; real test set and benchmark numbers pending |
| M2–M6 | Not started |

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
src/pkocr/              our code: metrics, text normalisation, (later) models and training
scripts/                check_env.py, benchmark_tesseract.py, (later) data generation, training
tests/                  pytest tests
configs/                training configs (from M3)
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
