# PKoCR Nano 1.0: Urdu + English OCR

A custom OCR model that reads printed Urdu (Nastaliq and Naskh), English, and lines that mix both languages. It is trained on a single RTX 3060.

**Start with [PRD.md](PRD.md).** It covers the goals, scope, approach, milestones and acceptance criteria.

## Repository layout

```
configs/        training / model configs
data/fonts/     font files used for synthetic rendering (check each font's license before committing it)
data/corpus/    small text samples (large corpora stay out of git)
scripts/        data generation, evaluation and export scripts
src/            model, dataset and training code
```

## Quick start (to be filled in during Milestone 1)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
