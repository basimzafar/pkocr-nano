# PKoCR Nano

**A compact Urdu and English OCR model, trained from scratch.**

PKoCR Nano turns images of text lines into editable text. It reads printed Urdu (Nastaliq and Naskh), English, lines
that mix both, and Urdu handwriting. It is built for real books, newspapers and notebook pages, including phone photos
of them.

Every model here starts from random weights and was trained on a single RTX 3060. No pretrained weights are used, and
no other model's output is used as training labels. Each run records where its weights and data came from.

## Highlights

- **Small:** one model with about 8.5 million parameters reads both print and handwriting.
- **Made for Nastaliq:** fine horizontal steps for its dense, overlapping letters, and correct handling of
  right-to-left text mixed with English and numbers.
- **Language helper:** counts of Urdu letters and words from our own text collection settle close readings. It is not a
  neural network and adds about 1 ms per line.
- **Little hand-typing:** synthetic lines, human-typed public datasets, and self-training on our own unlabelled pages.
- **Complete pipeline:** line detection, data generation, training, self-training, scoring and tests.

## Model at a glance

| | |
|---|---|
| Model | `crnn_v2_ft_hand6_001`: CRNN (6 convolution stages, then a 2-layer bidirectional LSTM) trained with CTC loss |
| Parameters | 8,535,156 (about 8.5 million) |
| Weights file | 34 MB (17 MB in half precision) |
| Input | one text line, scaled to 48 px high, any width |
| Characters | 179: Urdu and English letters, digits, punctuation |
| Language helper | 617 MB of letter and word counts from about 226 million characters of our own text collection; no neural network |
| Trained on | 3 million synthetic lines, UTRSet-Real (8,916 printed lines), UHWR and PUCIT-OHUL (about 24,000 handwritten lines), and our own unlabelled book, newspaper and notebook pages |
| Training | from random weights on one RTX 3060 (12 GB); the base run took about 13 hours, each fine-tuning round 1-2 hours |
| Weights published | Yes: the model and the language helper are attached to the [v1.0 release](https://github.com/basimzafar/pkocr-nano/releases/tag/v1.0); `scripts/download_models.py` puts them in place |

### Speed

Measured on an RTX 3060 with a Ryzen 5 5600X, with the language helper, page type given:

| Page | Lines per page | Time per page |
|---|---|---|
| Book page (phone photo) | about 25 | 0.5 s |
| Handwritten notebook page (phone photo) | about 30 | 0.8 s |
| Full newspaper page (large scan) | about 670 | 4-23 s, 10 s on average |

One line takes about 3.5 ms on the GPU (5 ms with the language helper) and about 70 ms on the CPU alone. Finding
the page type automatically tries all three ways and takes 2-5 times as long; tilted pages add a few seconds.
Loading the model and the helper takes about 1.3 s, once.

## Results

Best model: `crnn_v2_ft_hand6_001`. These lines were never used for training or for choosing settings. Lower is better.

| Test lines | Lines | Characters wrong | with language helper | Words wrong | with language helper |
|---|---|---|---|---|---|
| UTRSet-Real, printed books | 2,073 | 6.98% | **6.15%** | 29.3% | **27.2%** |
| The same lines made to look like phone photos | 2,073 | 10.90% | **9.19%** | 36.9% | **31.8%** |
| UHWR, handwriting | 1,032 | 8.66% | **5.67%** | 31.4% | **20.0%** |
| PUCIT-OHUL, handwriting | 907 | 12.54% | **9.38%** | 37.4% | **25.2%** |

About 1-3% of the handwriting lines are left out because they contain characters the model has no class for. The
language helper has its own settings for handwriting, chosen on handwriting validation lines; handwritten pages are
read with them.

### Known limits

- The output still needs proofreading, especially for handwriting.
- On very unclear writing, the language helper can replace a nonsense word with a real but wrong one.
- Some passages in the handwriting datasets were copied by several writers, so a little test text also appears in
  training lines. Results on completely new text may be somewhat worse.
- Newspaper front pages read poorly: big headlines, white text on black and text around pictures are often missed, and
  stories can come out mixed. Inside pages with plain columns read much better.

## How it works

1. **Find the lines.** Printed pages are split into lines, and curved lines in book photos are straightened. On
   notebook pages, the ruled lines are used as a guide.
2. **Read each line.** A CRNN (convolutional layers, then a two-layer BiLSTM) trained with CTC loss reads the image
   from left to right at 48 px high.
3. **Choose between close readings.** A beam search combines what the model sees with the language helper.
4. **Restore the reading order.** The left-to-right result is converted back to normal Urdu reading order.

## How it was trained

| Run | What it added |
|---|---|
| `crnn_v2_001` | Random start; synthetic printed lines in Urdu, English and both |
| `crnn_v2_ft_utr_001` | Real printed book lines (UTRSet-Real) |
| `crnn_v2_ft_self_001`, `self2_001` | Our own book and newspaper pages, labelled by the model where it was confident |
| `crnn_v2_ft_photo_001` | Photo effects: low resolution, blur, faded ink, JPEG |
| `crnn_v2_ft_hand1_001`, `hand2_001` | Drawn handwriting with known text, and readable parts of our own notebook pages |
| `crnn_v2_ft_hand3_001` | Real handwriting typed by people (UHWR, PUCIT-OHUL) |
| `crnn_v2_ft_hand4_001` | Our own pages read again by the best model for each kind |
| `crnn_v2_ft_hand5_001` | Typed answers checked against the model (mismatched lines left out), rare letters shown more often, slanted lines |
| `crnn_v2_ft_hand6_001` | Parts of our own handwritten pages that the model and the language helper read with high confidence |

Each run starts from the best checkpoint of the one before it. Its settings are in `configs/`.

### Tried, and kept out

These were tested on validation lines and then on the test lines, and gave no real gain over `crnn_v2_ft_hand6_001`:

- **Another self-training round** (`crnn_v2_ft_hand7_001`, `scripts/train_round7.py`): a tie, within 0.1 points.
- **Levelling each cut line** before reading: no gain; the model already copes with slanted lines.
- **A whole-line text checker** (`scripts/line_checker.py`), a small network trained on our text to choose between
  the helper's readings: no gain on print, 0.1 points on handwriting.
- **Combining models** (`scripts/combine_models.py`): averaging the weights or the outputs of hand5, hand6 and hand7
  gave at most 0.06 points.

The right reading is often among the helper's best readings: choosing perfectly among them would bring printed books
from 6.1% to about 4% characters wrong. Telling them apart needs more typed real lines or a larger model.

## Getting started

**To read pages on Linux, Windows or macOS, follow [docs/INSTALL.md](docs/INSTALL.md):** step-by-step installation
for each system, downloading the model files, and how to run it. Everything, the language helper included, works on
all three.

Training needs Linux (or WSL2) and an NVIDIA GPU. Full instructions: [docs/SETUP.md](docs/SETUP.md).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt && pip install -e .
python scripts/check_env.py
pytest
```

### Read pages

The model and the language helper file are too large for git. Download them from the release first:

```bash
python scripts/download_models.py
```

```bash
python scripts/read_pages.py my_pages --out my_pages_text
```

`my_pages` is a picture or a folder of pictures: book pages, newspaper pages or handwriting on ruled paper. Each page gives
a `.txt` file in reading order and an `.html` file for proofreading, with doubtful words marked.
Tilted pages (up to 12 degrees either way) are straightened first when that reads better.

To try one page at a time in the browser:

```bash
python scripts/try_pages.py
```

Then open http://localhost:8765 and drop a page on it. Each line shows its picture next to the text that was read. You can
correct a line or flag it as wrong, and choose which model reads it. "Save for Claude" keeps the page and your notes in
`data/checks/`.

### Read a line image

```python
from pkocr.recognizer import Recognizer

reader = Recognizer("runs/crnn_v2_ft_hand6_001/best.pt", helper="data/language/v1.bin")
print(reader.read("line.png"))
```

Leave out `helper` to use the model alone. The helper needs `g++` the first time it runs.

### Train it yourself

```bash
python scripts/download_fonts.py                      # fonts; build data/corpus as its README describes
python scripts/generate_synthetic.py --config configs/synth_v2.yaml --out data/synthetic/v2 --count 3000000
python scripts/pack_dataset.py --labels data/synthetic/v2/labels.tsv --out data/synthetic/v2/packed
python scripts/train.py --config configs/crnn_v2.yaml --run-dir runs/crnn_v2_001
python scripts/build_language_helper.py               # also needs the labelled datasets, to leave out test text
```

To continue a stopped training run, use `python scripts/train.py --run-dir runs/crnn_v2_001 --resume`.

The later rounds each have one script, with instructions at the top of the file: `self_train.py`,
`train_handwriting.py`, `train_handwriting_real.py`, and `train_round4.py` to `train_round7.py`. They show live
progress and time left, and resume when run again.

## Repository layout

```
src/pkocr/            model, training, line finding, language helper, text handling, metrics
src/pkocr/synth/      synthetic print and drawn handwriting
scripts/              data preparation, training rounds, scoring
configs/              settings for every run, the character set and the font list
tests/                pytest tests
docs/                 setup, data sources, provenance log, results
PRD.md                goals, scope and rules of the project
```

## Data and licensing

Not in this repository: datasets, page scans, fonts and text collections. The trained model and the language
helper are in the [v1.0 release](https://github.com/basimzafar/pkocr-nano/releases/tag/v1.0). The datasets (UTRSet-Real,
UHWR, PUCIT-OHUL, and for Arabic printed_500k and AMIDDA) belong to their authors and have their own terms, some of
them non-commercial. Models trained on them are for non-commercial use. Check those terms, or get permission, before
using the datasets or models trained on them. Sources are listed in
[docs/data_sources.md](docs/data_sources.md).

The code is released under the [MIT License](LICENSE). That covers the code only, not the datasets, fonts, text
collections or trained models.
