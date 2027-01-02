# Data sources and licenses

Every font, text corpus and dataset used for training or testing is listed here **before** we use it.
Check the license yourself. If it is unclear, mark it **UNCLEAR** and don't use it until it's resolved.

Status values: `CANDIDATE` (not yet checked) · `APPROVED` (license checked, OK to use) · `REJECTED`

PRD rule reminder: datasets may contribute **images and human transcriptions only**. Model weights
that come with any dataset or tool are never used.

## Fonts (synthetic rendering, Milestone 2)

Downloaded by `scripts/download_fonts.py` from the URLs and checksums in `configs/fonts.yaml`.

| Font | Script | Where from | License | Status | Notes |
|---|---|---|---|---|---|
| Noto Nastaliq Urdu (Regular, Bold) | Nastaliq | github.com/notofonts | SIL OFL 1.1 | APPROVED | In synth_v1 |
| Gulzar | Nastaliq | github.com/google/fonts (`ofl/`) | SIL OFL 1.1 | APPROVED | In synth_v1 |
| Noto Naskh Arabic (Regular, Bold) | Naskh | github.com/notofonts | SIL OFL 1.1 | APPROVED | In synth_v1 |
| Noto Serif, Source Serif 4, Merriweather, Lora, PT Serif, Open Sans | Latin | github.com/google/fonts (`ofl/`) | SIL OFL 1.1 | APPROVED | In synth_v1 |
| Jameel Noori Nastaleeq (Regular) | Nastaliq | No official source exists. Downloaded 2026-12-06 from urdulabs.com (URL in `configs/fonts.yaml`); byte-identical to the copy on jameelnoori.com. SHA-256 `39c54f1646a6a4f68408f3a26400e457cb1e52226c284d8c4ab36a3363520e0f`, 10,784,980 bytes | Owner confirmed the project's license. The file itself only says "Free Of Charge For Urdu Lovers"; designer "Urdu Lover", "Version 1; 2008", embedding fsType 4 | APPROVED (2026-12-06, owner decision) | **Most important font**: most Urdu print uses it. 19,658 glyphs. Lacks U+06D3 (ۓ) and U+0658, so the generator skips lines with those for this font. Never committed. Used in `synth_v2`. |
| Alvi Nastaleeq | Nastaliq | | | CANDIDATE | Find out its license |
| Mehr Nastaliq | Nastaliq | | | CANDIDATE | |

## Text corpora (synthetic text)

Built with `scripts/prepare_corpus.py` (see `data/corpus/README.md`).

| Corpus | Language | Where from | License | Status | Notes |
|---|---|---|---|---|---|
| Urdu Wikipedia (cirrussearch content dump) | Urdu | dumps.wikimedia.org/other/cirrussearch | CC BY-SA 4.0 | IN USE, owner to confirm | Text is only used as rendering input, not redistributed |
| Simple English Wikipedia (cirrussearch content dump) | English | dumps.wikimedia.org/other/cirrussearch | CC BY-SA 4.0 | IN USE, owner to confirm | Same |
| Urdu news text | Urdu | | | CANDIDATE | Needed for newspaper vocabulary and style |
| Urdu News Dataset 1M | Urdu | data.mendeley.com/datasets/834vsxnb99 (v4, DOI 10.17632/834vsxnb99.4) | Labelled **CC BY 4.0**, but its description also says "non-commercial research purpose only by crediting the news source" | **UNCLEAR**, owner to decide | 1M+ news stories in 4 categories. Best news-text candidate. Resolve the conflicting terms (e.g. ask the authors) before use. |
| UPTI 2.0 ground truth | Urdu | zenodo.org/records/21682056 | CC BY 4.0 | CANDIDATE, looks OK | Text only: 120,000 Urdu lines (no images in the deposit). Usable as extra corpus text. Credit: Naeem, Zia, Awan, Shafait, Ul-Hasan, ICDAR 2017. |
| makhzan | Urdu | github.com/zeerakahmed/makhzan | README contradicts itself ("free for commercial use" vs "standard copyright, no redistribution") | **UNCLEAR** | 6.26M words. Avoid unless the author confirms. |
| COUNTER | Urdu | ucrel.lancs.ac.uk | CC BY-NC-SA 4.0 | REJECTED for now | Non-commercial only; small (1,200 documents). |

## Labelled datasets (real images)

| Dataset | Content | Where from | License | Status | Notes |
|---|---|---|---|---|---|
| UPTI 1.0 | **Synthetic** (rendered, not scanned) Nastaliq lines, 10,063 lines, clean + degraded versions | zenodo.org/records/21679973 (`UPTI-1.zip`, 1.1 GB, md5 `72f9fef59f3117ab08ed0aa6694c5dec`) | CC BY 4.0 | APPROVED (owner to confirm) | Credit: Sabbour & Shafait, SPIE 2013. Labels come from the rendered text, not from an OCR model, so PRD section 0 allows it. Useful because it is Noori-style Nastaliq, which our own fonts lack. **Not real data**: never use it as a test set. |
| UPTI 2.0 | Synthetic lines in Alvi, Jameel Noori, Nafees and Pak Nastaleeq | zenodo.org/records/21682056 | CC BY 4.0 | Images NOT available | The Zenodo deposit has only the 120,000 text lines (see corpora above). The images would have to be requested from the authors. |
| UTRSet-Real | Real scanned printed Urdu lines, 11,000+ | github.com/abdur75648/UTRNet-High-Resolution-Urdu-Text-Recognition | CC BY-NC-SA 4.0 (non-commercial, academic only) | APPROVED (owner decision) | Real scans. The owner states they have a commercial agreement for it; keep a copy with the project records. Not redistributed. Ignore the model weights in that repo (PRD section 0). |
| UHWR | Real Urdu handwriting, 10,605 lines with typed text | Downloaded by the owner, 2026-12 | No licence file in the download | APPROVED (2026-12-18, owner decision) | The owner states they have authorisation to use it. Not redistributed. Its test split is never trained on. |
| PUCIT-OHUL | Real Urdu handwriting by 100 writers, 7,401 lines with typed text | Downloaded by the owner, 2026-12 | Readme: non-commercial terms | APPROVED (2026-12-18, owner decision) | The owner states they have authorisation to use it. Not redistributed. Its test split is never trained on. |
| CLE datasets | Printed Urdu (books) | Center for Language Engineering, Lahore | | CANDIDATE | May require a request |
| Arabic Printed OCR Lines (printed_500k) | **Synthetic** printed Arabic lines: 500,000 train + 2,000 check, Arabic Wikipedia text in 15 OFL typefaces, no vowel marks, Western digits | Hugging Face dataset card "Arabic Printed OCR Lines — Synthetic, 500k"; downloaded by the owner, 2026-12 | CC BY-SA 4.0 (from Arabic Wikipedia, wikimedia/wikipedia 20231101.ar) | APPROVED (2026-12-27, owner decision) | Credit: Arabic Wikipedia, CC BY-SA 4.0. **Not real data**: its check lines give only a practice score. Imported by scripts/import_arabic.py (check lines: even numbers val, odd numbers test). |
| AMIDDA | Real handwritten Arabic lines, 66,779: manuscripts (RASAM-1/2, TARIMA, BAYBARS, ISKANDAR, RASM) and modern handwriting (KHATT, MUHARAF) | calfa-ai/AMIDDA on Hugging Face; downloaded by the owner, 2026-12 | Mixed: each sub-collection keeps its own licence; several (e.g. KHATT) are non-commercial | APPROVED (2026-12-27, owner decision: non-commercial project) | Credit: Vidal-Gorène et al., "Lessons from AMIDDA", HIP 2026 @ ICDAR 2026. Its test split is never trained on; every 6th line of its validation split chooses checkpoints. Lines with Persian or Urdu letters are left out. |

## Our own data

| Dataset | Content | Location | Status | Notes |
|---|---|---|---|---|
| PKoCR real test set | Real book & newspaper lines, hand-transcribed | `data/test/` (not in git) | In progress (M1) | **Never used for training** |
