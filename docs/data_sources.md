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
| Jameel Noori Nastaleeq | Nastaliq | | | CANDIDATE | **Most important missing font**: most Urdu print uses it. Find out its license. |
| Alvi Nastaleeq | Nastaliq | | | CANDIDATE | Find out its license |
| Mehr Nastaliq | Nastaliq | | | CANDIDATE | |

## Text corpora (synthetic text)

Built with `scripts/prepare_corpus.py` (see `data/corpus/README.md`).

| Corpus | Language | Where from | License | Status | Notes |
|---|---|---|---|---|---|
| Urdu Wikipedia (cirrussearch content dump) | Urdu | dumps.wikimedia.org/other/cirrussearch | CC BY-SA 4.0 | IN USE, owner to confirm | Text is only used as rendering input, not redistributed |
| Simple English Wikipedia (cirrussearch content dump) | English | dumps.wikimedia.org/other/cirrussearch | CC BY-SA 4.0 | IN USE, owner to confirm | Same |
| Urdu news text | Urdu | | | CANDIDATE | Needed for newspaper vocabulary and style |

## Labelled datasets (real images)

| Dataset | Content | Where from | License | Status | Notes |
|---|---|---|---|---|---|
| UPTI | Printed Urdu text lines (Nastaliq) | | | CANDIDATE | Check if research-only |
| UPTI 2.0 | Printed Urdu text lines | | | CANDIDATE | Check if research-only |
| CLE datasets | Printed Urdu (books) | Center for Language Engineering, Lahore | | CANDIDATE | May require a request |

## Our own data

| Dataset | Content | Location | Status | Notes |
|---|---|---|---|---|
| PKoCR real test set | Real book & newspaper lines, hand-transcribed | `data/test/` (not in git) | In progress (M1) | **Never used for training** |
