# Data sources and licenses

Every font, text corpus and dataset used for training or testing is listed here **before** we use it.
Check the license yourself. If it is unclear, mark it **UNCLEAR** and don't use it until it's resolved.

Status values: `CANDIDATE` (not yet checked) · `APPROVED` (license checked, OK to use) · `REJECTED`

PRD rule reminder: datasets may contribute **images and human transcriptions only**. Model weights
that come with any dataset or tool are never used.

## Fonts (synthetic rendering, Milestone 2)

| Font | Script | Where from | License | Status | Notes |
|---|---|---|---|---|---|
| Noto Nastaliq Urdu | Nastaliq | Google Fonts | SIL OFL 1.1 | CANDIDATE | |
| Noto Naskh Arabic | Naskh | Google Fonts | SIL OFL 1.1 | CANDIDATE | |
| Jameel Noori Nastaleeq | Nastaliq | | | CANDIDATE | Very common in Urdu print; find out its license |
| Alvi Nastaleeq | Nastaliq | | | CANDIDATE | Find out its license |
| Mehr Nastaliq | Nastaliq | | | CANDIDATE | |
| *(English fonts: Times-like, Arial-like, newspaper serif…)* | Latin | | | CANDIDATE | Prefer OFL/Apache fonts |

## Text corpora (synthetic text)

| Corpus | Language | Where from | License | Status | Notes |
|---|---|---|---|---|---|
| Urdu Wikipedia dump | Urdu | dumps.wikimedia.org | CC BY-SA | CANDIDATE | |
| English Wikipedia (sample) | English | dumps.wikimedia.org | CC BY-SA | CANDIDATE | |
| Urdu news text | Urdu | | | CANDIDATE | Needed for newspaper-style vocabulary |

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
