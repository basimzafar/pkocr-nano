# Text corpora

Not committed to git. The generator needs two files here: `ur.txt` and `en.txt`, one sentence per line.

## Recommended source: Wikipedia plain-text ("cirrussearch") dumps

These already contain plain text, so no wiki markup has to be cleaned. Pick the newest dated folder at
https://dumps.wikimedia.org/other/cirrussearch/ and download (sizes as of Dec 2025):

```bash
wget https://dumps.wikimedia.org/other/cirrussearch/20251229/urwiki-20251229-cirrussearch-content.json.gz
```

(about 0.9 GB, Urdu Wikipedia)

```bash
wget https://dumps.wikimedia.org/other/cirrussearch/20251229/simplewiki-20251229-cirrussearch-content.json.gz
```

(about 0.6 GB, Simple English Wikipedia)

Then build the corpora:

```bash
python scripts/prepare_corpus.py --lang ur --out data/corpus/ur.txt urwiki-*-cirrussearch-content.json.gz
```

```bash
python scripts/prepare_corpus.py --lang en --out data/corpus/en.txt simplewiki-*-cirrussearch-content.json.gz
```

`prepare_corpus.py` also accepts plain `.txt` files, so **Urdu news text** can be added the same way.
That matters for us, because Wikipedia language is not newspaper language. Record every source and its
license in `docs/data_sources.md`.

Each run prints how many sentences were kept and dropped. A sentence is dropped if it has a character
outside `configs/charset.txt`, is too short or long, is in the wrong script, or is a duplicate.
