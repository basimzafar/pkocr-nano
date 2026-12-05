# Fonts

Not committed to git. Download them (and verify their checksums) with:

```bash
python scripts/download_fonts.py
```

The list is in `configs/fonts.yaml`, and every font there is under the SIL Open Font License.

| Family | Script | Used for |
|---|---|---|
| Noto Nastaliq Urdu (Regular, Bold) | Nastaliq | Urdu and mixed lines |
| Gulzar | Nastaliq | Urdu and mixed lines |
| Noto Naskh Arabic (Regular, Bold) | Naskh | Urdu and mixed lines |
| Noto Serif, Source Serif 4, Merriweather, Lora, PT Serif, Open Sans | Latin | English lines and English words inside mixed lines |

**More Nastaliq fonts would help the most.** Jameel Noori Nastaleeq is what most Urdu books and newspapers
are printed in. Once its license is checked (`docs/data_sources.md`), copy the file here, add it
to `configs/fonts.yaml` with `url: null` and its sha256, and add its family name under `fonts.urdu`
in a **new** synth config version (e.g. `configs/synth_v2.yaml`).

The generator uses **only** the fonts in this folder (not system fonts), so every machine produces the same images.
