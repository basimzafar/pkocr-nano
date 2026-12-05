# Provenance log

This log is the evidence for our claim that **PKoCR Nano is trained from scratch** (PRD section 0).

**Rules**
- Add one entry for **every** training run whose checkpoint we keep, including failed and abandoned runs.
- Entries are append-only. Don't edit or delete old entries. If something was wrong, add a correction entry.
- A released model must name the run ID(s) it came from. If a run starts from an earlier checkpoint
  (resume or fine-tune), that checkpoint must itself be one of **our** runs listed here.
- Never load weights from anywhere else. If you do it by mistake, mark the run **INVALID** below.

---

## Entry template

```markdown
### RUN-YYYYMMDD-NN: <short name>

| Field | Value |
|---|---|
| Date started / ended | |
| Who ran it | |
| Git commit | `<hash>`, with the working tree clean (`git status` shows nothing) |
| Config file | `configs/....yaml` |
| Model / architecture | e.g. CRNN v1, our implementation in `src/pkocr/...` |
| Initialisation | **Random**, seed = `<n>`  *or*  continued from **RUN-...** (our own run) |
| Pretrained weights loaded | **None** |
| Training data | Names and versions, e.g. `synthetic v1 (3.2M lines, generator commit abc123)`, `UPTI 2.0 train split` |
| Hardware | RTX 3060 12 GB |
| Training time | |
| Final checkpoint | File name + SHA-256 (`sha256sum model.pt`) |
| Test-set result | CER / WER from `docs/results.md`, or "not evaluated" |
| Status | VALID / ABANDONED / INVALID (reason) |
| Notes | |
```

---

## Runs

*(No training runs yet. The first entry is expected in Milestone 3.)*
