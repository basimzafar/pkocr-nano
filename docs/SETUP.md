# Setup: RTX 3060 development machine

Target: Windows 10/11 with **WSL2 + Ubuntu 22.04/24.04**, or native Ubuntu.
We recommend WSL2 on Windows because Pango (needed for synthetic Urdu rendering from
Milestone 2) is much easier to install on Linux, and PyTorch can use the GPU from WSL2.

## 1. NVIDIA driver (Windows side)

Install the latest **Game Ready or Studio driver** for the RTX 3060 from nvidia.com.
Don't install a separate Linux driver inside WSL2, because the Windows driver is shared with it.

Check (in Windows PowerShell, and again inside WSL):

```bash
nvidia-smi
```

The output should show `NVIDIA GeForce RTX 3060` and a memory total of `12288MiB` or `8192MiB`.

## 2. WSL2 + Ubuntu (Windows only)

In an **administrator** PowerShell:

```bash
wsl --install -d Ubuntu-24.04
```

Restart, open "Ubuntu" from the Start menu and create a user. Run everything below **inside Ubuntu**.
Keep the repo and datasets in the Linux filesystem (e.g. `~/pkocr_nano-1.0`), not under `/mnt/c`,
because file access under `/mnt/c` is much slower.

## 3. System packages

```bash
sudo apt update
```

```bash
sudo apt install -y git python3-venv python3-dev build-essential \
    tesseract-ocr tesseract-ocr-urd tesseract-ocr-eng \
    libcairo2-dev libgirepository-2.0-dev gir1.2-pango-1.0 pkg-config
```

(The Tesseract packages are only for the benchmark. The Pango/Cairo packages are needed to install
`pycairo` and `PyGObject` from `requirements.txt`, which the synthetic data generator uses.
`libgirepository-2.0-dev` exists on **Ubuntu 24.04**. On 22.04 use `libgirepository1.0-dev` and `pip install "PyGObject<3.51"`.)

## 4. Get the code

```bash
git clone https://github.com/MasoodZaf/PKoCR_Nano-1.0.git ~/pkocr_nano-1.0
```

```bash
cd ~/pkocr_nano-1.0
```

## 5. Python environment

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

Install **PyTorch with CUDA** first. Use the selector at https://pytorch.org/get-started/locally/
(Linux, Pip, CUDA 12.x). It looks like this:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Then the project requirements, and the project itself in editable mode:

```bash
pip install -r requirements.txt
```

```bash
pip install -e .
```

## 6. Check everything

```bash
python scripts/check_env.py
```

Expected: every line `OK`.

```bash
pytest
```

All tests should pass.

## 7. Tesseract benchmark data (optional, recommended)

Ubuntu's `tesseract-ocr-urd` is the "fast" model. For a fair benchmark, also run it against
the more accurate **tessdata_best** models:

```bash
mkdir -p ~/tessdata_best && cd ~/tessdata_best
```

```bash
wget https://github.com/tesseract-ocr/tessdata_best/raw/main/urd.traineddata https://github.com/tesseract-ocr/tessdata_best/raw/main/eng.traineddata
```

Then pass `--tessdata-dir ~/tessdata_best` to `scripts/benchmark_tesseract.py`. Report whichever
Tesseract setup scores better. We should compare ourselves against its best result.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `torch.cuda.is_available()` is False | You installed the CPU build of PyTorch. Reinstall with the `--index-url .../cu12x` command above. Check `nvidia-smi` works inside WSL. |
| `nvidia-smi` not found in WSL | Update the Windows NVIDIA driver and run `wsl --update` in PowerShell. |
| CUDA out of memory | Lower the batch size. On an 8 GB card start at half the batch size used on 12 GB. |
| Training is very slow reading images | Move data out of `/mnt/c` into the Linux home directory. |
