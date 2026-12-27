# Installing and running PKoCR Nano

This guide is for **reading pages** with the trained model. To train models yourself, see [SETUP.md](SETUP.md).

## What works where

| System | Reads pages | Language helper | NVIDIA graphics card |
|---|---|---|---|
| Linux (Ubuntu, Debian, Fedora...) | Yes | Yes | Used if present |
| Windows 10/11 | Yes | Yes | Used if present |
| Windows 10/11 with WSL2 | Yes | Yes | Used if present |
| macOS (Intel or Apple silicon) | Yes | Yes | Runs on the processor |

The language helper is a small C++ program that improves the readings (on printed book lines, 6.2% of characters
wrong instead of 7.0%; on handwriting 5.7-9.4% instead of 8.7-12.5%). It is compiled once, the first time it is
used. On Windows the download script puts in a ready-made copy, so no compiler is needed.

A graphics card is not needed. On the processor alone, a book page takes a few seconds instead of half a second.

## What you need

- **Python 3.10 or newer** (3.12 recommended)
- **Git**, to download the code
- **About 2 GB of free space:** about 1 GB for PyTorch and the libraries, 650 MB for the model files
- **An internet connection** for the first setup

The model files are not in the git repository; they are attached to the
[v1.0 release](https://github.com/basimzafar/pkocr-nano/releases/tag/v1.0), and `scripts/download_models.py`
downloads them and puts them in place (step 6 below):

| File | Size | Goes to |
|---|---|---|
| `crnn_v2_ft_hand6_001.pt`, the model | 34 MB | `runs/crnn_v2_ft_hand6_001/best.pt` |
| `v1.bin.gz`, the language helper (unpacked by the script) | 183 MB, 617 MB unpacked | `data/language/v1.bin` |
| `langhelp_fc7859b718a5.dll`, the helper compiled for Windows | 0.2 MB | `%USERPROFILE%\.cache\pkocr\` (Windows only) |

## Linux

**1. Install system packages.** On Ubuntu or Debian:

```bash
sudo apt update
```

```bash
sudo apt install -y git python3-venv python3-dev build-essential
```

On Fedora: `sudo dnf install -y git python3-devel gcc-c++`.

**2. Download the code:**

```bash
git clone https://github.com/basimzafar/pkocr-nano.git
```

```bash
cd pkocr-nano
```

**3. Make a Python environment and turn it on:**

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

**4. Install PyTorch.** With an NVIDIA graphics card:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Without one (processor only, smaller download):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**5. Install the rest:**

```bash
pip install numpy opencv-python-headless python-bidi pyyaml
```

```bash
pip install -e .
```

**6. Download the model files:**

```bash
python scripts/download_models.py
```

It shows its progress and time left. Run it again if the connection drops; files already in place are kept.

**7. Check it:** see [Check the installation](#check-the-installation).

## Windows

**1. Install Python 3.12** from https://www.python.org/downloads/. In the installer, tick
**Add python.exe to PATH**.

**2. Install Git** from https://git-scm.com/download/win, with the default choices.

**3. If you have an NVIDIA graphics card**, install its latest driver from nvidia.com.

**4. Open PowerShell** (Start menu, type PowerShell) and run these one at a time. They put the project in a
`pkocr-nano` folder in your user folder; `cd` to another folder first to put it elsewhere.

```powershell
git clone https://github.com/basimzafar/pkocr-nano.git
```

```powershell
cd pkocr-nano
```

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run the last command, run this once and try it again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**5. Install PyTorch.** With an NVIDIA graphics card:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Without one:

```powershell
pip install torch
```

**6. Install the rest:**

```powershell
pip install numpy opencv-python-headless python-bidi pyyaml
```

```powershell
pip install -e .
```

**7. Download the model files** (this also puts the ready-made language helper in place):

```powershell
python scripts/download_models.py
```

**8. Check it:** see [Check the installation](#check-the-installation).

### Windows with WSL2 (optional)

WSL2 runs Linux inside Windows. Use it if you also want to train models. Open PowerShell **as administrator**:

```powershell
wsl --install -d Ubuntu-24.04
```

Restart when asked, open **Ubuntu** from the Start menu, choose a user name and password, and follow the
[Linux](#linux) steps in the Ubuntu window. Keep the code in the Linux home folder (the `git clone` there does
this), not under `/mnt/c`, because that is much slower. Windows drives are under `/mnt`: for example
`python scripts/read_pages.py /mnt/d/scans` reads a folder on drive D. The NVIDIA driver installed in Windows is
used inside WSL too; don't install one inside Linux.

## macOS

**1. Install Apple's command line tools** (Git and the C++ compiler for the language helper). In Terminal:

```bash
xcode-select --install
```

**2. Install Python 3.12** from https://www.python.org/downloads/, or with Homebrew: `brew install python@3.12`.

**3. Download the code and make an environment:**

```bash
git clone https://github.com/basimzafar/pkocr-nano.git
```

```bash
cd pkocr-nano
```

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

**4. Install PyTorch and the rest:**

```bash
pip install torch numpy opencv-python-headless python-bidi pyyaml
```

```bash
pip install -e .
```

**5. Download the model files:**

```bash
python scripts/download_models.py
```

**6. Check it:** see [Check the installation](#check-the-installation).

## Check the installation

With the environment turned on, in the `pkocr-nano` folder:

```bash
python -c "import torch, pkocr; print('PyTorch', torch.__version__, '| NVIDIA card:', torch.cuda.is_available())"
```

`NVIDIA card: True` means the graphics card will be used. `False` is fine too: reading then runs on the
processor.

## Read pages

Each time you open a new terminal window, go to the `pkocr-nano` folder and turn the environment on:

- Linux, WSL and macOS: `source .venv/bin/activate`
- Windows: `.venv\Scripts\Activate.ps1`

**Read a picture, or a whole folder of pictures:**

```bash
python scripts/read_pages.py my_pages
```

On Windows a full path works too, for example `python scripts/read_pages.py "D:\Scans\Book 1"`.

The text goes into a new folder next to it, `my_pages_text`. Each page gives:

- a `.txt` file with the text in reading order
- an `.html` file to open in a browser, with each line's picture next to its text, and doubtful words marked:
  orange words are probably wrong, yellow ones are worth checking

The first page takes a few seconds longer while the model loads. The very first time, the language helper is
also compiled (a few seconds; not on Windows, where the ready-made copy is used).

Useful options:

| Option | What it does |
|---|---|
| `--out folder` | where to put the text |
| `--type book`, `newspaper` or `handwriting` | say what kind of page it is: faster and often better than finding out (default `auto`) |
| `--no-helper` | read without the language helper |
| `--again` | read pages again that were read before (otherwise they are skipped) |
| `--model path/to/best.pt` | use another model |

Pictures can be JPG, PNG, TIFF, BMP or WebP: phone photos or scans. Handwriting works best on ruled paper.

**Try pages in the browser:**

```bash
python scripts/try_pages.py
```

Then open http://localhost:8765. Drop a page on it, or paste one. Each line shows its picture next to the text that
was read. To stop it, press Ctrl+C in the window where it runs.

**From your own Python code**, for pictures of single lines:

```python
from pkocr.recognizer import Recognizer

reader = Recognizer("runs/crnn_v2_ft_hand6_001/best.pt", helper="data/language/v1.bin")  # or leave out helper=
print(reader.read("line.png"))
```

## Updating

In the `pkocr-nano` folder, with the environment turned on:

```bash
git pull
```

```bash
pip install -e .
```

```bash
python scripts/download_models.py
```

## Problems

| Problem | What to do |
|---|---|
| `No such file or directory: ... best.pt` or `... v1.bin` | Run `python scripts/download_models.py` in the `pkocr-nano` folder. |
| `no C++ compiler was found` | Windows: run `python scripts/download_models.py`. macOS: run `xcode-select --install`. Linux: install `build-essential` (step 1). Or add `--no-helper`. |
| `NVIDIA card: False` although you have one | You have the processor-only PyTorch. Run `pip uninstall torch`, then the NVIDIA command in the PyTorch step. Update the NVIDIA driver. In WSL, check that `nvidia-smi` works; if not, run `wsl --update` in PowerShell. |
| `python` not found on Windows | Reinstall Python with **Add python.exe to PATH** ticked, then open a new PowerShell window. |
| The download stops or says it is damaged | Run `python scripts/download_models.py` again. |
| A page reads very badly | Try `--type` with the right kind of page. Straight, well-lit photos read best. Newspaper front pages, white text on black and text around pictures read poorly. |
| `Address already in use` from `try_pages.py` | It is already running in another window. Or use another port: `python scripts/try_pages.py --port 8766`. |
| Out of memory on the graphics card | Close other programs that use it, or read on the processor (Linux and macOS: `CUDA_VISIBLE_DEVICES= python scripts/read_pages.py my_pages`; Windows: `$env:CUDA_VISIBLE_DEVICES=""` first). |
