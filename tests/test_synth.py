"""Synthetic generator tests. Render tests need Pango + the fonts (scripts/download_fonts.py)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from pkocr.charset import load_charset
from pkocr.synth.augment import augment
from pkocr.synth.text import Corpus, TextSampler, random_number

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs" / "synth_v1.yaml").read_text(encoding="utf-8"))
URDU_SENTENCES = [
    "".join(chr(c) for c in (0x067E, 0x0627, 0x06A9, 0x0633, 0x062A, 0x0627, 0x0646)) + " "
    + "".join(chr(c) for c in (0x0627, 0x06CC, 0x06A9)) + " "
    + "".join(chr(c) for c in (0x0645, 0x0644, 0x06A9)) + " "
    + "".join(chr(c) for c in (0x06C1, 0x06D2)) + chr(0x06D4),
]
ENGLISH_SENTENCES = ["The budget will be presented on Friday.", "Prices rose sharply this year."]


def is_arabic(c: str) -> bool:
    return 0x0600 <= ord(c) <= 0x06FF


@pytest.fixture
def sampler(tmp_path):
    (tmp_path / "ur.txt").write_text("\n".join(URDU_SENTENCES * 3) + "\n", encoding="utf-8")
    (tmp_path / "en.txt").write_text("\n".join(ENGLISH_SENTENCES) + "\n", encoding="utf-8")
    return TextSampler(CFG["text"], Corpus(tmp_path / "ur.txt"), Corpus(tmp_path / "en.txt"), set(load_charset()))


def test_corpus_sentences(tmp_path):
    (tmp_path / "c.txt").write_text("one two\n\nthree four five\n", encoding="utf-8")
    c = Corpus(tmp_path / "c.txt")
    rng = np.random.default_rng(0)
    assert len(c) == 2
    assert {c.sentence(rng) for _ in range(50)} == {"one two", "three four five"}


def test_sampler_scripts_and_charset(sampler):
    rng = np.random.default_rng(1)
    charset = set(load_charset())
    seen = set()
    for _ in range(300):
        script, text = sampler.sample(rng)
        seen.add(script)
        assert text and all(c in charset for c in text)
        has_ar, has_la = any(is_arabic(c) for c in text), any(c.isascii() and c.isalpha() for c in text)
        if script == "english":
            assert not has_ar
        elif script == "mixed":
            assert has_ar and (has_la or any(c.isdigit() and c.isascii() for c in text))
        assert len(text) <= CFG["text"]["max_chars"] + 20  # a single long word may exceed max_chars
    assert seen == {"urdu", "english", "mixed"}


def test_sampler_is_deterministic(sampler):
    a = [sampler.sample(np.random.default_rng([5, i])) for i in range(20)]
    b = [sampler.sample(np.random.default_rng([5, i])) for i in range(20)]
    assert a == b


def test_random_number_urdu_digits():
    rng = np.random.default_rng(0)
    for _ in range(100):
        s = random_number(rng, urdu_digits=True)
        assert not any(c in "0123456789" for c in s)


def test_augment_output():
    rng = np.random.default_rng(0)
    ink = np.zeros((40, 200), np.float32)
    ink[15:25, 20:180] = 1.0
    for _ in range(30):
        img = augment(ink, rng, CFG["augment"])
        assert img.dtype == np.uint8 and img.ndim == 2 and min(img.shape) > 10


# --- rendering (needs Pango and fonts) -------------------------------------------------

def _pango_ready():
    try:
        import gi  # noqa: F401
        gi.require_version("PangoCairo", "1.0")
    except (ImportError, ValueError):
        return False
    return any((ROOT / "data" / "fonts").glob("*.ttf"))


needs_pango = pytest.mark.skipif(not _pango_ready(), reason="Pango or fonts not installed (scripts/download_fonts.py)")


@pytest.fixture(scope="module")
def fonts():
    from pkocr.synth.render import setup_fonts
    setup_fonts(ROOT / "data" / "fonts")


@needs_pango
def test_render_urdu_and_unknown_glyph(fonts):
    from pkocr.synth.render import RenderError, Style, render_line
    ink = render_line(URDU_SENTENCES[0], Style("Noto Nastaliq Urdu", 40))
    assert ink.shape[0] > 30 and ink.shape[1] > 100 and ink.max() > 0.9
    with pytest.raises(RenderError):
        render_line(chr(0x4E2D), Style("Noto Nastaliq Urdu", 40))  # CJK: no font has it


@needs_pango
def test_skip_chars_avoids_font(fonts, tmp_path):
    from pkocr.synth.generate import make_sample
    yeh_barree_hamza = chr(0x06D3)
    (tmp_path / "ur.txt").write_text(URDU_SENTENCES[0] + " " + yeh_barree_hamza + "\n", encoding="utf-8")
    (tmp_path / "en.txt").write_text("\n".join(ENGLISH_SENTENCES) + "\n", encoding="utf-8")
    cfg = yaml.safe_load(yaml.safe_dump(CFG))
    cfg["text"]["script_mix"] = {"urdu": 1.0}
    cfg["text"]["min_words"] = cfg["text"]["max_words"] = 5  # always includes the last word
    cfg["fonts"]["urdu"] = [{"family": "Gulzar", "weights": [400], "p": 0.5, "skip_chars": yeh_barree_hamza},
                            {"family": "Noto Nastaliq Urdu", "weights": [400], "p": 0.5}]
    s = TextSampler(cfg["text"], Corpus(tmp_path / "ur.txt"), Corpus(tmp_path / "en.txt"), set(load_charset()))
    fonts_used = {make_sample(i, cfg, s).font for i in range(30)}
    assert fonts_used and not any(f.startswith("Gulzar") for f in fonts_used)


@needs_pango
def test_make_sample_deterministic(fonts, sampler):
    from pkocr.synth.generate import check_fonts, make_sample
    check_fonts(CFG)
    a, b = make_sample(42, CFG, sampler), make_sample(42, CFG, sampler)
    assert a.text == b.text and np.array_equal(a.image, b.image)
    assert a.image.shape[0] == CFG["output"]["height"]
