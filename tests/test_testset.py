import pytest
from PIL import Image

from pkocr.testset import load_testset

HEADER = "image\tscript\tsource\ttext\n"


def make(tmp_path, body, images=("lines/a.png",)):
    for name in images:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (10, 10), 255).save(p)
    (tmp_path / "labels.tsv").write_text(HEADER + body, encoding="utf-8")
    return tmp_path


def test_loads_valid_file(tmp_path):
    root = make(tmp_path, "lines/a.png\tmixed\tnewspaper\tمیں نے iPhone 15 خریدا\n\n")
    [line] = load_testset(root)
    assert line.script == "mixed" and line.source == "newspaper"
    assert line.text == "میں نے iPhone 15 خریدا"


@pytest.mark.parametrize("body, message", [
    ("lines/a.png\turdu\tbook\n", "4 tab-separated"),
    ("lines/a.png\tpashto\tbook\tx\n", "script must be"),
    ("lines/a.png\turdu\tmagazine\tx\n", "source must be"),
    ("lines/missing.png\turdu\tbook\tx\n", "image not found"),
])
def test_rejects_bad_rows(tmp_path, body, message):
    root = make(tmp_path, body)
    with pytest.raises(ValueError, match=message):
        load_testset(root)


def test_rejects_bad_header(tmp_path):
    (tmp_path / "labels.tsv").write_text("file\ttext\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        load_testset(tmp_path)
