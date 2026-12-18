"""The PUCIT-OHUL labels are read from Excel without a spreadsheet library."""

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from train_handwriting_real import xlsx_rows  # noqa: E402

NS = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'


def test_reads_shared_and_inline_strings(tmp_path):
    path = tmp_path / "labels.xlsx"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", f'<sst {NS}><si><t>Num</t></si><si><t>Caption</t></si>'
                                           f'<si><r><t>وہ گھر</t></r><r><t> گیا</t></r></si></sst>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet {NS}><sheetData>'
                   '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
                   '<row r="2"><c r="A2" t="inlineStr"><is><t>1-1</t></is></c><c r="B2" t="s"><v>2</v></c></row>'
                   '<row r="3"><c r="A3"><v>7</v></c></row>'
                   '</sheetData></worksheet>')
    rows = list(xlsx_rows(path))
    assert rows == [{"A": "Num", "B": "Caption"}, {"A": "1-1", "B": "وہ گھر گیا"}, {"A": "7"}]
