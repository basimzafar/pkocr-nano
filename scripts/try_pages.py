"""A page in the browser to try the model: upload a page, read it, check the text, report problems.

    python scripts/try_pages.py            then open http://localhost:8765

Drop a photo or scan of a page on it (or paste one with Ctrl+V). Each line is shown with its picture and the
text the model read; doubtful words are marked like on the proofreading pages. Fix a wrong line by typing in
it, or just click its ✗ to flag it. "Save for Claude" keeps the page, its lines and your notes in
data/checks/ and copies a short report to paste in the chat.

Nothing is kept unless you press "Save for Claude". Pages saved there are for checking only: never train on them.
Stop it with Ctrl+C.
"""

import argparse
import base64
import json
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from read_pages import NO_TEXT, TYPES, local, read_page, shown, to_text  # noqa: E402
from pkocr.recognizer import Recognizer  # noqa: E402
from pkocr.wordmarks import CHECK, PROBABLY_WRONG  # noqa: E402

HELPER = ROOT / "data/language/v1.bin"
DEFAULT_MODEL = "crnn_v2_ft_hand6_001"
CHECKS = ROOT / "data/checks"
KEEP = 20  # pages kept in memory so "Save for Claude" needs no second upload

readers: dict[tuple[str, bool], Recognizer] = {}
recent: dict[str, dict] = {}
lock = threading.Lock()  # one page at a time on the graphics card


def models() -> list[str]:
    runs = [p.parent for p in (ROOT / "runs").glob("*/best.pt")]
    names = [p.name for p in sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)]
    return sorted(names, key=lambda n: n != DEFAULT_MODEL)


def reader(model: str, helper: bool) -> Recognizer:
    if model not in models():
        raise ValueError(f"no such model: {model}")
    key = (model, helper and HELPER.exists())
    if key not in readers:
        log(f"loading {model}{' with the language helper' if key[1] else ''}...")
        readers[key] = Recognizer(ROOT / "runs" / model / "best.pt", helper=HELPER if key[1] else None)
    return readers[key]


def jpeg(img: np.ndarray, height: int = 64) -> str:
    h = min(height, img.shape[0])
    small = cv2.resize(img, (max(1, round(img.shape[1] * h / img.shape[0])), h), interpolation=cv2.INTER_AREA)
    return base64.b64encode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])[1]).decode()


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def read(data: bytes, name: str, model: str, kind: str, helper: bool, language: str = "auto") -> dict:
    page = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if page is None:
        raise ValueError("This is not a picture the reader can open. Save PDF or HEIC pages as JPG or PNG first.")
    if kind not in ("auto", *TYPES):
        raise ValueError(f"unknown page kind: {kind}")
    if language not in ("auto", "urdu", "arabic"):
        raise ValueError(f"unknown language: {language}")
    t0 = time.time()
    with lock:
        rec = reader(model, helper)
        rec.language = None if language == "auto" else language
        log(f"reading {name} ({page.shape[1]}x{page.shape[0]}, {kind}, language {language})...")
        found, blocks = read_page(rec, page, kind)
    lines = []
    for b, block in enumerate(blocks):
        for text, conf, strip, box, words in block:
            lines.append({
                "n": len(lines) + 1, "block": b, "text": text, "conf": round(float(conf), 3),
                "box": [int(v) for v in box], "left_out": bool(conf < NO_TEXT or not text.strip()),
                "words": [{"text": w.text, "chance": round(float(w.chance), 3), "other": w.other} for w in words],
                "strip": jpeg(strip),
            })
    chances = [w["chance"] for x in lines if not x["left_out"] for w in x["words"] if any(c.isalnum() for c in w["text"])]
    key = uuid.uuid4().hex[:12]
    recent[key] = {"name": name, "data": data, "page": page, "blocks": blocks, "model": model, "kind": found,
                   "helper": bool(rec.helper), "lines": lines}
    while len(recent) > KEEP:
        recent.pop(next(iter(recent)))
    took = time.time() - t0
    kept = sum(not x["left_out"] for x in lines)
    log(f"  {found}: {kept} lines in {took:.1f}s")
    return {"id": key, "kind": found, "model": model, "helper": bool(rec.helper), "seconds": round(took, 1),
            "width": page.shape[1], "height": page.shape[0], "lines": lines, "text": to_text(blocks),
            "words": len(chances), "bad": sum(c < PROBABLY_WRONG for c in chances),
            "look": sum(PROBABLY_WRONG <= c < CHECK for c in chances)}


def save(report: dict) -> dict:
    got = recent.get(str(report.get("id")))
    if got is None:
        raise ValueError("This page is no longer in memory: read it again, then save.")
    stem = re.sub(r"[^\w.-]+", "_", Path(got["name"]).stem, flags=re.UNICODE)[:60] or "page"
    folder = CHECKS / f"{time.strftime('%Y%m%d_%H%M%S')}_{stem}"
    (folder / "lines").mkdir(parents=True)
    ext = Path(got["name"]).suffix.lower()
    if ext in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
        (folder / f"page{ext}").write_bytes(got["data"])  # as uploaded
    else:
        cv2.imwrite(str(folder / "page.png"), got["page"])
    strips = [s for block in got["blocks"] for _, _, s, _, _ in block]
    fixes = {int(k): str(v) for k, v in (report.get("fixed") or {}).items()}
    flags = {int(k) for k in report.get("flagged") or []}
    note = str(report.get("note") or "").strip()
    rows = []
    for line, strip in zip(got["lines"], strips):
        n = line["n"]
        cv2.imwrite(str(folder / "lines" / f"{n:03d}.png"), strip)
        rows.append({"line": n, "read": line["text"], "correct": fixes.get(n), "flagged": n in flags,
                     "confidence": line["conf"], "left_out": line["left_out"], "box": line["box"],
                     "words": [{k: w[k] for k in ("text", "chance", "other")} for w in line["words"]]})
    info = {"page": got["name"], "model": got["model"], "kind": got["kind"], "language_helper": got["helper"],
            "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "note": note, "lines": rows}
    (folder / "report.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    (folder / "text.txt").write_text(to_text(got["blocks"]), encoding="utf-8")
    where = shown(folder)
    out = [f"Page check: {got['name']} (model {got['model']}, {got['kind']}, "
           f"{'with' if got['helper'] else 'without'} the language helper)", f"Saved in {where}"]
    for r in rows:
        if r["correct"] is not None:
            out.append(f"line {r['line']}: read: {r['read']}\n         correct: {r['correct']}")
        elif r["flagged"]:
            out.append(f"line {r['line']}: wrong: {r['read']}")
    if len(out) == 2:
        out.append("No lines fixed or flagged.")
    if note:
        out.append(f"Note: {note}")
    log(f"saved {got['name']} to {where}")
    return {"folder": where, "report": "\n".join(out)}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # quiet: our own messages say what happens
        pass

    def send(self, body: bytes, kind: str = "application/json", code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def answer(self, obj, code: int = 200) -> None:
        self.send(json.dumps(obj, ensure_ascii=False).encode(), code=code)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            self.send(PAGE.encode(), "text/html; charset=utf-8")
        elif path == "/info":
            self.answer({"models": models(), "default": DEFAULT_MODEL, "helper": HELPER.exists(), "kinds": ["auto", *TYPES]})
        else:
            self.send(b"not found", "text/plain", 404)

    def do_POST(self):
        url = urlparse(self.path)
        size = int(self.headers.get("Content-Length") or 0)
        if size > 80 * 1024 * 1024:
            return self.answer({"error": "The picture is over 80 MB."}, 400)
        body = self.rfile.read(size)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/read":
                self.answer(read(body, q.get("name", "page"), q.get("model", DEFAULT_MODEL), q.get("kind", "auto"),
                                 q.get("helper", "1") == "1", q.get("language", "auto")))
            elif url.path == "/save":
                self.answer(save(json.loads(body)))
            else:
                self.send(b"not found", "text/plain", 404)
        except ValueError as e:
            self.answer({"error": str(e)}, 400)
        except Exception as e:  # shown in the page as well as here
            log(f"error: {e!r}")
            self.answer({"error": f"Something went wrong: {e}"}, 500)


PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8"><title>PKoCR: try a page</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box} body{font:15px/1.45 system-ui,sans-serif;margin:0;background:#f4f4f2;color:#1b1b1b}
header{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;padding:10px 18px;background:#fff;border-bottom:1px solid #ddd;position:sticky;top:0;z-index:5}
header h1{font-size:17px;margin:0 8px 0 0} label{white-space:nowrap} select,button{font:inherit;padding:5px 10px;border:1px solid #bbb;border-radius:6px;background:#fff}
button{cursor:pointer} button.main{background:#1d5fbf;border-color:#1d5fbf;color:#fff} button:disabled{opacity:.5;cursor:default}
#drop{margin:18px;padding:34px;border:2px dashed #aaa;border-radius:12px;text-align:center;background:#fff;cursor:pointer}
#drop.over{border-color:#1d5fbf;background:#eef4ff} #status{margin:0 18px;color:#555;min-height:1.4em}
#status.err{color:#b00020} main{display:none;grid-template-columns:minmax(260px,38%) 1fr;gap:16px;padding:0 18px 40px}
#pagebox{position:sticky;top:64px;align-self:start;max-height:calc(100vh - 80px);overflow:auto;background:#fff;border:1px solid #ddd;border-radius:8px}
#pagewrap{position:relative} #pagewrap img{display:block;width:100%}
.box{position:absolute;border:1px solid rgba(29,95,191,.35);cursor:pointer} .box.sel{border:2px solid #1d5fbf;background:rgba(29,95,191,.12)}
.box.fixed{border-color:#1a8a3a;background:rgba(26,138,58,.12)} .box.flag{border-color:#c62828;background:rgba(198,40,40,.14)}
#summary{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px 14px;margin-bottom:10px}
.tabs button{margin-right:4px} .tabs button.on{background:#222;color:#fff;border-color:#222}
.line{display:grid;grid-template-columns:auto 1fr;gap:4px 10px;background:#fff;border:1px solid #ddd;border-right:6px solid #ccc;border-radius:8px;padding:8px 10px;margin:8px 0}
.line.sel{outline:2px solid #1d5fbf} .line.fixed{border-right-color:#1a8a3a} .line.flag{border-right-color:#c62828} .line.out{opacity:.5}
.line img{grid-column:1/3;max-width:100%;justify-self:end;cursor:pointer}
.n{font-size:12px;color:#777;display:flex;flex-direction:column;gap:6px;align-items:center}
.n button{padding:1px 8px;font-size:13px} .n button.on{background:#c62828;border-color:#c62828;color:#fff}
.t{font:23px/2.1 "Jameel Noori Nastaleeq","Noto Nastaliq Urdu","Urdu Typesetting",serif;margin:0;text-align:right;padding:2px 8px;border-radius:6px;outline:1px solid transparent}
.t:focus{outline:1px solid #1d5fbf;background:#fbfdff} .t:empty::before{content:"(nothing read)";color:#999;font:14px system-ui}
mark{color:inherit;border-radius:4px;padding:0 3px} mark.look{background:#fff1a8} mark.bad{background:#ffb27a}
.small{font-size:13px;color:#666} .undo{font-size:12px;padding:0 6px}
#text{white-space:pre-wrap;background:#fff;border:1px solid #ddd;border-radius:8px;padding:14px;font:22px/2 "Jameel Noori Nastaleeq","Noto Nastaliq Urdu","Urdu Typesetting",serif}
textarea{width:100%;font:inherit;padding:8px;border:1px solid #bbb;border-radius:6px} #report{display:none;white-space:pre-wrap;background:#fff;border:1px solid #1a8a3a;border-radius:8px;padding:10px;margin-top:8px;font:13px/1.5 ui-monospace,monospace}
</style>
<header><h1>PKoCR: try a page</h1>
<label>Model <select id="model"></select></label>
<label>Page <select id="kind"><option value="auto">find out</option><option value="book">book</option><option value="newspaper">newspaper</option><option value="handwriting">handwriting</option></select></label>
<label>Language <select id="language"><option value="auto">Urdu / Arabic, line by line</option><option value="urdu">Urdu</option><option value="arabic">Arabic</option></select></label>
<label><input type="checkbox" id="helper" checked> language helper</label>
<button id="pick">Choose a page…</button><button id="again" disabled>Read again</button>
<input type="file" id="file" accept="image/*" hidden></header>
<div id="drop">Drop a photo or scan of a page here, click to choose one, or paste one with Ctrl+V.<br><span class="small">JPG, PNG, WEBP, BMP or TIFF. One page at a time.</span></div>
<div id="status"></div>
<main id="out"><div id="pagebox"><div id="pagewrap"><img id="pageimg" alt=""></div></div>
<div><div id="summary"></div>
<div class="tabs"><button id="tlines" class="on">Lines</button><button id="ttext">Plain text</button> <button id="copytext">Copy the text</button></div>
<div id="lines"></div><div id="text" dir="rtl" style="display:none"></div>
<div id="summary2" style="background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px 14px;margin-top:14px">
<b>Anything else wrong?</b> <span class="small">(optional: lines missing, wrong order, a column skipped…)</span>
<textarea id="note" rows="2"></textarea>
<p style="margin:8px 0 0"><button class="main" id="save">Save for Claude</button> <span class="small" id="counts"></span></p>
<p id="saved" style="margin:6px 0 0;font-weight:600"></p>
<div id="report"><button id="copyreport" style="float:right;font:13px system-ui">Copy the report</button><div id="reporttext"></div></div></div></div></main>
<script>
const $ = s => document.querySelector(s);
let file = null, res = null, fixed = {}, flagged = new Set();
const esc = s => s.replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const status = (m, err) => { $("#status").textContent = m; $("#status").className = err ? "err" : ""; };

fetch("/info").then(r => r.json()).then(i => {
  $("#model").innerHTML = i.models.map(m => `<option${m == i.default ? " selected" : ""}>${m}</option>`).join("");
  if (!i.helper) { $("#helper").checked = false; $("#helper").disabled = true; }
});
$("#pick").onclick = $("#drop").onclick = () => $("#file").click();
$("#file").onchange = e => e.target.files[0] && start(e.target.files[0]);
$("#again").onclick = () => file && start(file);
const drop = $("#drop");
["dragenter","dragover"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave","drop"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => e.dataTransfer.files[0] && start(e.dataTransfer.files[0]));
document.addEventListener("dragover", e => e.preventDefault());
document.addEventListener("drop", e => { e.preventDefault(); e.dataTransfer.files[0] && start(e.dataTransfer.files[0]); });
document.addEventListener("paste", e => {
  if (document.activeElement && document.activeElement.isContentEditable) return;
  const f = [...e.clipboardData.files].find(f => f.type.startsWith("image/"));
  if (f) start(new File([f], f.name && f.name != "image.png" ? f.name : "pasted_page.png", {type: f.type}));
});

async function start(f) {
  file = f; $("#again").disabled = false; fixed = {}; flagged = new Set(); $("#report").style.display = "none"; $("#note").value = ""; $("#saved").textContent = "";
  const t0 = Date.now();
  const tick = setInterval(() => status(`Reading ${f.name}… ${Math.round((Date.now() - t0) / 1000)} s (the first page also loads the model)`), 500);
  status(`Reading ${f.name}…`);
  try {
    const q = new URLSearchParams({name: f.name || "page", model: $("#model").value, kind: $("#kind").value, language: $("#language").value, helper: $("#helper").checked ? 1 : 0});
    const r = await fetch("/read?" + q, {method: "POST", body: f});
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    res = j; show(f);
    status(`Read in ${j.seconds} s.`);
  } catch (e) { status(e.message || String(e), true); }
  finally { clearInterval(tick); }
}

function marked(line) {
  if (!line.words.length) return esc(line.text);
  return line.words.map(w => {
    const t = esc(w.text);
    if (w.chance >= 0.9 || !/[\p{L}\p{N}]/u.test(w.text)) return t;
    const hint = w.other ? ` title="or: ${esc(w.other)}"` : "";
    return `<mark class="${w.chance < 0.5 ? "bad" : "look"}"${hint}>${t}</mark>`;
  }).join(" ");
}

function show(f) {
  $("#out").style.display = "grid"; $("#drop").style.padding = "12px";
  $("#pageimg").src = URL.createObjectURL(f);
  const kept = res.lines.filter(l => !l.left_out).length;
  $("#summary").innerHTML = `<b>${esc(res.kind)}</b> page, ${kept} lines, ${res.words} words · model ${esc(res.model)} · ${res.helper ? "with" : "without"} the language helper<br>
    <span class="small"><mark class="bad">Orange</mark> probably wrong (${res.bad}) · <mark class="look">Yellow</mark> worth a check (${res.look}) · point at a marked word for the next best reading.
    Type in a line to correct it, or click ✗ to flag it as wrong without typing. Click a line or a box to find it on the page.</span>`;
  const W = res.width, H = res.height;
  $("#pagewrap").querySelectorAll(".box").forEach(b => b.remove());
  for (const l of res.lines) {
    const [a, b, c, d] = l.box, el = document.createElement("div");
    el.className = "box"; el.id = "box" + l.n; el.title = "line " + l.n;
    Object.assign(el.style, {left: 100 * a / W + "%", top: 100 * b / H + "%", width: 100 * (c - a) / W + "%", height: 100 * (d - b) / H + "%"});
    el.onclick = () => pick(l.n, true);
    $("#pagewrap").appendChild(el);
  }
  $("#lines").innerHTML = res.lines.map(l => `<div class="line${l.left_out ? " out" : ""}" id="line${l.n}">
     <img src="data:image/jpeg;base64,${l.strip}" alt="">
     <div class="n">${l.n}<button title="flag this line as wrong">✗</button></div>
     <div><p class="t" dir="rtl" contenteditable="plaintext-only" spellcheck="false">${marked(l)}</p>
     ${l.left_out ? '<span class="small">left out of the text (looks like a picture or a stain)</span>' : ""}</div></div>`).join("");
  for (const l of res.lines) {
    const row = $("#line" + l.n), t = row.querySelector(".t");
    row.querySelector("img").onclick = () => pick(l.n, false);
    t.onfocus = () => pick(l.n, false);
    t.oninput = () => { const v = t.innerText.replace(/\s+/g, " ").trim();
      if (v != l.text.trim()) fixed[l.n] = v; else delete fixed[l.n]; mark(l.n); };
    row.querySelector("button").onclick = () => { flagged.has(l.n) ? flagged.delete(l.n) : flagged.add(l.n); mark(l.n); };
  }
  $("#text").textContent = res.text; counts();
}

function mark(n) {
  const on = n in fixed, fl = flagged.has(n) && !on;
  $("#line" + n).classList.toggle("fixed", on); $("#line" + n).classList.toggle("flag", fl);
  $("#box" + n).classList.toggle("fixed", on); $("#box" + n).classList.toggle("flag", fl);
  $("#line" + n).querySelector("button").classList.toggle("on", flagged.has(n));
  counts();
}
function counts() {
  const f = Object.keys(fixed).length, g = [...flagged].filter(n => !(n in fixed)).length;
  $("#counts").textContent = `${f} line${f == 1 ? "" : "s"} corrected, ${g} flagged`;
}
function pick(n, scroll) {
  document.querySelectorAll(".sel").forEach(e => e.classList.remove("sel"));
  $("#line" + n).classList.add("sel"); $("#box" + n).classList.add("sel");
  if (scroll) $("#line" + n).scrollIntoView({block: "center", behavior: "smooth"});
  else { const b = $("#box" + n), p = $("#pagebox"); p.scrollTo({top: b.offsetTop - p.clientHeight / 2, behavior: "smooth"}); }
}
$("#tlines").onclick = () => { $("#lines").style.display = ""; $("#text").style.display = "none"; $("#tlines").className = "on"; $("#ttext").className = ""; };
$("#ttext").onclick = () => { $("#lines").style.display = "none"; $("#text").style.display = ""; $("#ttext").className = "on"; $("#tlines").className = ""; };
let report = "";
$("#copytext").onclick = () => copy(res.text, "The text is copied.", "#status");
$("#copyreport").onclick = () => copy(report, "The report is copied: paste it in the chat with Claude.", "#saved");
async function copy(s, done, where) {
  const say = (m, err) => { $(where).textContent = m; $(where).style.color = err ? "#b00020" : "#1a6a30"; };
  try { await navigator.clipboard.writeText(s); return say(done); } catch {}
  const box = document.createElement("textarea");  // the older way, for browsers that refuse the one above
  box.value = s; box.style.position = "fixed"; box.style.opacity = "0"; document.body.appendChild(box); box.select();
  let ok = false; try { ok = document.execCommand("copy"); } catch {}
  box.remove();
  ok ? say(done) : say("Could not copy by itself: select the text and copy it with Ctrl+C.", true);
}
$("#save").onclick = async () => {
  if (!res) return;
  $("#save").disabled = true; $("#saved").textContent = "saving…"; $("#saved").style.color = "";
  try {
    const r = await fetch("/save", {method: "POST", body: JSON.stringify({id: res.id, fixed, flagged: [...flagged], note: $("#note").value})});
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    report = j.report;
    $("#reporttext").textContent = report; $("#report").style.display = "block";
    await copy(report, "Saved, and the report is copied: paste it in the chat with Claude.", "#saved");
  } catch (e) { $("#saved").textContent = e.message || String(e); $("#saved").style.color = "#b00020"; }
  finally { $("#save").disabled = false; }
};
</script></html>"""


def main() -> None:
    for stream in (sys.stdout, sys.stderr):  # Urdu text on any console, also on Windows
        stream.reconfigure(encoding="utf-8", errors="replace")
    global CHECKS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--save-to", default=str(CHECKS), help='folder for "Save for Claude" (E:/... works)')
    args = ap.parse_args()
    CHECKS = local(args.save_to)
    cv2.setNumThreads(0)
    if not models():
        sys.exit(f"No trained models in {ROOT / 'runs'}")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    reader(models()[0], True)
    log(f'"Save for Claude" keeps pages in {shown(CHECKS)}')
    log(f"Ready. Open http://localhost:{args.port} in your browser. Stop with Ctrl+C.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("stopped")


if __name__ == "__main__":
    main()
