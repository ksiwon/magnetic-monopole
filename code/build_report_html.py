"""Render docs/REPORT_ko.md to a self-contained page: docs/site/index.html + docs/site/figures/*.png.

Math ($...$, $$...$$) is converted to MathML offline with latex2mathml, so the page needs no
script.  Figures mentioned as `figures/NAME.png` are inserted after the block that first
mentions them.  Run: python code/build_report_html.py
"""
import html
import re
import shutil
from pathlib import Path

import latex2mathml.converter as l2m
import markdown

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "REPORT_ko.md"
OUT = ROOT / "docs" / "site"
(OUT / "figures").mkdir(parents=True, exist_ok=True)

text = SRC.read_text(encoding="utf-8")
store, fails = [], []

# macros latex2mathml does not know -> close equivalents
SUBS = [(r"\tfrac", r"\frac"), (r"\dfrac", r"\frac"), (r"\lesssim", r"\lesssim "), (r"\gtrsim", r"\gtrsim "),
        (r"\Big\langle", r"\left\langle"), (r"\Big\rangle", r"\right\rangle"), (r"\,", r"\,"),
        (r"\mathfrak B", r"\mathfrak{B}"), (r"\boxed", r"")]


def to_mathml(tex, display):
    t = tex
    for a, b in SUBS:
        t = t.replace(a, b)
    try:
        return l2m.convert(t, display="block" if display else "inline")
    except Exception as ex:  # keep the source visible rather than lose it
        fails.append((tex[:60], str(ex)[:60]))
        return "<code>%s</code>" % html.escape(tex)


def stash(m, display):
    store.append(to_mathml(m.group(1).strip(), display))
    tag = "div" if display else "span"
    return "<%s class=\"math\">@@MATH%d@@</%s>" % (tag, len(store) - 1, tag)


text = re.sub(r"\$\$(.+?)\$\$", lambda m: "\n\n" + stash(m, True) + "\n\n", text, flags=re.S)
text = re.sub(r"(?<![\\$])\$([^$\n]+?)\$", lambda m: stash(m, False), text)

body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
body = re.sub(r"@@MATH(\d+)@@", lambda m: store[int(m.group(1))], body)

# evidence tags -> chips
for tag, cls in [("계산", "calc"), ("문헌", "lit"), ("추론", "inf"), ("미확인", "unv")]:
    body = re.sub(r"<code>\[%s([^\]<]*)\]</code>" % tag, r'<span class="tag %s">%s\1</span>' % (cls, tag), body)

# wrap tables for horizontal scrolling
body = body.replace("<table>", '<div class="tablewrap"><table>').replace("</table>", "</table></div>")

# insert each figure once, after the block that first mentions it
CAPTIONS = {
    "02_threshold.png": "궤도 상태별 임계장과 해리 확률",
    "03b_dissociation.png": "자기장을 올리는 속도에 따른 해리율: 수치 계산과 단열 이론",
    "03c_stark_dynamics.png": "문턱 아래 동역학: 급격 인가, Stark 세차, 코어 근접, 복사 증폭",
    "03d_radiative_collapse.png": "복사 반작용을 넣은 직접 적분과 영년 모형",
    "04_wkb.png": "터널링 장벽 작용",
    "18_searches.png": "느린 궤적의 시간 직선성과 태양 내부 소실에 따른 조건부 한계",
}
used = set()
for name, cap in CAPTIONS.items():
    src = ROOT / "figures" / name
    if not src.exists():
        continue
    fig = '<figure><img src="figures/%s" alt="%s" loading="lazy"><figcaption>%s</figcaption></figure>' % (name, cap, cap)
    m = re.search(r"<code>figures/%s</code>" % re.escape(name), body)
    if m:
        shutil.copyfile(src, OUT / "figures" / name)
        end = min(x for x in (body.find("</p>", m.end()), body.find("</table></div>", m.end())) if x != -1)
        close = "</p>" if body.startswith("</p>", end) else "</table></div>"
        body = body[:end + len(close)] + fig + body[end + len(close):]
        used.add(name)
# table of contents from h2 headings
toc = []


def add_id(m):
    title = re.sub(r"<[^>]+>", "", m.group(1))
    num = re.match(r"(\d+)\.", title)
    hid = "sec-%s" % num.group(1) if num else "sec-x%d" % len(toc)
    toc.append((hid, title))
    return '<h2 id="%s">%s</h2>' % (hid, m.group(1))


body = re.sub(r"<h2>(.*?)</h2>", add_id, body)
toc_html = "".join('<li><a href="#%s">%s</a></li>' % (i, html.escape(t)) for i, t in toc)

CSS = """
:root{
  /* layout: one reading column with a sticky section list beside it on wide screens */
  --paper:#f4f6f8; --surface:#ffffff; --ink:#18222d; --muted:#5a6876; --rule:#d5dce3;
  --accent:#0f5e7a; --accent-soft:#e2eff4; --warn:#9a4a12;
  --calc:#1d6b4f; --lit:#2b4f9e; --inf:#8a5a00; --unv:#9a2f2f;
  --display:"Noto Serif KR","Nanum Myeongjo",serif; --body:"IBM Plex Sans KR","Noto Sans KR","Malgun Gothic",sans-serif;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    --paper:#10161c; --surface:#172029; --ink:#e3e9ef; --muted:#9aa8b5; --rule:#2c3944;
    --accent:#6cc0dc; --accent-soft:#17303a; --warn:#e0a064;
    --calc:#69c7a2; --lit:#8fb0f2; --inf:#e0b860; --unv:#ee8f8f; color-scheme:dark;
  }
}
:root[data-theme="dark"]{
  --paper:#10161c; --surface:#172029; --ink:#e3e9ef; --muted:#9aa8b5; --rule:#2c3944;
  --accent:#6cc0dc; --accent-soft:#17303a; --warn:#e0a064;
  --calc:#69c7a2; --lit:#8fb0f2; --inf:#e0b860; --unv:#ee8f8f; color-scheme:dark;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
@media (prefers-reduced-motion: reduce){html{scroll-behavior:auto}}
body{margin:0;background:var(--paper);color:var(--ink);font-family:var(--body);font-size:16px;line-height:1.75}
.shell{display:grid;grid-template-columns:minmax(0,1fr);gap:32px;max-width:1180px;margin:0 auto;padding:32px 20px 80px}
@media (min-width:1000px){.shell{grid-template-columns:230px minmax(0,1fr)}}
nav{font-size:13.5px;line-height:1.5}
@media (min-width:1000px){nav{position:sticky;top:24px;align-self:start;max-height:calc(100vh - 48px);overflow:auto}}
nav p{margin:0 0 8px;color:var(--muted);font-weight:600;letter-spacing:.04em}
nav ol{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:6px}
nav a{color:var(--muted);text-decoration:none}
nav a:hover,nav a:focus-visible{color:var(--accent);text-decoration:underline}
main{background:var(--surface);border:1px solid var(--rule);border-radius:6px;padding:36px clamp(18px,4vw,56px);min-width:0}
main>*{max-width:46rem}
main>.tablewrap,main>figure,main>.math{max-width:100%}
h1,h2,h3{font-family:var(--display);text-wrap:balance;line-height:1.35}
h1{font-size:1.9rem;margin:0 0 20px}
h2{font-size:1.4rem;margin:56px 0 14px;padding-top:18px;border-top:2px solid var(--accent)}
h3{font-size:1.1rem;margin:32px 0 10px}
p,li{margin:0 0 12px}
ul,ol{padding-left:1.4em}
a{color:var(--accent)}
a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
hr{border:0;height:0;margin:0}
strong{font-weight:600}
code{font-family:"IBM Plex Mono",Consolas,monospace;font-size:.86em;background:var(--accent-soft);padding:1px 5px;border-radius:3px;overflow-wrap:anywhere}
pre{background:var(--accent-soft);padding:14px;border-radius:4px;overflow-x:auto}
pre code{background:none;padding:0}
blockquote{margin:18px 0;padding:10px 18px;border-left:4px solid var(--warn);background:var(--accent-soft)}
blockquote p{margin:0}
.tablewrap{overflow-x:auto;margin:16px 0 22px}
table{border-collapse:collapse;font-size:14.5px;line-height:1.55;font-variant-numeric:tabular-nums;min-width:100%}
th,td{border-bottom:1px solid var(--rule);padding:7px 10px;text-align:left;vertical-align:top}
th{border-bottom:2px solid var(--ink);font-weight:600;white-space:nowrap}
.math{overflow-x:auto;overflow-y:hidden}
div.math{margin:14px 0;padding:6px 0}
math{font-size:1.06em}
figure{margin:22px 0;padding:12px;background:#ffffff;border:1px solid var(--rule);border-radius:4px}
figure img{display:block;max-width:100%;height:auto;margin:0 auto}
figcaption{margin-top:8px;font-size:13.5px;color:#44525f;text-align:center}
.tag{display:inline-block;font-size:11.5px;font-weight:600;line-height:1.5;padding:0 7px;margin:0 2px;border:1px solid currentColor;border-radius:999px;white-space:nowrap;vertical-align:1px}
.tag.calc{color:var(--calc)}.tag.lit{color:var(--lit)}.tag.inf{color:var(--inf)}.tag.unv{color:var(--unv)}
"""

page = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>자기 전하 발견 경로 보고서</title>
<style>%s</style>
</head>
<body>
<div class="shell">
<nav aria-label="목차"><p>목차</p><ol>%s</ol></nav>
<main>
%s
</main>
</div>
</body>
</html>
""" % (CSS, toc_html, body)
(OUT / "index.html").write_text(page, encoding="utf-8")
print("wrote", OUT / "index.html", "(%d kB), %d formulas, %d conversion failures" % (len(page) // 1024, len(store), len(fails)))
for f in fails[:20]:
    print("  FAIL:", f)
