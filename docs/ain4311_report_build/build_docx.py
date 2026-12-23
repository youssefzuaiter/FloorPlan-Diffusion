"""Fill sections 1-4 (and the reference list) of the AIN 4311 report template.

    python build_docx.py <template_unpacked_dir> <figs_dir> <out_docx>
"""

import os
import re
import shutil
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from lxml import etree
from PIL import Image

import content as C
import content2 as C2
import content3 as C3
import plan_data as P

TPL, FIGS, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
UPDATE_PROMPT = False  # True asks Word to refresh the fields on opening
WORK = OUT.parent / "work_docx"

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
W = "{%s}" % NS["w"]
NSDECL = " ".join(f'xmlns:{k}="{v}"' for k, v in NS.items())
BULLET_NUM, DECIMAL_NUM, REF_NUM = 101, 102, 103  # numIds added to numbering.xml
RESTART_NUMS = []  # extra numIds so that each numbered list restarts at 1

# merge sections 5-13 into the content of sections 1-4
C.SEC.update(C2.SEC2)
C.SEC.update(C3.SEC3)
for _k in C3.ORDER3:
    C.SEC.setdefault(_k, [])
C.ORDER = C.ORDER + C3.ORDER3
assert set(C.SEC) == set(C.ORDER), set(C.SEC) ^ set(C.ORDER)


# ----------------------------------------------------------------------------------------------- text handling
class Registry:
    def __init__(self):
        self.cite = {}  # key -> number, in order of first use
        self.labels = {}  # label -> ("Table"|"Figure", number)
        self.counts = {"Table": 0, "Figure": 0, "Equation": 0}

    def use_cites(self, text):
        for m in re.finditer(r"\[#([A-Za-z0-9_,]+)\]", text):
            for key in m.group(1).split(","):
                if key not in C.REFS:
                    raise KeyError(f"unknown citation key {key}")
                self.cite.setdefault(key, len(self.cite) + 1)

    def add_label(self, kind, label):
        self.counts[kind] += 1
        self.labels[label] = (kind, self.counts[kind])


REG = Registry()


def iter_strings(block):
    kind, data = block
    if kind in ("p", "p0"):
        yield data
    elif kind in ("bullets", "numbered"):
        yield from data
    elif kind == "table":
        yield data["caption"]
        if data.get("note"):
            yield data["note"]
        yield from data["header"]
        for row in data["rows"]:
            for cell in row:
                yield cell if isinstance(cell, str) else cell[0]
    elif kind == "figure":
        yield data["caption"]
    elif kind in ("gantt", "riskmatrix", "gantt_image"):
        yield data["caption"]
    elif kind == "eq":
        yield data["text"]
    elif kind == "code":
        yield from data
    elif kind == "defs":
        for label, head, text in data:
            yield head + " " + text


def number_everything():
    for key in C.ORDER:
        for block in C.SEC[key]:
            kind, data = block
            if kind in ("table", "gantt", "riskmatrix", "gantt_image"):
                REG.add_label("Table", data["label"])
            elif kind == "figure":
                REG.add_label("Figure", data["label"])
            elif kind == "eq":
                REG.add_label("Equation", data["label"])
    for key in C.ORDER:
        for block in C.SEC[key]:
            for s in iter_strings(block):
                REG.use_cites(s)


def cite_text(keys):
    nums = sorted(REG.cite[k] for k in keys)
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i >= 2:
            out.append(f"[{nums[i]}]–[{nums[j]}]")
        else:
            out += [f"[{n}]" for n in nums[i:j + 1]]
        i = j + 1
    return ", ".join(out)


def resolve(text):
    text = re.sub(r"\[#([A-Za-z0-9_,]+)\]", lambda m: cite_text(m.group(1).split(",")), text)

    def ref(m):
        kind, n = REG.labels[m.group(1)]
        return f"Equation ({n})" if kind == "Equation" else f"{kind} {n}"
    text = re.sub(r"\{ref:([a-z_0-9]+)\}", ref, text)
    if "[#" in text or "{ref:" in text:
        raise ValueError("unresolved marker in: " + text[:80])
    return text


def runs(text, sz=None, bold=False, color=None):
    """Inline markup to runs: **bold** and __italic__."""
    text = resolve(text)
    out = []
    for part in re.split(r"(\*\*.+?\*\*|__.+?__|_\{.+?\}|\^\{.+?\})", text):
        if not part:
            continue
        b, i, va = bold, False, None
        if part.startswith("**") and part.endswith("**"):
            part, b = part[2:-2], True
        elif part.startswith("__") and part.endswith("__"):
            part, i = part[2:-2], True
        elif part.startswith("_{") and part.endswith("}"):
            part, va = part[2:-1], "subscript"
        elif part.startswith("^{") and part.endswith("}"):
            part, va = part[2:-1], "superscript"
        rpr = ""
        if b:
            rpr += "<w:b/><w:bCs/>"
        if i:
            rpr += "<w:i/><w:iCs/>"
        if color:
            rpr += f'<w:color w:val="{color}"/>'
        if sz:
            rpr += f'<w:sz w:val="{int(sz * 2)}"/><w:szCs w:val="{int(sz * 2)}"/>'
        if va:
            rpr += f'<w:vertAlign w:val="{va}"/>'
        rpr = f"<w:rPr>{rpr}</w:rPr>" if rpr else ""
        out.append(f'<w:r>{rpr}<w:t xml:space="preserve">{escape(part)}</w:t></w:r>')
    return "".join(out)


def ppr(style=None, keep_next=False, page_break=False, num=None, spacing=None, ind=None, jc=None, contextual=False, tabs=None, shade=None):
    x = ""
    if style:
        x += f'<w:pStyle w:val="{style}"/>'
    if keep_next:
        x += "<w:keepNext/>"
    if page_break:
        x += "<w:pageBreakBefore/>"
    if num:
        x += f'<w:numPr><w:ilvl w:val="0"/><w:numId w:val="{num}"/></w:numPr>'
    if shade:
        x += f'<w:shd w:val="clear" w:color="auto" w:fill="{shade}"/>'
    if tabs:
        x += f"<w:tabs>{tabs}</w:tabs>"
    if spacing:
        x += f"<w:spacing {spacing}/>"
    if ind:
        x += f"<w:ind {ind}/>"
    if contextual:
        x += "<w:contextualSpacing/>"
    if jc:
        x += f'<w:jc w:val="{jc}"/>'
    return f"<w:pPr>{x}</w:pPr>" if x else ""


SP_LIST = 'w:line="288" w:lineRule="auto"'
IND_LIST = 'w:left="720" w:hanging="360"'
SP_CELL = 'w:before="30" w:after="30" w:line="240" w:lineRule="auto"'
SP_AFTER = 'w:before="0" w:after="120" w:line="240" w:lineRule="auto"'
SP_CAPTION = 'w:before="120" w:after="120" w:line="240" w:lineRule="auto"'
SP_PIC = 'w:before="120" w:after="0" w:line="240" w:lineRule="auto"'
SP_REF = 'w:before="0" w:after="80" w:line="252" w:lineRule="auto"'
IND0 = 'w:firstLine="0"'
IND576 = 'w:firstLine="576"'


def para(text, first=False):
    return "<w:p>" + ppr(ind=IND0 if first else IND576) + runs(text) + "</w:p>"


def bullet(text):
    return "<w:p>" + ppr(style="ListParagraph", num=BULLET_NUM, spacing=SP_LIST, ind=IND_LIST, jc="both") + runs(text) + "</w:p>"


def numbered(text, num=DECIMAL_NUM):
    return "<w:p>" + ppr(style="ListParagraph", num=num, spacing=SP_LIST, ind=IND_LIST, jc="both") + runs(text) + "</w:p>"


def caption(kind, label, text, keep_next):
    n = REG.labels[label][1]
    field = (f'<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> SEQ {kind} \\* ARABIC </w:instrText></w:r>'
             f'<w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>{n}</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r>')
    head = ppr(style="Caption", keep_next=keep_next, spacing=SP_CAPTION, ind=IND0, jc="center")
    return ("<w:p>" + head + f'<w:r><w:t xml:space="preserve">{kind} </w:t></w:r>' + field
            + '<w:r><w:t xml:space="preserve">. </w:t></w:r>' + runs(resolve(text)) + "</w:p>")


# ----------------------------------------------------------------------------------------------- tables
def cell_xml(text, width, fs, fill=None, align="l", bold=False, span=None, color=None, keep=False):
    props = f'<w:tcW w:w="{width}" w:type="dxa"/>'
    if span:
        props += f'<w:gridSpan w:val="{span}"/>'
    if fill:
        props += f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>'
    props += '<w:vAlign w:val="center"/>'
    jc = {"l": "left", "c": "center", "r": "right"}[align]
    body = runs(text, sz=fs, bold=bold, color=color) if text else ""
    return "<w:tc><w:tcPr>" + props + "</w:tcPr><w:p>" + ppr(keep_next=keep, spacing=SP_CELL, ind=IND0, jc=jc) + body + "</w:p></w:tc>"


def table_xml(widths, header_cells, body_rows, fs, repeat_header=True, row_height=None):
    total = sum(widths)
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    tbl = (f'<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/>'
           f'<w:tblCellMar><w:left w:w="70" w:type="dxa"/><w:right w:w="70" w:type="dxa"/></w:tblCellMar>'
           f'<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid>')
    for hi, hrow in enumerate(header_cells):
        trpr = "<w:cantSplit/>" + ("<w:tblHeader/>" if repeat_header else "")
        tbl += f"<w:tr><w:trPr>{trpr}</w:trPr>{hrow}</w:tr>"
    for r in body_rows:
        height = f'<w:trHeight w:val="{row_height}" w:hRule="atLeast"/>' if row_height else ""
        tbl += f"<w:tr><w:trPr><w:cantSplit/>{height}</w:trPr>{r}</w:tr>"
    return tbl + "</w:tbl>"


def render_table(d):
    widths, fs = d["widths"], d["fs"]
    aligns = d["aligns"] or ["l"] * len(widths)
    assert sum(widths) <= 9638, (d["label"], sum(widths))
    keep_all = (len(d["rows"]) <= 12) if d.get("keep") is None else d["keep"]
    head = "".join(cell_xml(h, w, fs, fill=d["header_fill"], align="c" if a == "c" else "l", bold=True, keep=True) for h, w, a in zip(d["header"], widths, aligns))
    body = []
    for ri, row in enumerate(d["rows"]):
        assert len(row) == len(widths), (d["label"], row)
        cells = []
        keep = keep_all and ri < len(d["rows"]) - 1
        for ci, (cell, w, a) in enumerate(zip(row, widths, aligns)):
            text, opt = (cell if isinstance(cell, tuple) else (cell, {}))
            cells.append(cell_xml(text, w, fs, fill=opt.get("fill"), align=opt.get("align", a), bold=opt.get("bold", d["first_col_bold"] and ci == 0),
                                  color=opt.get("color"), keep=keep))
        body.append("".join(cells))
    note = ""
    if d.get("note"):
        note = "<w:p>" + ppr(spacing='w:before="40" w:after="120" w:line="240" w:lineRule="auto"', ind=IND0, jc="both") + runs(d["note"], sz=8.5) + "</w:p>"
    return caption("Table", d["label"], d["caption"], True) + table_xml(widths, [head], body, fs, d["repeat_header"]) + (note or spacer())


def spacer():
    return "<w:p>" + ppr(spacing=SP_AFTER, ind=IND0) + "</w:p>"


def render_gantt(d):
    widths = [2700] + [460] * P.TOTAL_WEEKS
    fs = 7.5
    h1 = cell_xml("Week", widths[0], fs, fill="E7E6E6", align="l", bold=True, keep=True)
    h2 = cell_xml("Starts (day.month)", widths[0], 6.5, fill="E7E6E6", align="l", keep=True)
    for w in range(1, P.TOTAL_WEEKS + 1):
        fill = "FFE699" if w == P.NOW_WEEK else "E7E6E6"
        h1 += cell_xml(f"W{w}", 460, 6.5, fill=fill, align="c", bold=True, keep=True)
        h2 += cell_xml(d["hdr2"][w], 460, 5.5, fill=fill, align="c", keep=True)
    body = []
    for ri, row in enumerate(d["rows"]):
        cells = ""
        for ci, cell in enumerate(row):
            text, opt = cell
            cells += cell_xml(text, widths[ci], fs if ci == 0 else 6.5, fill=opt.get("fill"), align=opt.get("align", "c"), keep=ri < len(d["rows"]) - 1)
        body.append(cells)
    return caption("Table", d["label"], d["caption"], True) + table_xml(widths, [h1, h2], body, fs, True, row_height=300) + spacer()


def render_riskmatrix(d):
    widths = [2100] + [1480] * 5
    head = cell_xml("Impact (rows) / likelihood (columns)", widths[0], 8, fill="E7E6E6", bold=True, keep=True) + "".join(
        cell_xml(str(i), 1480, 9, fill="E7E6E6", align="c", bold=True, keep=True) for i in range(1, 6))
    body = []
    for ri, row in enumerate(d["rows"]):
        cells = ""
        for ci, (text, opt) in enumerate(row):
            cells += cell_xml(text, widths[ci], 9, fill=opt.get("fill"), align="c", bold=True, keep=ri < len(d["rows"]) - 1)
        body.append(cells)
    return caption("Table", d["label"], d["caption"], True) + table_xml(widths, [head], body, 9, True, row_height=420) + spacer()


# ----------------------------------------------------------------------------------------------- figures
IMAGES = []  # (rel id, file name)


def picture_para(d, alt_text):
    name = d["filename"]
    path = FIGS / name
    w_px, h_px = Image.open(path).size
    cx = int(d["width_in"] * 914400)
    cy = int(cx * h_px / w_px)
    n = len(IMAGES) + 1
    rid = f"rIdFig{n}"
    IMAGES.append((rid, name))
    alt = escape(alt_text)
    drawing = (f'<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
               f'<wp:docPr id="{5000 + n}" name="Figure {n}" descr="{alt}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
               f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic><pic:nvPicPr><pic:cNvPr id="{5000 + n}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
               f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
               f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing>')
    return "<w:p>" + ppr(keep_next=True, spacing=SP_PIC, ind=IND0, jc="center") + "<w:r>" + drawing + "</w:r></w:p>"


def render_figure(d):
    return picture_para(d, resolve(d["caption"])) + caption("Figure", d["label"], d["caption"], False)


def render_gantt_image(d):
    return caption("Table", d["label"], d["caption"], True) + picture_para(d, resolve(d["caption"])) + spacer()


def render_eq(d):
    n = REG.labels[d["label"]][1]
    tabs = '<w:tab w:val="center" w:pos="4819"/><w:tab w:val="right" w:pos="9638"/>'
    return ("<w:p>" + ppr(tabs=tabs, spacing='w:before="60" w:after="120" w:line="240" w:lineRule="auto"', ind=IND0)
            + "<w:r><w:tab/></w:r>" + runs(d["text"]) + "<w:r><w:tab/></w:r>" + f'<w:r><w:t>({n})</w:t></w:r></w:p>')


def render_code(lines):
    rpr = '<w:rPr><w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/><w:sz w:val="17"/><w:szCs w:val="17"/></w:rPr>'
    out = ""
    for i, line in enumerate(lines):
        out += ("<w:p>" + ppr(keep_next=i < len(lines) - 1, shade="F2F2F2", spacing='w:before="0" w:after="0" w:line="240" w:lineRule="auto"', ind='w:left="284" w:firstLine="0"')
                + f'<w:r>{rpr}<w:t xml:space="preserve">{escape(line)}</w:t></w:r></w:p>')
    return out + spacer()


def render_defs(rows):
    out = ""
    for label, head, text in rows:
        out += ("<w:p>" + ppr(tabs='<w:tab w:val="left" w:pos="1135"/>', spacing='w:after="120"', ind='w:left="1135" w:hanging="1135"')
                + runs(f"**{label}**") + "<w:r><w:tab/></w:r>" + runs(f"**{head}** {text}") + "</w:p>")
    return out


def render_block(block, first):
    kind, data = block
    if kind == "p":
        return para(data, first=first)
    if kind == "p0":
        return para(data, first=True)
    if kind == "bullets":
        return "".join(bullet(t) for t in data)
    if kind == "numbered":
        nid = 110 + len(RESTART_NUMS)
        RESTART_NUMS.append(nid)
        return "".join(numbered(t, nid) for t in data)
    if kind == "table":
        return render_table(data)
    if kind == "figure":
        return render_figure(data)
    if kind == "gantt":
        return render_gantt(data)
    if kind == "riskmatrix":
        return render_riskmatrix(data)
    if kind == "gantt_image":
        return render_gantt_image(data)
    if kind == "eq":
        return render_eq(data)
    if kind == "code":
        return render_code(data)
    if kind == "defs":
        return render_defs(data)
    raise ValueError(kind)


def to_elements(xml):
    root = etree.fromstring(f"<root {NSDECL}>{xml}</root>")
    return list(root)


# ----------------------------------------------------------------------------------------------- template surgery
def ptext(el):
    return "".join(t.text or "" for t in el.iter(W + "t"))


def style_of(el):
    s = el.find(f"{W}pPr/{W}pStyle")
    return s.get(W + "val") if s is not None else None


def heading_key(el):
    m = re.match(r"^\s*(\d+(?:\.\d+)*)\.", ptext(el))
    return m.group(1) if m else None


def set_heading_text(el, new_text):
    ts = list(el.iter(W + "t"))
    ts[0].text = new_text
    ts[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    for t in ts[1:]:
        t.text = ""




# ----------------------------------------------------------------------------------------------- front matter
COVER_DATE = "November 12, 2026"
ABBREVIATIONS = [
    ("AI", "Artificial Intelligence"), ("BFS", "Breadth-First Search"), ("CAD", "Computer-Aided Design"), ("CFG", "Classifier-Free Guidance"),
    ("CNN", "Convolutional Neural Network"), ("CPU", "Central Processing Unit"), ("CUDA", "Compute Unified Device Architecture"),
    ("CVF", "Computer Vision Foundation"), ("DDIM", "Denoising Diffusion Implicit Models"), ("DDPM", "Denoising Diffusion Probabilistic Models"),
    ("EMA", "Exponential Moving Average"), ("FID", "Fréchet Inception Distance"), ("FP16", "16-bit floating point"), ("FP32", "32-bit floating point"),
    ("FR", "Functional Requirement"), ("GAN", "Generative Adversarial Network"), ("GNN", "Graph Neural Network"), ("GPU", "Graphics Processing Unit"),
    ("IEEE", "The Institute of Electrical and Electronics Engineers"), ("IoU", "Intersection over Union"), ("KID", "Kernel Inception Distance"),
    ("LDM", "Latent Diffusion Model"), ("MD5", "Message-Digest Algorithm 5"), ("MLP", "Multi-Layer Perceptron"), ("MSE", "Mean Squared Error"),
    ("ONNX", "Open Neural Network Exchange"), ("pass@k", "Share of requests with a match among the first k candidates"), ("PN", "Project Network"),
    ("PNG", "Portable Network Graphics"), ("PR", "Performance Requirement"), ("RL", "Reinforcement Learning"), ("RM", "Responsibility Matrix"),
    ("RQ", "Research Question"), ("SiLU", "Sigmoid Linear Unit"), ("SR", "Sub-system Requirement"), ("SVG", "Scalable Vector Graphics"),
    ("T4", "NVIDIA Tesla T4 GPU"), ("WBS", "Work Breakdown Structure"),
]
AI_FORM_ROWS = [
    ("AI Tool(s) used", ["Claude (Anthropic), Opus 5.5 and Sonnet 5.5 models, used through Claude Code.",
                         "APA citation: Anthropic. (2026). Claude (Opus 5.5 and Sonnet 5.5) [Large language model]. https://claude.ai"]),
    ("Purpose of use", ["**Research support:** suggesting search strings and candidate sources; bibliographic details were checked against arXiv, DOI and publisher records.",
                        "**Writing support:** drafting the abstract, the text, tables and work plan of Sections 1 to 13 and the appendices from the project’s own records and measurements; the student reviews and edits each draft.",
                        "**Technical support:** writing and testing the project code, and the scripts that produce the experiments, statistics, figures and Gantt chart in the report, run on the student’s own computer and on Google Colab."]),
    ("Review and responsibility", ["I declare that I have reviewed the content generated by artificial intelligence, made the necessary revisions, and am responsible for the accuracy and academic integrity of the submitted work."]),
    ("Student’s full name", [" - ".join(filter(None, ["Youssef Zuaiter", os.environ.get("STUDENT_NUMBER")]))]),
    ("Date and signature", ["Date:", "", "Signature:"]),
]


def set_para_text(p, text):
    """Keep the first run (and its formatting), drop the other runs, set the text."""
    rs = p.findall(W + "r")
    for r in rs[1:]:
        p.remove(r)
    ts = rs[0].findall(W + "t")
    ts[0].text = text
    ts[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    for t in ts[1:]:
        rs[0].remove(t)


def ai_form_xml():
    def cell(paras, width, label=False):
        props = f'<w:tcW w:w="{width}" w:type="dxa"/>' + ('<w:shd w:val="clear" w:color="auto" w:fill="DEEAF6"/>' if label else "") + '<w:vAlign w:val="center"/>'
        body = ""
        for t in paras:
            body += "<w:p>" + ppr(spacing='w:before="40" w:after="40" w:line="240" w:lineRule="auto"', ind=IND0, jc="left") + (runs(t, sz=11, bold=label) if t else "") + "</w:p>"
        return f"<w:tc><w:tcPr>{props}</w:tcPr>{body}</w:tc>"
    widths = [2400, 7238]
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    tbl = (f'<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="{sum(widths)}" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/>'
           f'<w:tblCellMar><w:left w:w="100" w:type="dxa"/><w:right w:w="100" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>{grid}</w:tblGrid>')
    for label, paras in AI_FORM_ROWS:
        h = 900 if label == "Date and signature" else None
        trpr = "<w:trPr><w:cantSplit/>" + (f'<w:trHeight w:val="{h}" w:hRule="atLeast"/>' if h else "") + "</w:trPr>"
        tbl += f"<w:tr>{trpr}{cell([label], widths[0], True)}{cell(paras, widths[1])}</w:tr>"
    tbl += "</w:tbl>"
    title = ("<w:p>" + ppr(page_break=True, spacing='w:before="0" w:after="240" w:line="240" w:lineRule="auto"', ind=IND0, jc="center")
             + runs("STUDENT AI DECLARATION FORM", sz=12, bold=True) + "</w:p>")
    return title + tbl


def front_matter(body):
    kids = list(body)

    def idx_text(prefix):
        for i, el in enumerate(kids):
            if el.tag == W + "p" and ptext(el).strip().startswith(prefix):
                return i
        raise LookupError(prefix)

    set_para_text(kids[idx_text("AIN4312 Special Topics")], "AIN 4311 - Special Topics in Artificial Intelligence Engineering 26/27")
    set_para_text(kids[idx_text("The TITLE of the project")], "CONSTRAINT-CONDITIONED FLOOR PLAN DIFFUSION FOR ARCHITECTURAL DESIGN ASSISTANCE")
    names_i = idx_text("The Names of the Students")
    set_para_text(kids[names_i], "Youssef Zuaiter")
    set_para_text(kids[names_i + 1], "Artificial Intelligence Engineering")
    body.remove(kids[names_i + 2])
    set_para_text(kids[idx_text("ISTANBUL")], f"ISTANBUL, {COVER_DATE}")
    decl = kids[idx_text("By submitting this report")]
    for t in decl.iter(W + "t"):
        if t.text and "AIN 4312" in t.text:
            t.text = t.text.replace("AIN 4312", "AIN 4311")
    # padding paragraphs between the declaration and the abstract are replaced by the AI form
    last_bullet = kids[idx_text("they have not falsely assigned")]
    abstract_h = next(el for el in kids if el.tag == W + "p" and style_of(el) == "Heading1" and ptext(el).strip() == "ABSTRACT")
    el = last_bullet.getnext()
    while el is not abstract_h:
        nxt = el.getnext()
        body.remove(el)
        el = nxt
    anchor = last_bullet
    for e in to_elements(ai_form_xml()):
        anchor.addnext(e)
        anchor = e
    # the abstract page: heading, title, name; the placeholder text and the keyword line of the template are removed
    ppr_h = abstract_h.find(W + "pPr")
    pb = etree.Element(W + "pageBreakBefore")
    ppr_h.find(W + "pStyle").addnext(pb)
    title_p = abstract_h.getnext()
    set_para_text(title_p, "CONSTRAINT-CONDITIONED FLOOR PLAN DIFFUSION FOR ARCHITECTURAL DESIGN ASSISTANCE")
    set_para_text(title_p.getnext(), "Youssef Zuaiter")
    toc_h = next(e for e in body if e.tag == W + "p" and style_of(e) == "Heading1" and ptext(e).strip() == "TABLE OF CONTENTS")
    el = title_p.getnext().getnext()
    while el is not toc_h:
        nxt = el.getnext()
        body.remove(el)
        el = nxt
    anchor = title_p.getnext()
    for el in to_elements("".join(para(t, first=True) for t in C3.ABSTRACT) + para(f"**{C3.KEYWORDS.split(':')[0]}:**{C3.KEYWORDS.split(':', 1)[1]}", first=True)):
        anchor.addnext(el)
        anchor = el
    # the template puts a page break before "LIST OF TABLES" right after a section break, which leaves a blank page
    lot = next(e for e in body if e.tag == W + "p" and style_of(e) == "Heading1" and ptext(e).strip() == "LIST OF TABLES")
    pbb = lot.find(W + "pPr").find(W + "pageBreakBefore")
    if pbb is not None:
        lot.find(W + "pPr").remove(pbb)
    # abbreviations
    abb_h = next(e for e in body if e.tag == W + "p" and style_of(e) == "Heading1" and ptext(e).strip() == "LIST OF ABBREVIATIONS")
    entries = []
    el = abb_h.getnext()
    while el is not None and style_of(el) == "AbbreviationStyle":
        entries.append(el)
        el = el.getnext()
    proto = etree.fromstring(etree.tostring(entries[0]))
    for e in entries[:-2]:  # keep the last two (empty; the second carries the section break)
        body.remove(e)
    xml = ""
    for term, meaning in sorted(ABBREVIATIONS, key=lambda tm: tm[0].lower()):
        xml += ('<w:p><w:pPr><w:pStyle w:val="AbbreviationStyle"/><w:tabs><w:tab w:val="left" w:pos="1418"/></w:tabs></w:pPr>'
                f'<w:r><w:t>{escape(term)}</w:t></w:r><w:r><w:tab/><w:t xml:space="preserve">{escape(meaning)}</w:t></w:r></w:p>')
    anchor = abb_h
    for e in to_elements(xml):
        anchor.addnext(e)
        anchor = e


# ----------------------------------------------------------------------------------------------- main
def main():
    if WORK.exists():
        shutil.rmtree(WORK)
    shutil.copytree(TPL, WORK)
    number_everything()

    doc_path = WORK / "word" / "document.xml"
    tree = etree.parse(str(doc_path))
    body = tree.getroot().find(W + "body")

    front_matter(body)
    kids = list(body)

    def find_h1(prefix):
        for i, el in enumerate(kids):
            if el.tag == W + "p" and style_of(el) == "Heading1" and ptext(el).strip().startswith(prefix):
                return i
        raise LookupError(prefix)

    # ---- everything between "1. OVERVIEW" and "ACKNOWLEDGEMENTS" is replaced by the new content, headings kept
    start, end = find_h1("1. OVERVIEW"), find_h1("ACKNOWLEDGEMENTS")
    headings = {}
    for el in kids[start:end]:
        if el.tag == W + "p" and style_of(el) in ("Heading1", "Heading2", "Heading3"):
            headings[heading_key(el)] = el
        else:
            body.remove(el)
    missing = set(C.ORDER) - set(headings)
    assert not missing, f"template headings not found: {missing}"
    extra = set(headings) - set(C.ORDER)
    assert not extra, f"template headings without content entry: {extra}"

    for key in C.ORDER:
        h = headings[key]
        xml, first = "", True
        for block in C.SEC[key]:
            xml += render_block(block, first)
            first = False
        anchor = h
        for el in to_elements(xml):
            anchor.addnext(el)
            anchor = el

    # ---- the template's contents page is typed by hand; replace it with a real TOC field
    toc_h = next(el for el in body if el.tag == W + "p" and style_of(el) == "Heading1" and ptext(el).strip() == "TABLE OF CONTENTS")
    lot_h = next(el for el in body if el.tag == W + "p" and style_of(el) == "Heading1" and ptext(el).strip() == "LIST OF TABLES")
    el = toc_h.getnext()
    while el is not lot_h:
        nxt = el.getnext()
        if el.tag == W + "p" and (style_of(el) or "").startswith("TOC"):
            body.remove(el)
        el = nxt
    toc_xml = ('<w:p><w:pPr><w:pStyle w:val="TOC1"/></w:pPr><w:r><w:fldChar w:fldCharType="begin"/></w:r>'
               '<w:r><w:instrText xml:space="preserve"> TOC \\o "1-3" \\h \\z \\u </w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r>'
               '<w:r><w:t>Update this field to build the table of contents.</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>')
    toc_h.addnext(to_elements(toc_xml)[0])

    # ---- sub-system headings get their real names
    for key, name in C.HEADING_RENAMES.items():
        set_heading_text(headings[key], f"{key}. {name}")
    for el in body.iter(W + "p"):
        if style_of(el) == "TOC2":
            txt = ptext(el)
            for key, name in C.HEADING_RENAMES.items():
                old = f"The name of the sub-system {int(key.split('.')[1])}"
                if old in txt:
                    for t in el.iter(W + "t"):
                        if old in (t.text or ""):
                            t.text = t.text.replace(old, name)

    # ---- page breaks before the main sections (12 follows 11 on the same page)
    for el in body.iter(W + "p"):
        if style_of(el) == "Heading1" and re.match(r"^\s*(2|3|4|5|6|7|8|9|10|11|13)\. ", ptext(el)):
            p = el.find(W + "pPr")
            if p.find(W + "pageBreakBefore") is None:
                pb = etree.Element(W + "pageBreakBefore")
                p.find(W + "pStyle").addnext(pb)

    # ---- acknowledgements and appendices: headings only, as submitted
    kids_now = list(body)
    last = kids_now[-1]
    assert last.tag == W + "sectPr"
    idx = {ptext(el).strip().split("\n")[0]: i for i, el in enumerate(kids_now) if el.tag == W + "p" and style_of(el) == "Heading1"}
    ack, ref, appa, appb = idx["ACKNOWLEDGEMENTS"], idx["REFERENCES"], idx["APPENDIX A"], idx["APPENDIX B"]
    for el in kids_now[ack + 1:ref] + kids_now[appa + 1:appb] + kids_now[appb + 1:-1]:
        body.remove(el)
    for h, blocks in ((kids_now[ack], [("p0", t) for t in C3.ACKNOWLEDGEMENTS]), (kids_now[appa], C3.APPENDIX_A), (kids_now[appb], C3.APPENDIX_B)):
        anchor = h
        for el in to_elements("".join(render_block(b_, i == 0) for i, b_ in enumerate(blocks))):
            anchor.addnext(el)
            anchor = el

    # ---- references
    kids_now = list(body)
    ri = next(i for i, el in enumerate(kids_now) if el.tag == W + "p" and style_of(el) == "Heading1" and ptext(el).strip() == "REFERENCES")
    ai = next(i for i, el in enumerate(kids_now) if el.tag == W + "p" and style_of(el) == "Heading1" and ptext(el).strip().startswith("APPENDIX A"))
    for el in kids_now[ri + 1:ai]:
        body.remove(el)
    ref_xml = ""
    for key, n in sorted(REG.cite.items(), key=lambda kv: kv[1]):
        ref_xml += ("<w:p>" + ppr(style="ListParagraph", num=REF_NUM, spacing=SP_REF, ind='w:left="567" w:hanging="567"', jc="left")
                    + runs(C.REFS[key], sz=11) + "</w:p>")
    anchor = kids_now[ri]
    for el in to_elements(ref_xml):
        anchor.addnext(el)
        anchor = el

    tree.write(str(doc_path), xml_declaration=True, encoding="UTF-8", standalone=True)

    # ---- numbering definitions
    num_path = WORK / "word" / "numbering.xml"
    nx = num_path.read_text(encoding="utf-8")
    abstracts = (
        '<w:abstractNum w:abstractNumId="91"><w:multiLevelType w:val="hybridMultilevel"/><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/>'
        '<w:lvlText w:val="&#xF0B7;"/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr><w:rPr><w:rFonts w:ascii="Symbol" w:hAnsi="Symbol" w:hint="default"/></w:rPr></w:lvl></w:abstractNum>'
        '<w:abstractNum w:abstractNumId="92"><w:multiLevelType w:val="hybridMultilevel"/><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/>'
        '<w:lvlText w:val="%1."/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr></w:lvl></w:abstractNum>'
        '<w:abstractNum w:abstractNumId="93"><w:multiLevelType w:val="hybridMultilevel"/><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/>'
        '<w:lvlText w:val="[%1]"/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="567" w:hanging="567"/></w:pPr></w:lvl></w:abstractNum>')
    nums = (f'<w:num w:numId="{BULLET_NUM}"><w:abstractNumId w:val="91"/></w:num><w:num w:numId="{DECIMAL_NUM}"><w:abstractNumId w:val="92"/></w:num>'
            f'<w:num w:numId="{REF_NUM}"><w:abstractNumId w:val="93"/></w:num>')
    for nid in RESTART_NUMS:
        nums += (f'<w:num w:numId="{nid}"><w:abstractNumId w:val="92"/><w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride></w:num>')
    first_num = nx.index("<w:num ")
    nx = nx[:first_num] + abstracts + nx[first_num:]
    tail = nx.rindex("</w:numbering>")
    mac = nx.find("<w:numIdMacAtCleanup")
    insert_at = mac if mac != -1 else tail
    nx = nx[:insert_at] + nums + nx[insert_at:]
    num_path.write_text(nx, encoding="utf-8")

    # ---- ask Word to refresh the table of contents, list of tables and list of figures when the file is opened
    sp = WORK / "word" / "settings.xml"
    st = sp.read_text(encoding="utf-8")
    assert "<w:hdrShapeDefaults" in st and "updateFields" not in st
    if UPDATE_PROMPT:
        sp.write_text(st.replace("<w:hdrShapeDefaults", '<w:updateFields w:val="true"/><w:hdrShapeDefaults', 1), encoding="utf-8")

    # ---- images and relationships
    media = WORK / "word" / "media"
    rels_path = WORK / "word" / "_rels" / "document.xml.rels"
    rels = rels_path.read_text(encoding="utf-8")
    add = ""
    for rid, name in IMAGES:
        shutil.copy(FIGS / name, media / name)
        add += f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{name}"/>'
    rels = rels.replace("</Relationships>", add + "</Relationships>")
    rels_path.write_text(rels, encoding="utf-8")

    # ---- document properties (the template carries the course instructor as author)
    core_path = WORK / "docProps" / "core.xml"
    core = core_path.read_text(encoding="utf-8")
    core = re.sub(r"<dc:title>.*?</dc:title>", "<dc:title>Constraint-Conditioned Floor Plan Diffusion for Architectural Design Assistance</dc:title>", core)
    core = re.sub(r"<dc:subject>.*?</dc:subject>", "<dc:subject>AIN 4311 Special Topics in Artificial Intelligence Engineering, project report</dc:subject>", core)
    core = re.sub(r"<dc:creator>.*?</dc:creator>", "<dc:creator>Youssef Zuaiter</dc:creator>", core)
    core = re.sub(r"<cp:lastModifiedBy>.*?</cp:lastModifiedBy>", "<cp:lastModifiedBy>Youssef Zuaiter</cp:lastModifiedBy>", core)
    core_path.write_text(core, encoding="utf-8")

    # ---- zip with [Content_Types].xml first
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.unlink()
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(WORK / "[Content_Types].xml", "[Content_Types].xml")
        for p in sorted(WORK.rglob("*")):
            if p.is_file() and p.name != "[Content_Types].xml":
                z.write(p, p.relative_to(WORK).as_posix())
    shutil.rmtree(WORK)

    with open(OUT.with_suffix(".txt"), "w", encoding="utf-8") as f:
        for key in C.ORDER:
            f.write(f"\n=== {key} ===\n")
            for kind, data in C.SEC[key]:
                if kind in ("p", "p0"):
                    f.write(resolve(data) + "\n\n")
                elif kind in ("bullets", "numbered"):
                    for t in data:
                        f.write("  - " + resolve(t) + "\n")
                    f.write("\n")
                elif kind == "defs":
                    for label, head, text in data:
                        f.write(f"  {label} {head} {resolve(text)}\n")
                    f.write("\n")
                elif kind == "code":
                    f.write("\n".join("    " + line for line in data) + "\n\n")
                elif kind == "eq":
                    f.write(f"[EQUATION {REG.labels[data['label']][1]}] {resolve(data['text'])}\n\n")
                elif kind == "table":
                    f.write(f"[TABLE] {resolve(data['caption'])}\n  " + " | ".join(resolve(h) for h in data["header"]) + "\n")
                    for row in data["rows"]:
                        f.write("  " + " | ".join(resolve(c if isinstance(c, str) else c[0]) for c in row) + "\n")
                    f.write("\n")
                elif kind == "figure":
                    f.write(f"[FIGURE] {resolve(data['caption'])}\n\n")
                else:
                    f.write(f"[{kind.upper()}] {resolve(data['caption'])}\n\n")
        f.write("\n=== REFERENCES ===\n")
        for key, n in sorted(REG.cite.items(), key=lambda kv: kv[1]):
            f.write(f"[{n}] {C.REFS[key]}\n")
    words = sum(len(resolve(s).split()) for key in C.ORDER for b in C.SEC[key] for s in iter_strings(b))
    print(f"wrote {OUT} | tables {REG.counts['Table']} | figures {REG.counts['Figure']} | equations {REG.counts['Equation']} | references cited {len(REG.cite)} | words ~{words}")
    print("citation order:", ", ".join(f"{n}:{k}" for k, n in sorted(REG.cite.items(), key=lambda kv: kv[1])))


if __name__ == "__main__":
    main()
