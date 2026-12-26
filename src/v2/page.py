"""The look of the v2 app: a drawing sheet on an architect's drafting table.

Colours: the pale green of a drafting board, paper, and dark green ink. Red is only used for the front door.
Letters: DIN, the standard for technical drawings, for headings and numbers. It comes with macOS and Windows; elsewhere the
text font takes over. The drawing is the main thing on the page: before there is a plan, the sheet shows the size of the home."""

from __future__ import annotations

import base64
import io
from html import escape
from pathlib import Path

import gradio as gr
from PIL import Image
from shapely.geometry import Polygon, box

from src.v2.data import GROUPS
from src.v2.draw import ENTRY, TINT

BOARD, FILM, PAPER, INK, PENCIL, RULE, GREEN = "#cfdcd2", "#f1f5f0", "#ffffff", "#1d2b27", "#475950", "#a9bbaf", "#17493b"
SHEET_M = (20.0, 14.0)  # the empty sheet shows at least this much, in metres, so that homes look as large as they are


def theme() -> gr.themes.Base:
    look = {
        "body_background_fill": BOARD, "body_text_color": INK, "body_text_color_subdued": PENCIL, "background_fill_primary": FILM, "background_fill_secondary": FILM,
        "border_color_primary": RULE, "border_color_accent": GREEN, "color_accent": GREEN, "color_accent_soft": "#dbe6dd", "loader_color": GREEN, "link_text_color": GREEN,
        "block_background_fill": "transparent", "block_border_width": "0px", "block_shadow": "none", "block_padding": "0px", "block_radius": "6px",
        "block_label_background_fill": "transparent", "block_label_text_color": PENCIL, "block_label_border_width": "0px", "block_title_text_color": INK, "block_title_text_weight": "600",
        "block_info_text_color": PENCIL, "input_background_fill": PAPER, "input_background_fill_focus": PAPER, "input_border_color": RULE, "input_border_color_focus": GREEN,
        "input_radius": "6px", "input_shadow": "none", "input_shadow_focus": "none", "slider_color": GREEN, "panel_background_fill": FILM, "table_text_color": INK, "table_even_background_fill": PAPER, "table_odd_background_fill": PAPER, "table_border_color": RULE,
        "button_primary_background_fill": GREEN, "button_primary_background_fill_hover": "#0e362b", "button_primary_text_color": PAPER, "button_primary_text_color_hover": PAPER,
        "button_primary_border_color": GREEN, "button_primary_border_color_hover": "#0e362b", "button_primary_shadow": "none",
        "button_secondary_background_fill": PAPER, "button_secondary_background_fill_hover": "#e3ebe4", "button_secondary_text_color": INK, "button_secondary_text_color_hover": INK,
        "button_secondary_border_color": RULE, "button_secondary_border_color_hover": PENCIL, "button_secondary_shadow": "none", "button_border_width": "1px",
        "button_large_radius": "6px", "button_small_radius": "6px", "button_medium_radius": "6px", "accordion_text_color": INK, "layout_gap": "20px",
    }
    base = gr.themes.Base(font=[gr.themes.LocalFont("IBM Plex Sans"), "system-ui", "sans-serif"], font_mono=[gr.themes.LocalFont("IBM Plex Mono"), "monospace"])
    base.set(**look)
    names = [n for n in vars(base) if n.endswith("_dark") and getattr(base, n[:-5], None) is not None]
    return base.set(**{n: getattr(base, n[:-5]) for n in names})  # a sheet of paper is white, also when the computer is set to dark


CSS = f"""
:root {{ --board: {BOARD}; --film: {FILM}; --ink: {INK}; --pencil: {PENCIL}; --rule: {RULE}; --green: {GREEN}; --door: {ENTRY};
  --din: "DIN Alternate", Bahnschrift, "DIN 2014", "IBM Plex Sans", system-ui, sans-serif; color-scheme: light; }}
.gradio-container {{ background: var(--board) !important; font-size: 16px; }}
.gradio-container > .main {{ max-width: 1500px; margin: 0 auto; padding: 20px 28px 48px !important; }}
.gradio-container :is(button, input, summary, [tabindex]):focus-visible {{ outline: 3px solid var(--green) !important; outline-offset: 2px; }}

/* heading */
.top {{ display: flex; align-items: center; gap: 16px; color: var(--ink); }}
.top svg {{ width: 46px; height: 46px; flex: none; }}
.top h1 {{ font: 700 32px/1.1 var(--din); margin: 0; color: var(--ink); }}
.top p {{ margin: 4px 0 0; color: var(--pencil); font-size: 16px; }}

/* the form */
#form {{ background: var(--film); border-radius: 8px; padding: 22px 22px 20px; gap: 14px; flex: 0 0 348px !important; min-width: 0 !important; align-self: flex-start; }}
#form h2 {{ font: 700 21px/1.2 var(--din); margin: 0; color: var(--ink); }}
#form .ask {{ margin-top: 6px; }}
#form .ask + * {{ margin-top: -4px; }}
.switch .wrap {{ display: grid !important; grid-template-columns: 1fr 1fr; gap: 0 !important; background: #dfe8e0; border-radius: 6px; padding: 3px; }}
.switch label {{ justify-content: center; border: 0 !important; background: transparent !important; box-shadow: none !important; border-radius: 4px !important; padding: 7px 6px !important; font-size: 15px;
  color: var(--pencil) !important; cursor: pointer; }}
.switch label.selected {{ background: #fff !important; color: var(--ink) !important; font-weight: 600; }}
.switch label input {{ position: absolute; opacity: 0; pointer-events: none; }}
.switch label:has(input:focus-visible) {{ outline: 3px solid var(--green); outline-offset: 1px; }}
.switch label span {{ margin: 0 !important; }}
#area input[type=number] {{ font: 700 22px/1 var(--din); width: 84px; text-align: center; border: 1px solid var(--rule); border-radius: 6px; height: 40px; background: #fff; }}
#form .form {{ background: transparent; border: 0; box-shadow: none; }}
#area {{ overflow: visible !important; }}
#area .head {{ align-items: center; margin-bottom: 4px; }}
#area .head label span {{ font-weight: 400; font-size: 16px; margin: 0; }}
#area .tab-like-container {{ height: auto; border: 0; background: transparent; }}
#area button {{ display: none; }}
#area input[type=range] {{ height: 28px; background:
    linear-gradient(135deg, transparent calc(50% - 1px), var(--ink) calc(50% - 1px) calc(50% + 1px), transparent calc(50% + 1px)) left center / 14px 14px no-repeat,
    linear-gradient(135deg, transparent calc(50% - 1px), var(--ink) calc(50% - 1px) calc(50% + 1px), transparent calc(50% + 1px)) right center / 14px 14px no-repeat,
    linear-gradient(var(--ink), var(--ink)) center / calc(100% - 14px) 1.5px no-repeat !important; }}
#area input[type=range]::-webkit-slider-runnable-track {{ background: transparent !important; }}
#area input[type=range]::-webkit-slider-thumb {{ width: 20px; height: 20px; border: 2px solid var(--ink); background: #fff; box-shadow: none; cursor: grab; }}
#area input[type=range]::-moz-range-thumb {{ width: 16px; height: 16px; border: 2px solid var(--ink); background: #fff; box-shadow: none; cursor: grab; }}
#area input[type=range]::-moz-range-track, #area input[type=range]::-moz-range-progress {{ background: transparent !important; }}
.steps {{ display: grid; }}
.steps .row {{ display: flex; align-items: center; justify-content: space-between; padding: 7px 0; border-top: 1px solid #d5dfd7; font-size: 16px; }}
.steps .row:first-child {{ border-top: 0; }}
.steps .count {{ display: flex; align-items: center; }}
.steps output {{ font: 700 20px/1 var(--din); width: 38px; text-align: center; }}
.steps output.none {{ color: #7d8f86; }}
.steps button {{ display: grid; place-items: center; padding: 0 0 2px; margin: 0; width: 34px; height: 34px; border-radius: 6px; border: 1px solid var(--rule); background: #fff; color: var(--ink); font: 400 20px/1 "IBM Plex Sans", system-ui; cursor: pointer; }}
.steps button:hover:not(:disabled) {{ border-color: var(--ink); background: #e3ebe4; }}
.steps button:disabled {{ opacity: .38; cursor: default; }}
.hint, .hint p {{ color: var(--pencil) !important; font-size: 14.5px !important; line-height: 1.45; margin: 0; }}
#draw {{ font: 700 20px/1 var(--din); min-height: 54px; }}
#repeat {{ border: 0 !important; background: transparent !important; }}
#repeat .label-wrap {{ padding: 2px 0 !important; color: var(--pencil); font-size: 15px; }}
#upload {{ border: 1.5px dashed var(--pencil) !important; border-radius: 6px !important; background: #fff !important; }}

/* the drawing sheet */
#result {{ gap: 18px; min-width: 0 !important; }}
.sheet {{ background: #fff; border-radius: 3px; box-shadow: 0 1px 2px rgb(29 43 39 / .18), 0 14px 34px -18px rgb(29 43 39 / .45); padding: 14px; margin: 0; }}
.sheet .edge {{ border: 1.5px solid var(--ink); }}
.sheet .paper {{ display: grid; grid-template-columns: minmax(0, 1fr) auto; }}
.sheet .drawing {{ position: relative; height: clamp(360px, 57vh, 640px); overflow: hidden; }}
.sheet .drawing > * {{ position: absolute; inset: 14px; width: calc(100% - 28px); height: calc(100% - 28px); object-fit: contain; }}
.sheet .drawing > .home {{ inset: 0; width: 100%; height: 100%; }}
.sheet .rooms polygon {{ fill: transparent; stroke: transparent; stroke-width: .07; transition: fill .12s; }}
.sheet .rooms polygon.lit {{ fill: rgb(23 73 59 / .16); stroke: var(--green); }}
.titleblock {{ display: grid; grid-auto-flow: column; grid-auto-columns: 1fr; border-top: 1.5px solid var(--ink); margin: 0; }}
.titleblock > div {{ padding: 9px 14px 11px; border-left: 1.5px solid var(--ink); min-width: 0; }}
.titleblock > div:first-child {{ border-left: 0; }}
.titleblock dt {{ font-size: 13.5px; color: var(--pencil); white-space: nowrap; }}
.titleblock dd {{ font: 700 20px/1.2 var(--din); margin: 2px 0 0; color: var(--ink); white-space: nowrap; }}
.sheet .say {{ position: absolute; inset: auto 0 0 0 !important; width: auto !important; height: auto !important; padding: 16px 20px; background: #fff; border-top: 1.5px solid var(--ink); }}
.sheet .say h3 {{ font: 700 21px/1.2 var(--din); margin: 0 0 4px; color: var(--ink); }}
.sheet .say p {{ margin: 0; color: var(--ink); max-width: 68ch; }}
@media (prefers-reduced-motion: no-preference) {{
  .sheet.new .drawing > img {{ animation: ink .5s ease-out; }}
  @keyframes ink {{ from {{ clip-path: inset(0 100% 0 0); }} to {{ clip-path: inset(0); }} }}
}}

/* plans to choose from */
.strip {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; }}
.strip button {{ display: grid; grid-template-rows: 128px auto; gap: 8px; text-align: left; background: #fff; border: 0; border-radius: 3px; padding: 10px 12px 11px; cursor: pointer; color: var(--ink);
  box-shadow: 0 1px 2px rgb(29 43 39 / .18); }}
.strip button:hover {{ box-shadow: 0 0 0 2px var(--rule); }}
.strip button[aria-pressed=true] {{ box-shadow: 0 0 0 3px var(--green); }}
.strip img {{ width: 100%; height: 100%; object-fit: contain; min-width: 0; min-height: 0; }}
.strip b {{ font: 700 17px/1.2 var(--din); display: block; }}
.strip span {{ font-size: 14px; font-weight: 400; color: var(--pencil); line-height: 1.35; display: block; }}

/* what to do with a plan */
#take {{ gap: 10px; align-items: center; flex-wrap: wrap; }}
#take > * {{ flex: 0 0 auto !important; min-width: 0 !important; width: auto !important; }}
#take button, #take a {{ font-size: 15px; padding: 9px 16px; min-height: 42px; width: auto; }}
#take .gap {{ flex: 1 1 auto !important; }}
#said, #said p {{ color: var(--ink); margin: 0; }}

/* the rooms, on the sheet beside the drawing */
.schedule {{ width: 262px; border-left: 1.5px solid var(--ink); padding: 14px 10px; overflow: auto; max-height: clamp(360px, 57vh, 640px); box-sizing: border-box; }}
.schedule h3, .checks h3 {{ font: 700 19px/1.2 var(--din); margin: 0 6px 8px; color: var(--ink); }}
.schedule ul, .checks ul {{ list-style: none; margin: 0; padding: 0; }}
.schedule h3 {{ display: flex; justify-content: space-between; align-items: center; }}
.schedule h3 label {{ display: flex; align-items: center; gap: 7px; font: 400 15px/1 "IBM Plex Sans", system-ui; cursor: pointer; }}
.schedule h3 input {{ appearance: none; width: 34px; height: 20px; margin: 0; border-radius: 10px; border: 1.5px solid var(--ink); background: radial-gradient(circle at 9px 50%, var(--ink) 5.5px, transparent 6px) #fff; cursor: pointer; }}
.schedule h3 input:checked {{ background: radial-gradient(circle at 22px 50%, #fff 5.5px, transparent 6px) var(--green); border-color: var(--green); }}
.schedule small {{ grid-column: 2 / 4; font-size: 13.5px; line-height: 1.35; color: var(--pencil); margin-top: -2px; }}
.schedule small.gone {{ color: #a52c17; }}
.schedule li {{ display: grid; grid-template-columns: 16px 1fr auto; align-items: center; gap: 2px 10px; padding: 5px 6px; margin: 0; border-radius: 4px; color: var(--ink); font-size: 15px; line-height: 1.3; }}
.schedule li.lit {{ background: #d6e3d9; }}
.schedule i {{ width: 16px; height: 16px; border-radius: 2px; border: 1px solid rgb(29 43 39 / .4); box-sizing: border-box; }}
.schedule b {{ font: 700 16px/1 var(--din); white-space: nowrap; }}

/* what was checked */
.checks {{ background: var(--film); border-radius: 8px; padding: 18px 16px 18px; }}
.checks ul {{ columns: 2; column-gap: 34px; }}
.checks li {{ display: grid; grid-template-columns: 18px minmax(44%, 1fr) auto; gap: 12px; align-items: start; padding: 6px; margin: 0; color: var(--ink); break-inside: avoid; }}
.checks svg {{ width: 18px; height: 18px; margin-top: 3px; }}
.checks b {{ font-weight: 600; text-align: right; }}
.checks p {{ margin: 10px 6px 0; color: var(--ink); }}

/* while plans are being drawn: the message is taken from the bar, because the text itself ends with a percentage */
#sheet > .wrap:not(.hide) {{ inset: 0 !important; height: auto !important; max-height: none !important; background: rgb(255 255 255 / .72) !important; border: 0; border-radius: 3px; }}
#sheet .eta-bar, #sheet .progress-text, #sheet .progress-level-inner {{ display: none; }}
#sheet .progress-bar-wrap {{ position: relative; width: min(420px, 70%); height: 9px; margin-top: 40px; border: 1.5px solid var(--ink); border-radius: 0; background: #fff; }}
#sheet .progress-bar-wrap::before {{ content: attr(aria-label); position: absolute; left: 50%; bottom: 18px; transform: translateX(-50%); white-space: nowrap; font: 700 22px/1.2 var(--din); color: var(--ink); }}
#sheet .progress-bar {{ background: var(--ink); transition: width .3s; }}
#model {{ background: #fff !important; border-radius: 3px !important; overflow: hidden; box-shadow: 0 1px 2px rgb(29 43 39 / .18); }}

@media (max-width: 1060px) {{
  .checks ul {{ columns: 1; }}
  .sheet .paper {{ grid-template-columns: minmax(0, 1fr); }}
  .schedule {{ width: auto; max-height: none; border-left: 0; border-top: 1.5px solid var(--ink); }}
  .schedule ul {{ columns: 2; }} .schedule li {{ break-inside: avoid; }}
}}
@media (max-width: 900px) {{
  .gradio-container > .main {{ padding: 16px 14px 40px !important; }}
  #form {{ flex: 1 1 100% !important; }}
  .strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .sheet {{ padding: 8px; }} .sheet .drawing {{ height: clamp(300px, 105vw, 620px); }}
  .titleblock {{ grid-auto-flow: row; grid-template-columns: repeat(3, 1fr); }}
  .titleblock > div {{ border-left: 0; padding: 8px 10px; }}
  .schedule ul {{ columns: 1; }}
  #take > * {{ flex: 1 1 auto !important; }} #take .gap {{ display: none; }} #take button, #take a {{ width: 100%; }}
  .top h1 {{ font-size: 26px; }}
}}
"""

# Pointing at a room in the list marks it in the drawing, and the other way round.
HEAD = """<script>
for (const kind of ['pointerover', 'focusin']) document.addEventListener(kind, e => {
  const on = e.target.closest?.('[data-room]')?.dataset.room;
  document.querySelectorAll('[data-room]').forEach(r => r.classList.toggle('lit', r.dataset.room === on));
});
</script>"""

HEADING = f"""<div class="top"><svg viewBox="0 0 46 46" aria-hidden="true"><rect width="46" height="46" rx="4" fill="#fff"/>
<path d="M8 38V8h30v30h-6M8 38h8" fill="none" stroke="{INK}" stroke-width="5"/><path d="M16 38V22a16 16 0 0 1 16 16" fill="none" stroke="{ENTRY}" stroke-width="2.4"/></svg>
<div><h1>Floor plan generator</h1><p>Say how big the home is and which rooms it needs. You get up to four plans to compare.</p></div></div>"""


# ------------------------------------------------------------------------------------------------ the sheet
def _measure(a: tuple, b: tuple, text: str, size: float) -> str:
    """A dimension line as on a drawing: slashes at the ends, the length in the middle."""
    (ax, ay), (bx, by), k = a, b, size * 0.3
    slashes = "".join(f"M{x - k:.2f} {y + k:.2f}L{x + k:.2f} {y - k:.2f}" for x, y in (a, b))
    x, y = (ax + bx) / 2, (ay + by) / 2
    turn = f' transform="rotate(-90 {x:.2f} {y:.2f})"' if ax == bx else ""
    w = size * 0.6 * len(text)
    return (f'<path d="M{ax:.2f} {ay:.2f}L{bx:.2f} {by:.2f}{slashes}" stroke="{PENCIL}" stroke-width="{size * .06:.3f}" fill="none"/>'
            f'<g{turn}><rect x="{x - w / 2:.2f}" y="{y - size * .6:.2f}" width="{w:.2f}" height="{size * 1.2:.2f}" fill="#fff"/>'
            f'<text x="{x:.2f}" y="{y + size * .35:.2f}" text-anchor="middle" font-size="{size:.2f}" fill="{PENCIL}" font-family="var(--din)" font-weight="700">{text}</text></g>')


def _block(cells: list[tuple[str, str]]) -> str:
    return '<dl class="titleblock">' + "".join(f"<div><dt>{escape(a)}</dt><dd>{escape(b)}</dd></div>" for a, b in cells) + "</dl>"


def empty_sheet(area: float, outer: Polygon | None = None, title: str = "", text: str = "") -> str:
    """Before there is a plan: the size of the home, or the uploaded building, true to scale. `title` and `text` say what went wrong."""
    shape = outer or box(-(w := (area * 1.25) ** 0.5) / 2, -area / w / 2, w / 2, area / w / 2)
    x0, y0, x1, y1 = shape.bounds
    w, h = max(SHEET_M[0], x1 - x0 + 6), max(SHEET_M[1], y1 - y0 + 5)
    left, top, size = (x0 + x1 - w) / 2, (y0 + y1 - h) / 2, 0.032 * w
    corners = " ".join(f"{x:.2f},{y:.2f}" for x, y in shape.exterior.coords[:-1])
    middle = shape.representative_point() if outer else shape.centroid
    about = "" if outer else "about "
    drawing = (f'<svg class="home" viewBox="{left:.2f} {top:.2f} {w:.2f} {h:.2f}" preserveAspectRatio="xMidYMid meet" role="img" '
               f'aria-label="A home of {area:.0f} square metres, {about}{x1 - x0:.1f} by {y1 - y0:.1f} metres">'
               f'<defs><pattern id="metre" width="1" height="1" patternUnits="userSpaceOnUse" x="{x0:.2f}" y="{y0:.2f}"><path d="M1 0H0V1" fill="none" stroke="#dfe8e1" stroke-width=".03"/></pattern></defs>'
               f'<rect x="{left - w:.1f}" y="{top - h:.1f}" width="{3 * w:.1f}" height="{3 * h:.1f}" fill="url(#metre)"/>'
               f'<polygon points="{corners}" fill="#fff" stroke="{INK}" stroke-width=".25" stroke-linejoin="miter"/>'
               + _measure((x0, y0 - 1.4 * size), (x1, y0 - 1.4 * size), f"{x1 - x0:.1f} m", size) + _measure((x0 - 1.4 * size, y0), (x0 - 1.4 * size, y1), f"{y1 - y0:.1f} m", size)
               + f'<text x="{middle.x:.2f}" y="{middle.y + .35 * size:.2f}" text-anchor="middle" font-size="{1.5 * size:.2f}" fill="{INK}" font-family="var(--din)" font-weight="700">{area:.0f} m²</text></svg>')
    say = f'<div class="say" role="status"><h3>{escape(title)}</h3><p>{escape(text)}</p></div>' if title else ""
    facts = [("Inside area", f"{area:.0f} m²"), ("Your building" if outer else "As a rectangle", f"{x1 - x0:.1f} × {y1 - y0:.1f} m"), ("One square", "1 × 1 m")]
    return f'<figure class="sheet"><div class="edge"><div class="paper"><div class="drawing">{drawing}{say}</div></div>{_block(facts)}</div></figure>'


def _picture(path: str, part: tuple | None = None) -> str:
    """The image itself, inside the page, so that it needs no link to a file. `part`: a small one of only this part (shares of the
    width and height: left, top, right, bottom)."""
    data = Path(path).read_bytes()
    if part:
        img, buffer = Image.open(path).convert("RGB"), io.BytesIO()
        img = img.crop(tuple(round(p * (img.width, img.height)[i % 2]) for i, p in enumerate(part)))
        img.thumbnail((420, 420), Image.LANCZOS)
        img.save(buffer, "PNG", optimize=True)
        data = buffer.getvalue()
    return "data:image/png;base64," + base64.b64encode(data).decode()


def plan_sheet(p: dict, k: int, of: int, new: bool = False, furnished: bool = True) -> str:
    """The plan with its rooms beside it, and below each room what fits in it."""
    left, top, w, h = p["frame"]
    rooms = "".join(f'<polygon data-room="{i}" points="{" ".join(f"{x:.3f},{y:.3f}" for x, y in shape)}"/>' for i, shape in enumerate(p["shapes"]))

    def row(i, name, area, g):
        fits, gone = p["fits"].get(i, ("", "")) if furnished else ("", "")
        more = "".join(f"<small{look}>{escape(t)}</small>" for t, look in ((fits, ""), (gone, ' class="gone"')) if t)
        return f'<li data-room="{i}"><i style="background:{TINT[GROUPS[g]]}"></i><span>{escape(name)}</span><b>{area:.1f} m²</b>{more}</li>'

    names = "".join(row(*r) for r in p["rooms"])
    return (f'<figure class="sheet{" new" if new else ""}"><div class="edge"><div class="paper"><div class="drawing"><img src="{_picture(p["files"][furnished]["image"])}" alt="Floor plan {k + 1}">'
            f'<svg class="rooms" viewBox="{left:.3f} {top:.3f} {w:.3f} {h:.3f}" aria-hidden="true">{rooms}</svg></div>'
            f'<div class="schedule"><h3>Rooms<label><input type="checkbox" data-furniture{" checked" if furnished else ""}>Furniture</label></h3><ul>{names}</ul></div></div>{_block([("Plan", f"{k + 1} of {of}"), *p["facts"]])}</div></figure>')


def strip(plans: list[dict], at: int = 0) -> str:
    def button(k, p):
        (left, top, w, h), x, y = p["frame"], *zip(*(c for shape in p["shapes"] for c in shape))
        building = ((min(x) - .4 - left) / w, (min(y) - .4 - top) / h, (max(x) + .4 - left) / w, (max(y) + .4 - top) / h)
        return (f'<button type="button" data-plan="{k}" aria-pressed="{str(k == at).lower()}"><img src="{_picture(p["files"][False]["image"], building)}" alt="">'
                f'<span><b>Plan {k + 1}</b>{"<br>".join(escape(x) for x in p["compare"])}</span></button>')
    return f'<div class="strip">{"".join(button(k, p) for k, p in enumerate(plans))}</div>'


STRIP_JS = """element.addEventListener('click', e => {
  const b = e.target.closest('button[data-plan]');
  if (!b) return;
  element.querySelectorAll('button[data-plan]').forEach(x => x.setAttribute('aria-pressed', x === b));
  trigger('select', {index: +b.dataset.plan, value: +b.dataset.plan});
});"""


SHEET_JS = """element.addEventListener('change', e => {
  if (e.target.matches('[data-furniture]')) trigger('select', {index: 0, value: {furniture: e.target.checked}});
});"""


def checks(p: dict) -> str:
    tick = f'<svg viewBox="0 0 18 18" aria-hidden="true"><path d="M3 9.5l4 4 8-9" fill="none" stroke="{GREEN}" stroke-width="2.4"/></svg>'
    look = f'<svg viewBox="0 0 18 18" aria-hidden="true"><path d="M9 2v9M9 13.5v2.5" fill="none" stroke="{INK}" stroke-width="2.4"/></svg>'
    rows = "".join(f"<li>{look if 'more than usual' in b else tick}<span>{escape(a)}</span><b>{escape(b)}</b></li>" for a, b in p["checks"])
    note = f"<p>{escape(p['note'])}</p>" if p["note"] else ""
    return f'<section class="checks"><h3>{escape(p["title"])}</h3><ul>{rows}</ul>{note}</section>'


# ------------------------------------------------------------------------------------------------ the form
def steppers(rows: dict[str, tuple[str, int, int, int]]) -> gr.HTML:
    """How many of each room, with a minus and a plus button. `rows` = {kind: (label, lowest, highest, start)}; the value is {kind: number}."""
    return gr.HTML({k: r[3] for k, r in rows.items()}, elem_id="rooms", rows=[[k, *r[:3]] for k, r in rows.items()], html_template="""<div class="steps">
${rows.map(([k, name, low, high]) => `<div class="row"><span>${name}</span><div class="count">
<button type="button" data-k="${k}" data-d="-1" aria-label="${name}: one less" ${value[k] <= low ? 'disabled' : ''}>−</button>
<output class="${value[k] ? '' : 'none'}" aria-live="polite" aria-label="${name}">${value[k]}</output>
<button type="button" data-k="${k}" data-d="1" aria-label="${name}: one more" ${value[k] >= high ? 'disabled' : ''}>+</button></div></div>`).join('')}</div>""",
                   js_on_load="""element.addEventListener('click', e => {
  const b = e.target.closest('button[data-k]');
  if (!b || b.disabled) return;
  const {k, d} = b.dataset;
  props.value = {...props.value, [k]: props.value[k] + +d};
  requestAnimationFrame(() => setTimeout(() => {  // drawing the rows again loses the focus
    const same = element.querySelector(`button[data-k="${k}"][data-d="${d}"]`), other = element.querySelector(`button[data-k="${k}"]:not(:disabled)`);
    (same?.disabled ? other : same)?.focus({preventScroll: true});
  }, 30));
});""")
