"""The look of the v2 app: a drawing sheet on an architect's drafting table.

Colours: the pale green of a drafting board, paper, and dark green ink. Red is only used for the front door.
Letters: DIN, the standard for technical drawings, for headings and numbers. It comes with macOS and Windows; elsewhere the
text font takes over. The drawing is the main thing on the page: before there is a plan, the sheet shows the size of the home."""

from __future__ import annotations

import base64
import io
import json
from datetime import date
from html import escape
from pathlib import Path

import gradio as gr
from PIL import Image

from src.v2.build import WALL_OUT
from src.v2.data import GROUPS
from src.v2.draw import ENTRY, TINT
from src.v2.request import ROOMS_SHARE

BOARD, FILM, PAPER, INK, PENCIL, RULE, GREEN = "#cfdcd2", "#f1f5f0", "#ffffff", "#1d2b27", "#475950", "#a9bbaf", "#17493b"
BOARD_M = (28.0, 17.0)  # the sheet to draw a building on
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

#head {{ align-items: center; justify-content: space-between; }}
#head button {{ min-width: 170px; white-space: nowrap; font-size: 15px; padding: 9px 16px; min-height: 42px; }}

/* a description in words */
#words {{ gap: 10px; align-items: stretch; margin-top: 2px; }}
#told textarea, #told input {{ font-size: 16px; padding: 11px 14px !important; border: 1px solid var(--rule) !important; border-radius: 6px; background: #fff !important; color: var(--ink); min-height: 46px; }}
#told textarea::placeholder, #told input::placeholder {{ color: #5b6d64; opacity: 1; }}
#words button {{ min-width: 168px; }}
#heard, #heard p {{ color: var(--ink); margin: 0; }}
#heard.doubt {{ background: #fff6d6; border-left: 4px solid #d9a300; padding: 10px 14px; border-radius: 4px; }}
#heard.doubt p + p {{ margin-top: 6px; }}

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
.tip {{ display: flex; align-items: center; gap: 8px; padding: 9px 10px 9px 16px; border-bottom: 1.5px solid var(--ink); color: var(--ink); }}
.tip span {{ flex: 1; }}
.tip button {{ margin: 0; font: 600 14.5px/1 "IBM Plex Sans", system-ui; padding: 8px 12px; border-radius: 6px; border: 1px solid var(--rule); background: #fff; color: var(--ink); cursor: pointer; }}
.tip button:hover:not(:disabled) {{ border-color: var(--ink); }} .tip button:disabled {{ color: #7c8c84; cursor: default; }}
.board {{ cursor: crosshair; }} .board.closed {{ cursor: default; }} .board:focus {{ outline: none; }}
.board .solid {{ fill: #fff; stroke: var(--ink); stroke-width: .25; stroke-linejoin: miter; }}
.board .done, .board .next {{ fill: none; stroke: var(--ink); stroke-width: .2; stroke-linejoin: round; stroke-linecap: round; }}
.board .next {{ stroke: var(--green); stroke-width: .12; stroke-dasharray: .3 .25; }}
.board .level {{ stroke: var(--green); stroke-width: .05; stroke-dasharray: .12 .16; }}
.board circle {{ fill: var(--ink); }} .board .first {{ fill: #fff; stroke: var(--green); stroke-width: .12; }} .board .tip-at {{ fill: var(--green); }}
.board text {{ font-family: var(--din); font-weight: 700; fill: var(--ink); }} .board .ink rect {{ fill: #fff; }}
.board .grab {{ stroke: transparent; stroke-width: .6; touch-action: none; }} .board .grab:hover {{ stroke: rgb(23 73 59 / .3); }}
.board .ns {{ cursor: ns-resize; }} .board .ew {{ cursor: ew-resize; }}
.board .len {{ cursor: text; }} .board .len:hover rect, .board .len:focus-visible rect {{ stroke: var(--green); stroke-width: .06; }} .board .len:focus {{ outline: none; }}
.sheet .drawing > .typed {{ inset: auto; width: 74px !important; height: 34px !important; transform: translate(-50%, -50%); font: 700 17px/1 var(--din); text-align: center; color: var(--ink);
  background: #fff; border: 2px solid var(--green); border-radius: 5px; padding: 0; }}
.sheet .drawing > .typed.no {{ border-color: var(--door); color: #a52c17; }}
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
#downloads {{ gap: 8px; align-items: center; flex-wrap: wrap; margin-left: auto; }}
#downloads > * {{ flex: 0 0 auto !important; min-width: 0 !important; width: auto !important; }}
#downloads .label {{ color: var(--pencil); font-size: 15px; }}
#said, #said p {{ color: var(--ink); margin: 0; }}
.note {{ font-size: 14px; line-height: 1.5; color: var(--pencil); margin: 18px 0 8px; max-width: 75ch; }}
.note a {{ color: var(--green); text-decoration: underline; }}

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
.schedule li[role=button] {{ cursor: pointer; }}
.schedule li.kept {{ box-shadow: inset 0 0 0 2px var(--green); background: #e6efe8; }}
.schedule li.kept i {{ background: var(--green) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath d='M3 8.5l3.2 3.2L13 5' fill='none' stroke='white' stroke-width='2.2'/%3E%3C/svg%3E") !important; border-color: var(--green); }}
.sheet .rooms polygon.kept {{ stroke: var(--green); stroke-width: .12; fill: rgb(23 73 59 / .12); }}
.keep {{ margin: 12px 6px 0; padding-top: 10px; border-top: 1px solid var(--rule); }}
.keep p {{ font-size: 14px; line-height: 1.4; color: var(--pencil); margin: 0 0 8px; }}
.keep button {{ width: 100%; font-size: 15px; font-weight: 600; padding: 10px 12px; border: 0; border-radius: 6px; background: var(--green); color: #fff; cursor: pointer; }}
.keep button[hidden] {{ display: none; }}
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
  #take > * {{ flex: 1 1 auto !important; }} #downloads {{ margin-left: 0; width: 100% !important; }} #downloads > * {{ flex: 1 1 40% !important; }} #downloads .label {{ flex: 1 1 100% !important; }} #take button, #take a {{ width: 100%; }}
  .top h1 {{ font-size: 26px; }}
  #words {{ flex-wrap: wrap; }} #words > * {{ flex: 1 1 100% !important; }}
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


def _grid(x: float, y: float) -> str:
    """A square per metre, starting at (x, y), far beyond the edges of the sheet."""
    return (f'<defs><pattern id="metre" width="1" height="1" patternUnits="userSpaceOnUse" x="{x:.2f}" y="{y:.2f}"><path d="M1 0H0V1" fill="none" stroke="#dfe8e1" stroke-width=".03"/></pattern></defs>'
            '<rect x="-100" y="-100" width="200" height="200" fill="url(#metre)"/>')


def _say(title: str, text: str) -> str:
    return f'<div class="say" role="status"><h3>{escape(title)}</h3><p>{escape(text)}</p></div>' if title else ""


def empty_sheet(area: float, title: str = "", text: str = "") -> str:
    """Before there is a plan: the size of the home, true to scale. `title` and `text` say what went wrong."""
    x, y = (w := (area * 1.25) ** 0.5) / 2, area / w / 2
    w, h = max(SHEET_M[0], 2 * x + 6), max(SHEET_M[1], 2 * y + 5)
    size = 0.032 * w
    drawing = (f'<svg class="home" viewBox="{-w / 2:.2f} {-h / 2:.2f} {w:.2f} {h:.2f}" preserveAspectRatio="xMidYMid meet" role="img" '
               f'aria-label="A home of {area:.0f} square metres, about {2 * x:.1f} by {2 * y:.1f} metres">{_grid(-x, -y)}'
               f'<rect x="{-x:.2f}" y="{-y:.2f}" width="{2 * x:.2f}" height="{2 * y:.2f}" fill="#fff" stroke="{INK}" stroke-width=".25"/>'
               + _measure((-x, -y - 1.4 * size), (x, -y - 1.4 * size), f"{2 * x:.1f} m", size) + _measure((-x - 1.4 * size, -y), (-x - 1.4 * size, y), f"{2 * y:.1f} m", size)
               + f'<text x="0" y="{.35 * size:.2f}" text-anchor="middle" font-size="{1.5 * size:.2f}" fill="{INK}" font-family="var(--din)" font-weight="700">{area:.0f} m²</text></svg>')
    facts = [("Inside area", f"{area:.0f} m²"), ("As a rectangle", f"{2 * x:.1f} × {2 * y:.1f} m"), ("One square", "1 × 1 m")]
    return f'<figure class="sheet"><div class="edge"><div class="paper"><div class="drawing">{drawing}{_say(title, text)}</div></div>{_block(facts)}</div></figure>'


def board(corners: list | None = None, title: str = "", text: str = "") -> str:
    """A sheet to draw the building on (src/v2/board.js). `corners`: a building that is already there, to change it."""
    w, h = BOARD_M
    drawing = (f'<svg class="home board" viewBox="{-w / 2} {-h / 2} {w} {h}" preserveAspectRatio="xMidYMid meet" tabindex="0" role="application" '
               f'aria-label="Grid to draw the building on. Move with the arrow keys, place a corner with Enter, take it back with Backspace." '
               f'data-corners="{escape(json.dumps(corners or []))}" data-wide="{w}" data-high="{h}" data-wall="{WALL_OUT}" data-share="{ROOMS_SHARE}">{_grid(0, 0)}<g class="ink"></g></svg>')
    tip = '<div class="tip"><span role="status"></span><button type="button" data-undo>Undo</button><button type="button" data-clear>Start again</button></div>'
    facts = [("Inside area", "–"), ("Your building", "–"), ("One square", "1 × 1 m")]
    return f'<figure class="sheet"><div class="edge">{tip}<div class="paper"><div class="drawing">{drawing}{_say(title, text)}</div></div>{_block(facts)}</div></figure>'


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


def plan_sheet(p: dict, k: int, of: int, new: bool = False, furnished: bool = True, can_keep: bool = False, keep=()) -> str:
    """The plan with its rooms beside it, and below each room what fits in it. `can_keep`: rooms can be marked, to draw only the others again."""
    mark = lambda i: ' class="kept"' if i in keep else ""
    press = lambda i, name: f' role="button" tabindex="0" aria-pressed="{str(i in keep).lower()}" aria-label="Keep {escape(name)}"' if can_keep else ""
    left, top, w, h = p["frame"]
    rooms = "".join(f'<polygon data-room="{i}"{mark(i)} points="{" ".join(f"{x:.3f},{y:.3f}" for x, y in shape)}"/>' for i, shape in enumerate(p["shapes"]))

    def row(i, name, area, g):
        fits, gone = p["fits"].get(i, ("", "")) if furnished else ("", "")
        more = "".join(f"<small{look}>{escape(t)}</small>" for t, look in ((fits, ""), (gone, ' class="gone"')) if t)
        return f'<li data-room="{i}"{mark(i)}{press(i, name)}><i style="background:{TINT[GROUPS[g]]}"></i><span>{escape(name)}</span><b>{area:.1f} m²</b>{more}</li>'

    names = "".join(row(*r) for r in p["rooms"])
    rest = ('<div class="keep"><p>Click the rooms you want to keep. The outside of the building stays too.</p><button type="button" data-redraw hidden></button></div>') if can_keep and len(p["rooms"]) > 1 else ""
    return (f'<figure class="sheet{" new" if new else ""}"><div class="edge"><div class="paper"><div class="drawing"><img src="{_picture(p["files"][furnished]["image"])}" alt="Floor plan {k + 1}">'
            f'<svg class="rooms" viewBox="{left:.3f} {top:.3f} {w:.3f} {h:.3f}" aria-hidden="true">{rooms}</svg></div>'
            f'<div class="schedule"><h3>Rooms<label><input type="checkbox" data-furniture{" checked" if furnished else ""}>Furniture</label></h3><ul>{names}</ul>{rest}</div></div>{_block([("Plan", _named(p, k) if "saved" in p or "before" in p else f"{k + 1} of {of}"), *p["facts"]])}</div></figure>')


def _named(p: dict, k: int) -> str:
    if "before" in p:
        return "Before"
    return f"Saved {(d := date.fromisoformat(p['saved'][:10])).day} {d:%b}" if "saved" in p else f"Plan {k + 1}"


def strip(plans: list[dict], at: int = 0) -> str:
    def button(k, p):
        (left, top, w, h), x, y = p["frame"], *zip(*(c for shape in p["shapes"] for c in shape))
        building = ((min(x) - .4 - left) / w, (min(y) - .4 - top) / h, (max(x) + .4 - left) / w, (max(y) + .4 - top) / h)
        return (f'<button type="button" data-plan="{k}" aria-pressed="{str(k == at).lower()}"><img src="{_picture(p["files"][False]["image"], building)}" alt="">'
                f'<span><b>{_named(p, k)}</b>{"<br>".join(escape(x) for x in p["compare"])}</span></button>')
    return f'<div class="strip">{"".join(button(k, p) for k, p in enumerate(plans))}</div>'


STRIP_JS = """element.addEventListener('click', e => {
  const b = e.target.closest('button[data-plan]');
  if (!b) return;
  element.querySelectorAll('button[data-plan]').forEach(x => x.setAttribute('aria-pressed', x === b));
  trigger('select', {index: +b.dataset.plan, value: +b.dataset.plan});
});"""


SHEET_JS = """const kept = () => [...element.querySelectorAll('li.kept')].map(r => +r.dataset.room);
element.addEventListener('change', e => {
  if (e.target.matches('[data-furniture]')) trigger('select', {index: 0, value: {furniture: e.target.checked, keep: kept()}});
});
const tellKept = () => {  // the button under the room list says what will happen
  const box = element.querySelector('.keep');
  if (!box) return;
  const rows = element.querySelectorAll('.schedule li').length, n = kept().length, left = rows - n, b = box.querySelector('button');
  b.hidden = !n || !left;
  b.textContent = left === 1 ? 'Redraw the other room' : `Redraw the other ${left} rooms`;
  box.querySelector('p').textContent = !n ? 'Click the rooms you want to keep. The outside of the building stays too.' : left ? `${n} room${n > 1 ? 's stay' : ' stays'} exactly as ${n > 1 ? 'they are' : 'it is'}.` : 'Leave at least one room to draw again.';
};
const keepRoom = i => {
  element.querySelectorAll(`[data-room="${i}"]`).forEach(r => r.classList.toggle('kept'));
  const row = element.querySelector(`li[data-room="${i}"]`);
  row.setAttribute('aria-pressed', row.classList.contains('kept'));
  tellKept();
};
element.addEventListener('click', e => {
  if (e.target.closest('[data-redraw]')) return trigger('retry', {keep: kept()});
  const room = element.querySelector('.keep') && e.target.closest('[data-room]');
  if (room) keepRoom(room.dataset.room);
});
element.addEventListener('keydown', e => {
  if ((e.key === 'Enter' || e.key === ' ') && e.target.matches('li[aria-pressed]')) { e.preventDefault(); keepRoom(e.target.dataset.room); }
});
new MutationObserver(m => m.some(x => x.addedNodes.length && !x.target.closest?.('.keep')) && tellKept()).observe(element, {childList: true, subtree: true});
""" + (Path(__file__).parent / "board.js").read_text()


def checks(p: dict) -> str:
    tick = f'<svg viewBox="0 0 18 18" aria-hidden="true"><path d="M3 9.5l4 4 8-9" fill="none" stroke="{GREEN}" stroke-width="2.4"/></svg>'
    look = f'<svg viewBox="0 0 18 18" aria-hidden="true"><path d="M9 2v9M9 13.5v2.5" fill="none" stroke="{INK}" stroke-width="2.4"/></svg>'
    rows = "".join(f"<li>{look if 'more than usual' in b or ': look at' in b else tick}<span>{escape(a)}</span><b>{escape(b)}</b></li>" for a, b in p["checks"])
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
