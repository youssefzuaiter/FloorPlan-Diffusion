"""The sheet to print: a real scale, and everything on the paper."""

import re
import zlib
from datetime import date

import numpy as np
import pytest

from src.v2.build import build_plan
from src.v2.furnish import furnish
from src.v2.sheet import EDGE, PAPER, PT, save_pdf, scale_for, text_width
from tests.test_furniture import G, SHAPES


def drawing(path):
    data = path.read_bytes()
    body = zlib.decompress(re.search(rb"stream\n(.*?)\nendstream", data, re.S).group(1)).decode("latin-1")
    return data, body


@pytest.fixture(scope="module")
def sheet(tmp_path_factory):
    plan = build_plan(SHAPES, G, 51.0)
    path = save_pdf(plan, plan["groups"], tmp_path_factory.mktemp("s") / "plan.pdf", furnish(plan, plan["groups"])["items"], [("Seed", "7 (x)")], date(2026, 12, 26))
    return plan, *drawing(path)


def test_the_building_has_its_real_size_on_paper(sheet):
    plan, data, body = sheet
    w, h = map(float, re.search(rb"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", data).groups())
    assert (w / PT, h / PT) == pytest.approx(PAPER["A4"], abs=0.01)
    walls = re.findall(r"0\.12 g\n(.*?)\nB\*", body, re.S)  # the only shapes filled with dark ink
    solid = np.array([[float(a), float(b)] for a, b in re.findall(r"([\d.]+) ([\d.]+) [ml]", " ".join(walls))]) / PT
    x0, y0, x1, y1 = plan["outer"].bounds
    assert np.ptp(solid, axis=0) == pytest.approx([(x1 - x0) * 10, (y1 - y0) * 10], abs=0.05)  # 1:100: a metre is 10 mm


def test_everything_is_on_the_paper_and_the_facts_are_there(sheet):
    _, data, body = sheet
    points = np.array([[float(a), float(b)] for a, b in re.findall(r"([\d.-]+) ([\d.-]+) [ml]\b", body)]) / PT
    assert points.min() >= EDGE - 1.5 and (points.max(0) <= np.array(PAPER["A4"]) - EDGE + 1.5).all()
    said = [t.replace("\\", "") for t in re.findall(r"\((.*)\) Tj", body)]
    assert {"Kitchen", "1:100 on A4", "26 December 2026", "7 (x)", "Print at 100 % (actual size)."} <= set(said)
    assert any(t.endswith("m²") for t in said)
    assert data.startswith(b"%PDF-1.4") and data.rstrip().endswith(b"%%EOF")
    start = int(re.search(rb"startxref\n(\d+)", data).group(1))
    for k, at in enumerate(re.findall(rb"(\d{10}) 00000 n", data[start:]), 1):
        assert data[int(at):].startswith(f"{k} 0 obj".encode())


def test_large_homes_get_larger_paper_or_a_smaller_scale():
    assert scale_for(12, 9) == (100, "A4") and scale_for(22, 12) == (100, "A3") and scale_for(12, 24.8) == (200, "A4")


def test_letters_have_the_widths_of_helvetica():
    assert text_width("Hall", 1000) == 722 + 556 + 222 + 222 and text_width("5 m²", 1000) == 556 + 278 + 833 + 333
