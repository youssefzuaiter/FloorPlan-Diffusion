"""How well a description in words fills in the form (src/v2/words.py). The expected answers were written before any model read them.

Usage: PYTHONPATH=. python scripts/v2_words_eval.py --set dev|check [--model qwen2.5:3b]
Rooms not named in the expected answer are not said in the text, so the form must keep its lowest number. area None = not said.

Target, written on 26 December 2026 before any model read a sentence: with `--set check`, run once, at least 16 of the 20 descriptions
completely right and at least 90 % of the fields. If it is missed, the app does not offer the text box."""

import argparse
import json
import time

from src.v2.words import CHOICES, FIELDS, MODELS, SQUARE_FOOT, ask, understood

DEV = [  # used while writing the instructions
    ("A small flat for a couple, 55 m2", {"bedroom": 1}, 55),
    ("three bedrooms, two bathrooms, garage, 130 square meters", {"bedroom": 3, "bath": 2, "garage": 1}, 130),
    ("I need a home office, a bedroom and lots of closets. About 70 sqm.", {"bedroom": 2, "closet": None}, 70),
    ("family house for two adults and three kids with a laundry room", {"bedroom": 4, "utility": 1}, None),
    ("1100 sq ft, 2 bed 2 bath", {"bedroom": 2, "bath": 2}, 1100 * SQUARE_FOOT),
    ("Penthouse with a pool and 2 bedrooms, 140 m²", {"bedroom": 2}, 140),
    ("2 yatak odalı, 1 banyolu, 90 metrekare bir daire istiyorum", {"bedroom": 2, "bath": 1}, 90),
    ("studio apartment 40 m2 with one bathroom", {"bedroom": None, "bath": 1}, 40),
    ("one storey house with dining room, storage and no garage, 4 bedrooms", {"bedroom": 4, "dining": 1, "storage": 1}, None),
    ("a place for my grandmother, one bedroom, one bathroom", {"bedroom": 1, "bath": 1}, None),
]
CHECK = [  # only read once the instructions were finished
    ("Two bedroom apartment of 75 m2 with a storage room", {"bedroom": 2, "storage": 1}, 75),
    ("We are four: my wife, me and our two daughters who each want their own room. 110 square metres.", {"bedroom": 3}, 110),
    ("bachelor flat, 45 sqm, one bathroom, a closet", {"bedroom": 1, "bath": 1, "closet": 1}, 45),
    ("House with 5 bedrooms, 3 bathrooms, dining room, utility room and garage, 185 m²", {"bedroom": 5, "bath": 3, "dining": 1, "utility": 1, "garage": 1}, 185),
    ("something cosy around 60 m2 for me and my partner, plus a guest room", {"bedroom": 2}, 60),
    ("900 square feet, two bedrooms, one and a separate toilet", {"bedroom": 2, "bath": 2}, 900 * SQUARE_FOOT),
    ("3+1 daire, 120 m2, 2 banyo, çamaşır odası olsun", {"bedroom": 3, "bath": 2, "utility": 1}, 120),
    ("شقة بغرفتي نوم وحمام واحد، مساحتها 85 متر مربع", {"bedroom": 2, "bath": 1}, 85),
    ("Eine Wohnung mit 3 Schlafzimmern und 2 Bädern, 105 m²", {"bedroom": 3, "bath": 2}, 105),
    ("I want a big living room and a kitchen where we can cook together. 2 bedrooms.", {"bedroom": 2}, None),
    ("house for a couple with a baby, two bathrooms, a pantry, 95 m2", {"bedroom": 2, "bath": 2, "storage": 1}, 95),
    ("no garage, no dining room, just two bedrooms and a bathroom, 65 m2", {"bedroom": 2, "bath": 1}, 65),
    ("4 bed, 2 bath, 2 closets, 150m2", {"bedroom": 4, "bath": 2, "closet": 2}, 150),
    ("master bedroom with walk-in wardrobe and en-suite, one more bedroom, and a family bathroom. 100 sqm", {"bedroom": 2, "bath": 2, "closet": 1}, 100),
    ("a bungalow with garage and garden for retired couple", {"bedroom": 1, "garage": 1}, None),
    ("Student flat for three people, everyone needs their own bedroom, two toilets, 80 square meters", {"bedroom": 3, "bath": 2}, 80),
    ("1,400 sqft with three bedrooms, two baths and a two car garage", {"bedroom": 3, "bath": 2, "garage": 1}, 1400 * SQUARE_FOOT),
    ("one bedroom, 50 m2, balcony", {"bedroom": 1}, 50),
    ("A home where I can work: 2 offices, 1 bedroom, storage for bikes, 88 m2", {"bedroom": 3, "storage": 1}, 88),
    ("Petit appartement, une chambre, une salle de bain, 48 m2", {"bedroom": 1, "bath": 1}, 48),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("dev", "check"), required=True)
    ap.add_argument("--model", default=MODELS[0])
    a = ap.parse_args()
    fields = right = whole = 0
    took = []
    rows = DEV if a.set == "dev" else CHECK
    for text, want, area in rows:
        t = time.monotonic()
        answer = ask(text, a.model)
        took.append(time.monotonic() - t)
        got = understood(answer, text, lambda w: (1000, 1000), (0, 1000))  # 1000 = "no size given"
        wrong = [f"{k}: {got['wish'][k]} not {w}" for k in FIELDS.values() for w in (want.get(k, CHOICES[k][0]),) if w is not None and got["wish"][k] != w]
        if abs(got["area"] - (area or 1000)) > 1:
            wrong.append(f"area: {got['area']:.0f} not {area}")
        n = len(FIELDS) + 1
        fields, right, whole = fields + n, right + n - len(wrong), whole + (not wrong)
        print("ok   " if not wrong else "WRONG", text[:80], "|", "; ".join(wrong), "|", json.dumps(answer.get("other"), ensure_ascii=False))
    print(f"{a.model}: {whole} of {len(rows)} descriptions completely right, {right} of {fields} fields; {sum(took) / len(took):.1f} s each, longest {max(took):.1f} s")
