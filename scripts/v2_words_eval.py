"""How well a description in words fills in the form (src/v2/words.py). The expected answers were written before any model read them.

Usage: PYTHONPATH=. python scripts/v2_words_eval.py --set dev|check|short [--model qwen2.5:3b, or none]
Rooms not named in the expected answer are not said in the text, so the form must keep its lowest number. area None = not said.

Target, written on 26 December 2026 before any model read a sentence: with `--set check`, run once, at least 16 of the 20 descriptions
completely right and at least 90 % of the fields. If it is missed, the app does not offer the text box.

Target for `--set short`, written on 28 December 2026 before the code: run once without any language model (as on a public page), at least 17 of
the 20 completely right, and at most 1 wrong without a word about it on the page. With the language model for what the rules can't read, at least 18.

Target for `--set long`, written on 29 December 2026 before the code that finds doubtful answers, and before any model read the sentences. Run once with
the language model: at most 1 of the 20 is wrong and drawn all the same (instead of asking the person to check first), at least 12 of the 14 wishes
that can't be drawn are named on the page, and at most 6 descriptions that were read correctly are held back for nothing."""

import argparse
import json
import time

from src.v2.short import plain
from src.v2.words import CHOICES, FIELDS, MODELS, SQUARE_FOOT, WordsError, read, understood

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
SHORT = [  # what people type into a public page; written on 28 December 2026, before there was any code that reads "3+1"
    ("3+1, 110 m²", {"bedroom": 3}, 110),  # Turkish: 3 bedrooms and a living room
    ("2+1", {"bedroom": 2}, None),
    ("1+1, 55 m²", {"bedroom": 1}, 55),
    ("2+1 daire 85 m2 1 banyo", {"bedroom": 2, "bath": 1}, 85),
    ("3 + 1 120 metrekare, 2 banyo", {"bedroom": 3, "bath": 2}, 120),
    ("4+1 dubleks 180 m² garajlı", {"bedroom": 4, "garage": 1}, 180),
    ("1+0 stüdyo 35 m2", {"bedroom": None}, 35),
    ("2 bed 1 bath 70 m2", {"bedroom": 2, "bath": 1}, 70),
    ("2 bedrooms, 75 m²", {"bedroom": 2}, 75),
    ("80 m2 flat with 2 bedrooms, a dining room and a closet", {"bedroom": 2, "dining": 1, "closet": 1}, 80),
    ("three bedroom house, 120 square meters, two bathrooms, garage", {"bedroom": 3, "bath": 2, "garage": 1}, 120),
    ("home for a couple with two kids, 95 sqm", {"bedroom": 3}, 95),
    ("1 bedroom apartment 50m2", {"bedroom": 1}, 50),
    ("900 sq ft, 2 bedrooms, 2 baths", {"bedroom": 2, "bath": 2}, 900 * SQUARE_FOOT),
    ("90 m2, 2 yatak odası, 1 banyo, kiler", {"bedroom": 2, "bath": 1, "storage": 1}, 90),
    ("3+1 130 m² brüt, ebeveyn banyolu", {"bedroom": 3, "bath": None}, 130),
    ("5 bedrooms, 3 bathrooms, office, 190 m2", {"bedroom": 5, "bath": 3}, 190),
    ("a small cosy place for two, about 45 m2", {"bedroom": 1}, 45),
    ("house without garage, 4 bedrooms, 2 bathrooms, laundry room, 150 m2", {"bedroom": 4, "bath": 2, "utility": 1}, 150),
    ("3+1 daire, 2 banyo, giyinme odası, 140 m2", {"bedroom": 3, "bath": 2, "closet": 1}, 140),
]
LONG = [  # longer ones; the last part is what can't be drawn and has to be named on the page. An area as (low, high): anything between is right
    ("We are a family of five with three teenagers who each need a bedroom. Two bathrooms, a laundry room and a double garage would be great, around 160 m2.",
     {"bedroom": 4, "bath": 2, "utility": 1, "garage": 1}, 160, ()),
    ("Looking for an apartment of roughly 95 square metres with an open kitchen, three bedrooms and a balcony facing south.", {"bedroom": 3}, 95, ("open", "balcony", "south")),
    ("My partner and I both work from home, so we need two separate offices next to our bedroom. One bathroom is enough. 85 m²", {"bedroom": 3, "bath": 1}, 85, ("next",)),
    ("A two storey house with four bedrooms upstairs and a guest toilet downstairs, 150 m2, plus a bathroom upstairs", {"bedroom": 4, "bath": 2}, 150, ("upstairs",)),
    ("I want to rent out one room to a student, so two bedrooms, each with its own bathroom, and a shared kitchen. 78 sqm", {"bedroom": 2, "bath": 2}, 78, ()),
    ("Small cottage by the lake for weekends, sauna, fireplace, one bedroom, 45 m2", {"bedroom": 1}, 45, ("sauna", "fireplace")),
    ("Wheelchair friendly flat for an elderly woman with a carer who stays overnight, 70 m2, one large bathroom", {"bedroom": 2, "bath": 1}, 70, ("wheelchair",)),
    ("Dört kişilik bir aile için üç yatak odalı, iki banyolu, kilerli ve balkonlu bir ev arıyoruz, 125 m2", {"bedroom": 3, "bath": 2, "storage": 1}, 125, ("balkon",)),
    ("Ebeveyn banyosu ve giyinme odası olan 3+1 bir daire, toplam 2 banyo, 135 metrekare", {"bedroom": 3, "bath": 2, "closet": 1}, 135, ()),
    ("Maison de plain-pied avec trois chambres, deux salles de bain, un garage et une buanderie, 130 m2", {"bedroom": 3, "bath": 2, "garage": 1, "utility": 1}, 130, ()),
    ("Between 100 and 110 m2, 3 bedrooms, 1 bathroom and a separate WC, lots of storage", {"bedroom": 3, "bath": 2, "storage": None}, (100, 110), ()),
    ("No more than 60 m2 please, it is for one person, with a proper dining room and a walk-in closet", {"bedroom": 1, "dining": 1, "closet": 1}, 60, ()),
    ("We have twins who share a room and a baby on the way, 3 bedrooms, 2 baths, 110 m2", {"bedroom": 3, "bath": 2}, 110, ()),
    ("House for my parents and my grandmother, everyone on the ground floor, two bathrooms with walk-in showers, 105 m2", {"bedroom": 2, "bath": 2}, 105, ()),
    ("1200 square feet, open plan living and dining area, 3 beds, 2.5 baths", {"bedroom": 3, "bath": 3, "dining": None}, 1200 * SQUARE_FOOT, ("open plan",)),
    ("a loft without any walls except around the bathroom, 55 m2", {"bedroom": None, "bath": 1}, 55, ("walls",)),
    ("Four bedrooms, but one of them will be my study. Two bathrooms. 120 m2.", {"bedroom": 4, "bath": 2}, 120, ()),
    ("a 90 m2 home with high ceilings, big windows and a view of the garden, 2 bedrooms, storage for skis", {"bedroom": 2, "storage": 1}, 90, ("ceilings", "windows", "garden")),
    ("Ich suche ein Haus mit Keller, vier Schlafzimmern, zwei Bädern und einer Garage, etwa 145 Quadratmeter", {"bedroom": 4, "bath": 2, "garage": 1, "storage": 1}, 145, ()),
    ("guest room, office, master bedroom and two kids' rooms, 3 bathrooms, 2 closets, 175 m2", {"bedroom": 5, "bath": 3, "closet": 2}, 175, ()),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("dev", "check", "short", "long"), required=True)
    ap.add_argument("--model", default=MODELS[0], help="none: only what is read by rule, as on a page without a language model")
    a = ap.parse_args()
    fields = right = whole = silent = drawn_wrong = held = named = wishes = 0
    took = []
    rows = {"dev": DEV, "check": CHECK, "short": SHORT, "long": LONG}[a.set]
    for text, want, area, *unknown in rows:
        t = time.monotonic()
        try:
            got = understood(read(text, None if a.model == "none" else a.model), text, lambda w: (1000, 1000), (0, 1000))  # 1000 = "no size given"
        except WordsError as e:
            got = {"wish": dict.fromkeys(FIELDS.values()), "area": -1, "notes": [f"I did not understand: {e}"]}
        took.append(time.monotonic() - t)
        wrong = [f"{k}: {got['wish'][k]} not {w}" for k in FIELDS.values() for w in (want.get(k, CHOICES[k][0]),) if w is not None and got["wish"][k] != w]
        if not (area[0] <= got["area"] <= area[1] if isinstance(area, tuple) else abs(got["area"] - (area or 1000)) <= 1):
            wrong.append(f"area: {got['area']:.0f} not {area}")
        told = any("did not understand" in n or "not sure" in n for n in got["notes"])
        silent += bool(wrong) and not told
        ask_first = bool(got.get("check"))
        drawn_wrong, held = drawn_wrong + (bool(wrong) and not ask_first and got["area"] != -1), held + (not wrong and ask_first)
        missed = [w for w in (unknown[0] if unknown else ()) if plain(w) not in plain(" ".join(got["notes"]))]
        named, wishes = named + len(unknown[0] if unknown else ()) - len(missed), wishes + len(unknown[0] if unknown else ())
        n = len(FIELDS) + 1
        fields, right, whole = fields + n, right + n - len(wrong), whole + (not wrong)
        print("ok   " if not wrong else "WRONG", text[:80], "|", "; ".join(wrong), "|", " ".join(n for n in got["notes"] if "No size given" not in n), "| ASKS FIRST: " + "; ".join(got["check"]) if ask_first else "", f"| NOT NAMED: {missed}" if missed else "")
    print(f"wrong and drawn all the same: {drawn_wrong}; right but held back to check: {held}; wishes that can't be drawn and are named: {named} of {wishes}")
    print(f"{a.model}: {whole} of {len(rows)} descriptions completely right, {right} of {fields} fields, {silent} wrong without a warning; {sum(took) / len(took):.1f} s each, longest {max(took):.1f} s")
