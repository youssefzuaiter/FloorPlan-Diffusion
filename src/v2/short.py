"""Reads short descriptions by rule, without a language model: "3+1, 110 m²", "2 bedrooms, a closet, 75 sqm", "2 yatak odası, kiler".

English and Turkish. Every word has to be known: what is left over is returned too, so that nothing is misread in silence. The answer
has the same fields as the language model's (src/v2/words.py)."""

from __future__ import annotations

import re
import unicodedata

NUMBERS = {w: n for n, ws in enumerate(("", "a an one single bir tek", "two iki double", "three uc", "four dort", "five bes", "six alti")) for w in ws.split()}
_N = rf"(?P<n>\d{{1,2}}|{'|'.join(sorted(NUMBERS, key=len, reverse=True))})"
_ROOMS = {  # one or several of them, in letters without accents
    "bedrooms": (r"bed ?rooms?|beds?|yatak oda(?:si|li)", r"bed ?rooms|beds"),
    "bathrooms": (r"bath ?rooms?|baths?|toilets?|wcs?|banyo(?:lu|su)?|tuvalet(?:li|i)?", r"bath ?rooms|baths|toilets|wcs"),
    "closets": (r"closets?|giyinme oda(?:si|li)", r"closets"),
    "storage_rooms": (r"storage(?: rooms?)?|storerooms?|pantry|pantries|kiler(?:li|i)?|depo(?:lu|su)?", r"storage rooms|storerooms|pantries"),
    "dining_rooms": (r"dining rooms?|yemek oda(?:si|li)", r"dining rooms"),
    "utility_rooms": (r"utility(?: rooms?)?|laundry(?: rooms?)?|camasir oda(?:si|li)", r"utility rooms|laundry rooms"),
    "garages": (r"garages?|garaj(?:li|i)?", r"garages"),
    "offices": (r"(?:home )?offices?|study|studies|calisma oda(?:si|li)", r"(?:home )?offices|studies"),
    "guest_rooms": (r"guest rooms?|misafir oda(?:si|li)", r"guest rooms"),
    "children": (r"child(?:ren)?|kids?|bab(?:y|ies)|cocuk(?:lu)?", r"children|kids|babies"),
    "adults": (r"adults?|yetiskin", r"adults"),
}
_ROOM = "|".join(f"(?P<{f}>{one})" for f, (one, _) in _ROOMS.items())
_PLUS = re.compile(r"(?<![\d.,+])(?P<rooms>\d)(?P<half>[.,]5)?\s?\+\s?(?P<living>[0-3])(?![\d.,]*\d)(?:'?l[iu]k)?(?!\s*(?:" + _ROOM.replace("?P<", "?P<not_") + r"|kisi|people|persons?)\b)")
_SIZE = re.compile(r"(?P<size>\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d{1,2})?)\s?(?:(?P<m>m2|m\^2|sqm|sq\.? ?m|square met(?:er|re)s?|metrekare(?:lik)?)|(?P<ft>sq\.? ?ft|square f(?:oo|ee)t))(?!\w)")
_COUNT = re.compile(rf"(?:{_N}\s)?(?:{_ROOM})(?!\w)")
_HALF = re.compile(r"(?P<n>\d)[.,]5\s(?:bath ?rooms?|baths?)(?!\w)")  # "2.5 baths": two bathrooms and a toilet
_NONE = re.compile(rf"(?:no|without(?: an?)?)\s(?:{_ROOM})(?!\w)")
_COUPLE = re.compile(r"(?:(?:a|one|bir)\s)?(?:couple|cift)(?!\w)")
_GROSS = re.compile(r"(?:brut|gross)(?!\w)")
_SKIP = re.compile(r"(?:a|an|the|for|with|and|of|about|around|approximately|approx|roughly|ca|plus|home|house|flat|apartment|family|studio|studyo|place|please|i|we|want|need|would|like|to|have|"
                   r"daire(?:si)?|ev|konut|icin|ve|ile|bir|yaklasik|olsun|istiyorum|net|living room|kitchen|hall|salon|mutfak)(?!\w)")
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")


def plain(text: str) -> str:
    """Small letters without accents, one for each character of the text: "Çamaşır odası, 90 m²" -> "camasir odasi, 90 m2"."""
    def one(c: str) -> str:
        c = {"ı": "i", "’": "'"}.get(c, c)
        bare = "".join(x for x in unicodedata.normalize("NFKD", c) if not unicodedata.combining(x)).lower()
        return bare if len(bare) == 1 else " " if c.isspace() else c
    return "".join(map(one, text))


def notation(text: str) -> dict | None:
    """The Turkish "3+1": three bedrooms and one living room. None when the text has nothing like it."""
    m = _PLUS.search(plain(text))
    if m is None:
        return None
    notes = [*(["The half room isn't drawn."] if m["half"] else []), *(["Every home here has one living room."] if int(m["living"]) > 1 else [])]
    return {"bedrooms": int(m["rooms"]), "offices": None, "guest_rooms": None, "notes": notes}  # an office or guest room is one of the three


def by_rule(text: str) -> tuple[dict, list[str]]:
    """What the text asks for, and the words that are not understood."""
    low, at, left = plain(text), 0, []
    answer = dict.fromkeys(_ROOMS) | {"size": None, "size_unit": "m2", "other": [], "notes": []}
    plus = notation(text)
    while at < len(low):
        if m := _PLUS.match(low, at):
            pass
        elif m := _SIZE.match(low, at):
            raw = m["size"]
            size = float(re.sub(r"[.,]", "", raw) if re.fullmatch(r"\d{1,3}([.,]\d{3})+", raw) else raw.replace(",", "."))
            if answer["size"] is not None and answer["size"] != size:
                left.append(text[at:m.end()])  # two sizes: which one?
            else:
                answer |= {"size": size, "size_unit": "sqft" if m["ft"] else "m2"}
        elif m := _NONE.match(low, at):
            answer[next(f for f in _ROOMS if m[f])] = 0
        elif m := _HALF.match(low, at):
            answer["bathrooms"] = (answer["bathrooms"] or 0) + int(m["n"]) + 1
            answer["notes"].append("A half bathroom is a toilet.")
        elif m := _COUPLE.match(low, at):
            answer["adults"] = (answer["adults"] or 0) + 2
        elif m := _COUNT.match(low, at):
            field = next(f for f in _ROOMS if m[f])
            if m["n"] is None and re.fullmatch(_ROOMS[field][1], m[field]):
                left.append(text[at:m.end()])  # "closets": how many?
            else:
                n = 1 if m["n"] is None else int(m["n"]) if m["n"].isdigit() else NUMBERS[m["n"]]
                answer[field] = (answer[field] or 0) + n
        elif m := _GROSS.match(low, at):
            answer["notes"].append("The size here is the area inside the walls, so a gross size gives a larger home than you may expect.")
        elif m := _SKIP.match(low, at):
            pass
        elif m := _WORD.match(low, at):
            left.append(text[at:m.end()])
        at = m.end() if m else at + 1
    return answer | ({} if plus is None else plus | {"notes": plus["notes"] + answer["notes"]}), left
