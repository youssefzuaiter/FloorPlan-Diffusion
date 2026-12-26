"""Fill in the form from a description in plain words ("a flat for two with a home office, about 70 m²").

A small language model on this computer (Ollama) reads the text; nothing is sent anywhere. It only fills in the form: the
person sees what was understood and corrects it before anything is drawn. Numbers are checked here, never taken on trust."""

from __future__ import annotations

import json
import re
import unicodedata
import urllib.request

from src.v2.sample import ChosenRoomsSampler

SERVER = "http://127.0.0.1:11434"
MODELS = ("qwen2.5:3b", "llama3.2:3b")  # the first one that is installed
SQUARE_FOOT = 0.092903
CHOICES = ChosenRoomsSampler.CHOICES
FIELDS = {"bedrooms": "bedroom", "bathrooms": "bath", "closets": "closet", "storage_rooms": "storage", "dining_rooms": "dining", "utility_rooms": "utility", "garages": "garage"}
NAMES = {"bedroom": ("bedroom", "bedrooms"), "bath": ("bathroom or toilet", "bathrooms and toilets"), "closet": ("closet", "closets"), "storage": ("storage room", "storage rooms"),
         "dining": ("dining room", "dining rooms"), "utility": ("utility room", "utility rooms"), "garage": ("garage", "garages")}

RULES = """You read a description of a home and fill in a form. Answer with JSON only.

Fields: bedrooms, bathrooms, closets, storage_rooms, dining_rooms, utility_rooms, garages: how many, or null when the text does not say or suggest anything about them.
size: the number for the floor area, or null when no area is given. size_unit: "m2" or "sqft".
other: things that were asked for but have no field, such as "balcony" or "pool". Leave it empty when there are none.

- Never make up a number. Only fill in what the text says or clearly suggests.
- Every home gets a living room, a kitchen and a hall anyway. Never put them in "other".
- A couple shares one bedroom. Each child, guest room, home office or study is one more bedroom.
- A toilet, WC, shower room or en-suite counts as a bathroom. A laundry room is a utility room. A walk-in wardrobe is a closet. A pantry or cellar is a storage room.
- "No garage" means garages: 0.
- The text can be in any language."""
EXAMPLES = (
    ("We are a couple with one kid, looking for something around 85 square metres with two bathrooms and a balcony.",
     {"bedrooms": 2, "bathrooms": 2, "closets": None, "storage_rooms": None, "dining_rooms": None, "utility_rooms": None, "garages": None, "size": 85, "size_unit": "m2", "other": ["balcony"]}),
    ("4 bedroom house, 1500 sq ft, garage, laundry room, no dining room",
     {"bedrooms": 4, "bathrooms": None, "closets": None, "storage_rooms": None, "dining_rooms": 0, "utility_rooms": 1, "garages": 1, "size": 1500, "size_unit": "sqft", "other": []}),
)
_COUNT = {"type": ["integer", "null"]}
SCHEMA = {"type": "object", "properties": {f: _COUNT for f in FIELDS} | {"size": {"type": ["number", "null"]}, "size_unit": {"type": "string", "enum": ["m2", "sqft"]},
                                                                      "other": {"type": "array", "items": {"type": "string"}}},
          "required": [*FIELDS, "size", "size_unit", "other"]}


class WordsError(RuntimeError):
    """The description could not be read. The message is written for the person who typed it."""


def _call(path: str, body: dict | None = None, timeout: float = 60) -> dict:
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(SERVER + path, data, {"Content-Type": "application/json"}), timeout=timeout) as r:
        return json.load(r)


def reader() -> str | None:
    """The language model to use, or None when there is none on this computer."""
    try:
        have = {m["name"] for m in _call("/api/tags", timeout=1.5)["models"]}
    except (OSError, ValueError, KeyError):
        return None
    return next((m for m in MODELS if m in have), None)


def ask(text: str, model: str) -> dict:
    chat = [{"role": "system", "content": RULES}]
    for said, answer in EXAMPLES:
        chat += [{"role": "user", "content": said}, {"role": "assistant", "content": json.dumps(answer)}]
    body = {"model": model, "messages": [*chat, {"role": "user", "content": text}], "format": SCHEMA, "stream": False, "keep_alive": "5m", "options": {"temperature": 0, "seed": 1, "num_ctx": 4096}}
    try:
        return json.loads(_call("/api/chat", body)["message"]["content"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise WordsError("The language model on this computer didn't answer. Fill in the form by hand, or try again.") from e


def _has_number(text: str, value: float) -> bool:
    """Is this number written in the text? "1,400" counts as 1400, digits of other scripts count, the 2 of "m2" doesn't."""
    plain = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
    plain = re.sub(r"(?<=\d)[., ](?=\d{3}\b)", "", plain).replace(",", ".")
    return re.search(rf"(?<![\w.]){re.escape(f'{value:g}')}(?!\.?\d)", plain) is not None


def understood(answer: dict, text: str, usual_area, area_range: tuple[float, float]) -> dict:
    """The model's answer -> {"wish": rooms, "area": m², "notes": what the person should know}. `usual_area(wish)` = (low, high)."""
    notes, wish = [], {}
    whole = lambda v: v if isinstance(v, int) and not isinstance(v, bool) else None
    for field, kind in FIELDS.items():
        low, high = CHOICES[kind]
        said = whole(answer.get(field))
        wish[kind] = min(max(said if said is not None else low, low), high)
        if said is not None and said > high:
            notes.append(f"{said} {NAMES[kind][said != 1]} is more than the {high} possible here.")
    if sum(wish.values()) < 2:  # the smallest home that can be chosen
        wish["bedroom"] = 1
        notes.append("One bedroom is the smallest home this can draw room by room.") if whole(answer.get("bedrooms")) == 0 else None
    size = answer.get("size")
    size = float(size) if isinstance(size, (int, float)) and not isinstance(size, bool) and size > 0 else None
    why = "No size given"
    if size is not None and not _has_number(text, size):
        size, why = None, "I am not sure about the size"  # numbers that are not in the text are often made up
    if size is None:
        area = sum(usual_area(wish)) / 2
        notes.append(f"{why}, so I took {area:.0f} m², which is usual for these rooms.")
    else:
        area = size * (SQUARE_FOOT if answer.get("size_unit") == "sqft" else 1)
        if not area_range[0] <= area <= area_range[1]:
            notes.append(f"{area:.0f} m² is outside the {area_range[0]:.0f} to {area_range[1]:.0f} m² possible here.")
    other = [str(o).strip() for o in answer.get("other") or [] if str(o).strip()][:5]
    if other:
        notes.append(f"Not possible here: {', '.join(other)}.")
    return {"wish": wish, "area": float(round(min(max(area, area_range[0]), area_range[1]))), "notes": notes}


def in_words(found: dict) -> str:
    """"**2 bedrooms, 1 bathroom, 85 m².** No size given …" """
    rooms = [f"{n} {NAMES[k][n != 1]}" for k, n in found["wish"].items() if n]
    return f"**{', '.join(rooms)}, {found['area']:.0f} m².** {' '.join(found['notes'])}".strip()
