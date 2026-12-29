"""What a description says that did not reach the form, and what is in the form without the text saying so.

A small language model fills in the form even when it guesses. Here its answer is compared with the text by rule, so that the page can name the
words that were not used, and ask the person to look at the form before anything is drawn when a number is doubtful."""

from __future__ import annotations

import re

from src.v2.short import NUMBERS, notation, plain

# parts of words that show that a text speaks of this, in letters without accents: English, Turkish, German, French, Spanish, Arabic
SAID = {
    "bedrooms": r"bed|sleep|yatak|schlaf|chambre|dormitor|habitacion|نوم|غرف",
    "bathrooms": r"bath|toilet|\bwc|shower|suite|restroom|lavator|banyo|tuvalet|\bbad|baeder|bader|dusch|bain|douche|toilettes|bano|aseo|حمام|مرحاض",
    "closets": r"closet|wardrobe|dressing|giyinme|gardirop|ankleide|kleiderschrank|vestidor|armario|خزان",
    "storage_rooms": r"stor(?:e|age|ing)|pantr|cellar|basement|kiler|depo|keller|abstell|cellier|\bcave|trastero|despensa|مخزن",
    "dining_rooms": r"dining|yemek|esszimmer|manger|comedor|طعام",
    "utility_rooms": r"utility|laundry|washing|camasir|waschk|hauswirtschaft|buanderie|lavadero|غسيل",
    "garages": r"garag|garaj|carport|cochera|كراج",
    "offices": r"office|study|studies|\bwork|calisma|ofis|buro|arbeitszimmer|bureau|despacho|estudio|مكتب",
    "guest_rooms": r"guest|misafir|gast|\bamis?\b|invite|huesped|invitad|ضيوف",
}
PEOPLE = (r"couple|partner|wife|husband|parent|mother|father|adult|person|people|famil|child|kid|bab(?:y|ies)|\bsons?\b|daughter|twin|teen|student|retired|grand|\bfor (?:me|us|two|one)\b|\bme\b|"
          r"\bi\b|\bwe\b|kisi|cift|aile|cocuk|bebek|paar|kind|enfant|personne|pareja|hijo|عائل|شخص|طفل|أطفال")
# words that ask for nothing by themselves
COMMON = set("""a able about above after again all along also always am an and any anyone anything apartment apartments approx approximately are area around as at be because bedroom bedrooms been being below best
 between but by can cosy cozy could did do does down each enough etc every everyone everybody everything feel few find flat flats for from get give go going good great had has have having he help her here him his home homes house houses how i
 if im in inside into is it its just keep kind kindly know large least let like little live living looking lot lots love make many may maybe me meters metres metre meter might more most much must my need needed needs new nice no not now
 of off ok okay on only or other our ours out over own perfect place places please plus possible preferably pretty probably property put quite rather really residence room rooms roughly say see set she should simple single size so some somebody someone
 something somewhere space square stay stays still such sure than thank thanks that the their them then there these they thing things think this those to together too total try two under unit up upto us use used very want wanted wants
 was way we well were what when where which while who whole will wish with within without would yes you your altogether big small roughly sized
 ama ait arada ariyorum ariyoruz az bana biraz biz bize bizim bu cok da daha de diye en ev evi gibi hem her icin ile istiyoruz kadar kucuk lazim lutfen mi nin olan olarak olmali olsa oda odali odasi sahip su toplam tum uygun var ve veya ya yani
 buyuk guzel ihtiyac ihtiyacim ihtiyacimiz
 """.split()) | set(NUMBERS)
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
_NUMBER = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)*(?!\w)")
_PART = re.compile(r"\b(?:one|two|either|both|some|half) of (?:them|which|these|those|the)\b|\binstead of\b|\bbiri(?:si)?\b|\bikisi\b|\bdavon\b|\bdont\b")
SIZE = "I am not sure about the size"
LANGUAGE = "I can't check my reading in this language"
COUNTS = ("bedrooms", "bathrooms", "closets", "storage_rooms", "dining_rooms", "utility_rooms", "garages")
CALLED = {"bedrooms": "bedrooms", "bathrooms": "bathrooms", "closets": "closets", "storage_rooms": "storage rooms", "dining_rooms": "dining rooms", "utility_rooms": "utility rooms",
          "garages": "garages", "offices": "offices", "guest_rooms": "guest rooms"}


def _known(word: str) -> bool:
    return word.split("'")[0] in COMMON or re.search("|".join([*SAID.values(), PEOPLE]), word) is not None


def unused(text: str, left: list[str], other=()) -> list[str]:
    """The words that had no effect, as they are in the text; words that stand together stay together ("open plan")."""
    out, end, named = [], None, plain(" ".join(map(str, other)))
    at = 0
    for piece in left:
        at = text.find(piece, at)
        for m in _WORD.finditer(piece):
            word = plain(m[0])
            if _known(word) or word.isdigit() or word in named:
                continue
            start = at + m.start()
            if end is not None and re.fullmatch(r"[\s-]*", text[end:start]):
                out[-1] = f"{out[-1]}{text[end:start]}{m[0]}"
            else:
                out.append(m[0])
            end = at + m.end()
        at += len(piece)
    return list(dict.fromkeys(out))


def reasons(text: str, answer: dict, by_rule: dict, left: list[str], guessed: bool) -> list[str]:
    """Why a person should look at the form first. `by_rule`: what the rules found; `left`: the words they do not know; `guessed`: did a language model answer?"""
    low, out = plain(text), []
    numbers = {float(n) for v in (*answer.values(), *by_rule.values()) if isinstance(v, (int, float)) and not isinstance(v, bool) for n in (v,)}
    for n in dict.fromkeys(m[0] for piece in left for m in _NUMBER.finditer(plain(piece))):
        value = float(re.sub(r"[.,]", "", n)) if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", n) else float(n.replace(",", ".")) if n.count(".") + n.count(",") < 2 else None
        if value not in numbers or not guessed:
            out.append(f"I did not use the number {n}")
    if m := _PART.search(low):
        out.append(f"“{text[m.start():m.end()]}” is easily misread")
    words = [w for piece in left for w in _WORD.findall(plain(piece))]
    if not guessed:
        counting = set(NUMBERS) - {"a", "an", "bir"}
        out += [f"I did not understand “{p}”" for p in left if plain(p) in counting or re.search("|".join([*SAID.values(), PEOPLE]), plain(p)) and plain(p) not in ("i", "we", "me")]
        if any(not _known(w) for w in words) and answer["bedrooms"] is None and not (answer["adults"] or answer["children"]):
            out.append("I found no bedrooms and no people")
        return list(dict.fromkeys(out))
    strange = sum(w.split("'")[0] not in COMMON for w in words if not w.isdigit())  # neither English nor Turkish, or a rare word
    if strange > 0.55 * sum(not w.isdigit() for w in _WORD.findall(low)):
        out.append(LANGUAGE)
    if by_rule.get("size") is not None and (answer.get("size"), answer.get("size_unit") or "m2") != (by_rule["size"], by_rule["size_unit"]):
        out.append(SIZE)
    certain = ("bedrooms", "offices", "guest_rooms") if notation(text) else ()  # "3+1" says it all
    for f, name in CALLED.items():
        if f in certain:
            continue
        said, rule = answer.get(f), by_rule.get(f)
        said = said if isinstance(said, int) and not isinstance(said, bool) else None
        if f in COUNTS and rule is not None and said != rule:
            out.append(f"I am not sure how many {name} you want")
        elif said and not re.search(SAID[f], low):
            out.append(f"you did not mention {name}")
        elif f in COUNTS[1:] and not said and rule is None and said != 0 and re.search(SAID[f], low):
            out.append(f"I am not sure how many {name} you want")
    if answer.get("bedrooms") is None and ((answer.get("adults") or 0) + (answer.get("children") or 0)) and not answer.get("offices") and not re.search(PEOPLE, low):
        out.append("you did not say who will live there")
    return list(dict.fromkeys(out))
