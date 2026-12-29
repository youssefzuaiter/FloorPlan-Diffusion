"""A description in words -> the form. The language model is replaced here; scripts/v2_words_eval.py measures the real one."""

import json

import pytest

from src.v2 import words

EMPTY = dict.fromkeys((*words.FIELDS, *words.PEOPLE)) | {"size": None, "size_unit": "m2", "other": []}
usual = lambda wish: (60, 90)


def read(text, **said):
    return words.understood(EMPTY | said, text, usual, (30, 190))


def test_what_is_said_goes_into_the_form_and_the_rest_stays_at_its_lowest():
    got = read("3 bedrooms, 2 bathrooms, garage, 130 m2", bedrooms=3, bathrooms=2, garages=1, size=130)
    assert got["wish"] == {"bedroom": 3, "bath": 2, "closet": 0, "storage": 0, "dining": 0, "utility": 0, "garage": 1}
    assert got["area"] == 130 and got["notes"] == []
    assert words.in_words(got) == "**3 bedrooms, 2 bathrooms and toilets, 1 garage, 130 m².**"


def test_bedrooms_are_counted_from_the_people_offices_and_guest_rooms():
    beds = lambda **said: read("somewhere to live", **said)["wish"]["bedroom"]
    assert beds(adults=2) == 1 and beds(adults=2, children=3) == 4 and beds(adults=3) == 2 and beds(children=1) == 1
    assert beds(bedrooms=3, adults=2, children=1) == 3  # what is asked for comes first
    assert beds(bedrooms=1, offices=1) == 2 and beds(adults=2, guest_rooms=1) == 2 and beds(offices=1) == 2
    assert "An office counts as a bedroom." in read("work", bedrooms=1, offices=1)["notes"]
    assert read("x", bedrooms=1, other=["home office", "sauna"])["notes"][-1] == "Not possible here: sauna."


def test_numbers_are_checked_and_the_person_is_told():
    got = read("8 bedrooms, 1,400 sq ft, a pool", bedrooms=8, size=1400, size_unit="sqft", other=["pool", " "])
    assert got["wish"]["bedroom"] == 5 and got["area"] == 130
    assert "more than the 5 possible" in got["notes"][0] and got["notes"][-1] == "Not possible here: pool."
    assert read("a palace of 900 m2", bedrooms=2, size=900)["area"] == 190 and "outside" in read("a palace of 900 m2", size=900)["notes"][-1]


def test_a_size_that_is_not_in_the_text_is_not_believed():
    got = read("two bedrooms please", bedrooms=2, size=75)
    assert got["area"] == 75 and "not sure about the size" in got["notes"][0]  # 75 = the middle of what is usual here, not the model's number
    assert read("a home of 82 m2", bedrooms=2, size=2)["area"] == 75  # "2" is only a part of "82"
    assert read("two bedrooms, 47.5 m2", bedrooms=2, size=47.5)["area"] == 48
    assert read("شقة ٨٥ متر", bedrooms=2, size=85)["area"] == 85 and "No size given" in read("a home", bedrooms=2)["notes"][0]


def test_a_size_after_another_number_is_believed():
    assert read("3+1 130 m2", bedrooms=3, size=130)["notes"] == [] and read("a home of 1 400 sq ft", size=1400, size_unit="sqft")["area"] == 130


def test_the_form_never_gets_a_home_that_is_too_small_to_choose():
    assert sum(read("an empty loft", bedrooms=0, bathrooms=0)["wish"].values()) >= 2


@pytest.mark.parametrize("answer", ({"adults": 1}, {"bedrooms": "three", "bathrooms": 1, "size": "big", "other": None}, {"bedrooms": True, "bathrooms": 1, "size": True, "other": [None]}, {"bedrooms": -4, "size": -3}))
def test_strange_answers_do_no_harm(answer):
    got = words.understood(answer, "a home", usual, (30, 190))
    assert all(low <= got["wish"][k] <= high for k, (low, high) in words.CHOICES.items()) and got["area"] == 75


def test_the_model_is_asked_locally_and_a_silent_one_gives_a_clear_message(monkeypatch):
    asked = []
    monkeypatch.setattr(words, "_call", lambda path, body=None, timeout=60: asked.append((path, body)) or {"message": {"content": json.dumps(EMPTY)}, "models": [{"name": "llama3.2:3b"}]})
    assert words.reader() == "llama3.2:3b" and words.ask("two bedrooms", "llama3.2:3b") == EMPTY
    assert asked[1][1]["messages"][-1] == {"role": "user", "content": "two bedrooms"} and asked[1][1]["options"]["temperature"] == 0
    assert words.SERVER.startswith("http://127.0.0.1")

    def silent(*a, **k):
        raise OSError("refused")
    monkeypatch.setattr(words, "_call", silent)
    assert words.reader() is None
    with pytest.raises(words.WordsError, match="by hand"):
        words.ask("two bedrooms", "llama3.2:3b")


def test_a_text_without_a_home_in_it_is_refused():
    nothing = {f: None for f in words.FIELDS} | {"adults": None, "children": None, "offices": None, "guest_rooms": None, "size": None, "size_unit": "m2"}
    for text, answer in (("what is the weather like tomorrow", {"other": ["weather"]}), ("hello", {"other": []}), ("a big one", {"size": "big", "bedrooms": True})):
        with pytest.raises(words.WordsError, match="no rooms, people or size"):
            words.understood(nothing | answer, text, lambda wish: (40, 60), (25, 190))
    for text, answer in (("a flat for two", {"adults": 2}), ("one bedroom", {"bedrooms": 1}), ("60 m2", {"size": 60})):
        assert words.understood(nothing | answer, text, lambda wish: (40, 60), (25, 190))["wish"]["bedroom"] == 1


def test_in_a_given_building_the_size_comes_from_the_building():
    for text, said in (("two bedrooms", {}), ("two bedrooms, 300 m2", {"size": 300})):  # also when the text has a size
        got = words.understood(EMPTY | {"bedrooms": 2} | said, text, usual, (30, 190), own_building=True)
        assert got["area"] is None and words.in_words(got) == "**2 bedrooms, 1 bathroom or toilet.** The size comes from your building."


# ---------------------------------------------------------------------------------------------- short descriptions, read by rule

def by_rule(text):
    """What the page says without any language model."""
    return words.understood(words.read(text, None), text, usual, (30, 190))


@pytest.mark.parametrize("text, bedrooms", (("3+1", 3), ("2+1", 2), ("1+1 daire", 1), ("3 + 1, 110 m²", 3), ("3+1'lik ev", 3), ("3,5+1", 3), ("4+2", 4)))
def test_turkish_notation_first_the_bedrooms_then_the_living_room(text, bedrooms):
    assert by_rule(text)["wish"]["bedroom"] == bedrooms


def test_what_the_notation_asks_for_and_cannot_be_drawn_is_said():
    assert any("one living room" in n for n in by_rule("4+2")["notes"]) and any("half room" in n for n in by_rule("3,5+1")["notes"])
    assert by_rule("3+1")["notes"] == [n for n in by_rule("3+1")["notes"] if "No size given" in n]
    assert any("inside" in n for n in by_rule("3+1 130 m² brüt")["notes"]) and by_rule("3+1 130 m² net")["notes"] == []


def test_a_plus_that_is_not_the_notation():
    assert words.notation("2+1 children") is None and words.notation("2 + 1 bathroom") is None and words.notation("+90 532 1+1111") is None


@pytest.mark.parametrize("text, wish, area", (
    ("2 bedrooms, 1 bathroom, 75 m²", {"bedroom": 2, "bath": 1}, 75),
    ("three bedrooms, two baths, garage, 130 square metres", {"bedroom": 3, "bath": 2, "garage": 1}, 130),
    ("An 80 m2 home for a couple with one child, one bathroom and a closet", {"bedroom": 2, "bath": 1, "closet": 1}, 80),
    ("a flat of about 90 m² for a couple with two children, two bathrooms and a storage room", {"bedroom": 3, "bath": 2, "storage": 1}, 90),
    ("2 yatak odalı 1 banyolu daire, 85 metrekare", {"bedroom": 2, "bath": 1}, 85),
    ("2 YATAK ODASI, KİLER, ÇAMAŞIR ODASI 90 M2", {"bedroom": 2, "storage": 1, "utility": 1}, 90),
    ("4 bedrooms and no garage", {"bedroom": 4}, 75),
    ("2 bedrooms and a home office, 1,400 sq ft", {"bedroom": 3}, 130)))
def test_plain_short_descriptions_need_no_language_model(text, wish, area):
    got = by_rule(text)
    assert got["wish"] == {k: low for k, (low, _) in words.CHOICES.items()} | wish and got["area"] == area
    assert not any("understand" in n for n in got["notes"])


def test_words_it_does_not_know_go_to_the_language_model_or_are_named_on_the_page(monkeypatch):
    asked = []
    monkeypatch.setattr(words, "ask", lambda text, model: asked.append(text) or EMPTY | {"bedrooms": 4, "guest_rooms": 1, "size": 120})
    assert words.read("2 bedrooms, 75 m2", "some model")["bedrooms"] == 2 and asked == []
    got = words.understood(words.read("3+1 ev, ebeveyn banyolu, 120 m2", "some model"), "3+1 ev, ebeveyn banyolu, 120 m2", usual, (30, 190))
    assert len(asked) == 1 and got["wish"]["bedroom"] == 3  # the notation is certain, whatever the model makes of it
    assert not any("bedrooms" in c for c in got["check"])
    note = by_rule("2 bedrooms with a view of the sea, 75 m2")["notes"]
    assert note[-1] == "I did not understand: “view”, “sea”."


def test_a_room_without_a_clear_number_is_not_guessed():
    assert "“closets”" in " ".join(by_rule("2 bedrooms and lots of closets")["check"])
    with pytest.raises(words.WordsError, match="no rooms, people or size"):
        by_rule("what is the weather like tomorrow")


def test_a_plain_description_is_drawn_without_asking():
    for text in ("3+1, 110 m²", "2 bedrooms, 2 bathrooms, 80 m2", "home for a couple with two kids, 95 sqm", "2 bedrooms with a view, 75 m2"):
        assert by_rule(text)["check"] == [], text
    assert by_rule("2 bedrooms with a view, 75 m2")["ignored"] and not by_rule("2 bedrooms, 75 m2")["ignored"]


@pytest.mark.parametrize("text, said, why", (
    ("two bedrooms for us and my mother, 80 m2, cosy", {"bedrooms": 2, "bathrooms": 2, "size": 80}, "you did not mention bathrooms"),  # made up
    ("two bedrooms and 2 baths near the sea, 80 m2", {"bedrooms": 2, "bathrooms": 1, "size": 80}, "how many bathrooms"),  # not what is written
    ("a house by the sea with two bedrooms and a garage, 80 m2", {"bedrooms": 2, "size": 80}, "how many garages"),  # left out
    ("four bedrooms, one of them is my study, 120 m2", {"bedrooms": 4, "offices": 1, "size": 120}, "easily misread"),
    ("between 90 and 110 m2, two bedrooms, sunny", {"bedrooms": 2, "size": 110}, "the number 90"),
    ("Дом с двумя спальнями и большим садом, 85", {"bedrooms": 2, "size": 85}, "this language"),
    ("sunny home with two bedrooms, 75 m2", {"bedrooms": 2, "size": 70}, "size"),
    ("sunny home with two bedrooms, 75 m2", {"bedrooms": 2}, "size"),  # left out
))
def test_doubtful_answers_of_the_language_model_are_shown_first(monkeypatch, text, said, why):
    monkeypatch.setattr(words, "ask", lambda *_: EMPTY | said)
    got = words.understood(words.read(text, "some model"), text, usual, (30, 190))
    assert any(why in c for c in got["check"]), got["check"]


def test_every_word_without_effect_is_named(monkeypatch):
    monkeypatch.setattr(words, "ask", lambda *_: EMPTY | {"bedrooms": 2, "size": 75, "other": ["balcony", "open plan kitchen"]})
    text = "I would like two bedrooms, an open plan kitchen, a balcony and high ceilings, 75 m2"
    got = words.understood(words.read(text, "some model"), text, usual, (30, 190))
    assert got["check"] == [] and got["ignored"]
    assert "Not possible here: balcony." in got["notes"] and "I did not understand: “open plan”, “high ceilings”." in got["notes"]


def test_a_half_bathroom_is_a_toilet():
    got = by_rule("3 beds, 2.5 baths, 110 m2")
    assert got["wish"]["bath"] == 3 and got["check"] == []
