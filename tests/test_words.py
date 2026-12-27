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
