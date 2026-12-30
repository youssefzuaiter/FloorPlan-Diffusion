"""Weights that are fetched on the first start. Nothing here touches the internet: the "server" is a folder."""

import hashlib
import json

import pytest

import app_v2
from src.v2 import weights


@pytest.fixture
def server(tmp_path, monkeypatch):
    there = tmp_path / "server"
    there.mkdir()
    files = {}
    for name in ("rooms.pt", "outline.pt", "keep.pt", "room_lists.jsonl"):
        data = f"the content of {name}".encode() * 1000
        (there / name).write_bytes(data)
        files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    (tmp_path / "files.json").write_text(json.dumps(files))
    monkeypatch.setattr(weights, "FILES", tmp_path / "files.json")
    monkeypatch.setenv("FLOORPLAN_FILES", there.as_uri())
    return there


def test_everything_is_fetched_once(server, tmp_path, capsys):
    got = weights.fetch(tmp_path / "w")
    assert {n: p.read_bytes() for n, p in got.items()} == {p.name: p.read_bytes() for p in server.iterdir()}
    assert "not for commercial use" in capsys.readouterr().out
    for p in server.iterdir():
        p.unlink()  # the second start needs no server
    assert weights.fetch(tmp_path / "w") == got and capsys.readouterr().out == ""


def test_a_wrong_file_is_never_used(server, tmp_path):
    (server / "keep.pt").write_bytes(b"something else")
    with pytest.raises(weights.FetchError, match="keep.pt"):
        weights.fetch(tmp_path / "w")
    assert not (tmp_path / "w" / "keep.pt").exists() and (tmp_path / "w" / "rooms.pt").exists()
    assert [p.name for p in (tmp_path / "w").iterdir() if p.suffix == ".part"] == []


def test_half_a_file_from_an_interrupted_start_is_fetched_again(server, tmp_path):
    (tmp_path / "w").mkdir()
    (tmp_path / "w" / "rooms.pt").write_bytes(b"half")
    assert weights.fetch(tmp_path / "w")["rooms.pt"].read_bytes() == (server / "rooms.pt").read_bytes()


def test_no_connection_gives_a_clear_message(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FLOORPLAN_FILES", (tmp_path / "nowhere").as_uri())
    with pytest.raises(weights.FetchError, match="could not be downloaded"):
        weights.fetch(tmp_path / "w")


def test_the_app_only_fetches_what_is_not_on_this_computer(server, tmp_path, monkeypatch):
    here = tmp_path / "own.pt"
    here.touch()
    monkeypatch.setattr(app_v2, "WEIGHTS_DIR", tmp_path / "w")
    for name in ("DEFAULT_CKPT", "OUTLINE_CKPT", "KEEP_CKPT", "FLOORS"):
        monkeypatch.setattr(app_v2, name, here)
    assert set(app_v2.own_or_fetched().values()) == {here} and not (tmp_path / "w").exists()
    monkeypatch.setattr(app_v2, "FLOORS", tmp_path / "no floors")
    got = app_v2.own_or_fetched()
    assert got["ckpt"] == here and got["floors"] == tmp_path / "w" / "room_lists.jsonl"
    assert [p.name for p in (tmp_path / "w").iterdir()] == ["room_lists.jsonl"]  # not the weights that are here already


def test_the_published_room_lists_give_the_same_plans_and_no_drawings():
    from scripts.v2_make_space import lists_only
    home = {"plan": "p", "floor": "1", "split": "train", "area_m2": 57.349999999999994, "outline": [[0.1, 0.2]],
            "rooms": [{"group": 1, "type": "LivingRoom", "area_m2": 22.0912345, "corners": [[0.1, 0.2], [0.3, 0.2], [0.3, 0.4], [0.1, 0.4]]}]}
    got = json.loads(json.dumps(lists_only(home)))
    assert got["area_m2"] == home["area_m2"] and got["rooms"][0]["area_m2"] == 22.0912345  # rounding them gives other plans for the same seed
    assert got["rooms"][0]["corners"] == [[0, 0]] * 4 and "outline" not in got


def test_the_connection_is_checked_with_certificates_that_are_always_there(monkeypatch, tmp_path):
    """Python from python.org finds no certificates on a new Mac: the first start failed there."""
    import ssl
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "none.pem"))
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))
    assert not ssl.create_default_context().get_ca_certs()
    context = weights._trusted()
    assert len(context.get_ca_certs()) > 50 and context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
