import json
from argparse import ArgumentTypeError
from datetime import timedelta

import pytest
from conftest import URI
from graphs import DeltaState, chat, config

from langgraph_trim.cli import main, parse_age, size


@pytest.fixture
def run(db, saver, monkeypatch, capsys):
    monkeypatch.setenv("MONGODB_URI", URI)
    for thread, state in (("plain", None), ("delta", DeltaState)):
        graph = chat(saver, state) if state else chat(saver)
        for turn in range(3):
            graph.invoke({"log": [str(turn)]}, config(thread))

    def call(command, *args):
        code = main([command, "--db", db.name, *args])
        return code, capsys.readouterr()

    return call


def test_report(run, db):
    count = db.checkpoints.count_documents({})
    code, output = run("report")
    assert code == 0
    assert "2 threads, 18 checkpoints" in output.out
    assert "delta, never trimmed" in output.out
    assert db.checkpoints.count_documents({}) == count


def test_clean_previews_then_deletes(run, db):
    code, output = run("clean", "--keep", "2")
    assert code == 0
    assert "Would delete 7 of 18 checkpoints" in output.out and "--yes" in output.out
    assert db.checkpoints.count_documents({}) == 18
    code, output = run("clean", "--keep", "2", "--yes")
    assert code == 0
    assert "Deleted 7 checkpoints" in output.out and "DeltaChannel" in output.out
    assert db.checkpoints.count_documents({}) == 11


def test_json_output(run):
    _, output = run("report", "--json", "--top", "1")
    data = json.loads(output.out)
    assert data["totals"]["checkpoints"] == 18 and len(data["biggest_threads"]) == 1
    _, output = run("clean", "--keep", "1", "--thread", "plain", "--json")
    assert json.loads(output.out)["remove_checkpoints"] == 8


def test_wrong_collection(run):
    code, output = run("report", "--checkpoints", "nope")
    assert code == 2 and "No collection 'nope'" in output.err


def test_missing_connection_string(monkeypatch, capsys):
    monkeypatch.delenv("MONGODB_URI", raising=False)
    assert main(["report"]) == 2
    assert "MONGODB_URI" in capsys.readouterr().err


@pytest.mark.parametrize(
    "uri",
    [
        "mongodb://someone:s3cretpass@127.0.0.1:27117/?serverSelectionTimeoutMS=2000",
        "mongodb://someone:s3cret@pass@127.0.0.1:27117",
        "mongo://someone:s3cretpass@127.0.0.1",
    ],
    ids=["wrong login", "badly written", "wrong scheme"],
)
def test_errors_never_show_the_password(monkeypatch, capsys, uri):
    monkeypatch.setenv("MONGODB_URI", uri)
    assert main(["report"]) == 1
    output = capsys.readouterr()
    assert "s3cret" not in output.out + output.err
    assert "Traceback" not in output.err


@pytest.mark.parametrize("args", [[], ["--keep", "0"], ["--keep", "x"]])
def test_clean_needs_a_real_keep(args):
    with pytest.raises(SystemExit) as stop:
        main(["clean", *args])
    assert stop.value.code == 2


def test_parse_age():
    assert parse_age("7d") == timedelta(days=7)
    assert parse_age("30M") == timedelta(minutes=30)
    for bad in ("", "7", "d", "-1d", "1.5h", "99999999999d"):
        with pytest.raises(ArgumentTypeError):
            parse_age(bad)


def test_size():
    assert [size(n) for n in (0, 1023, 1536, 5 * 1024**2, 3 * 1024**3)] == [
        "0 B",
        "1023 B",
        "1.5 KB",
        "5.0 MB",
        "3.0 GB",
    ]
