from datetime import UTC, datetime, timedelta
from threading import Event, Thread

import pytest
from graphs import DeltaState, approval, chat, config, nested
from langgraph.checkpoint.base.id import uuid6
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.types import Command

from langgraph_trim import CollectionNotFound, plan, trim
from langgraph_trim.core import checkpoint_time


def talk(graph, thread, turns):
    for turn in range(turns):
        graph.invoke({"log": [f"message {turn}"]}, config(thread))


def ids(db, thread, ns=""):
    query = {"thread_id": thread, "checkpoint_ns": ns}
    return [d["checkpoint_id"] for d in db.checkpoints.find(query).sort("checkpoint_id", -1)]


def namespaces(db, thread):
    return set(db.checkpoints.distinct("checkpoint_ns", {"thread_id": thread}))


def everything(db):
    return {
        name: sorted(map(repr, db[name].find({}, {"_id": 0})))
        for name in ("checkpoints", "checkpoint_writes")
    }


def orphan_writes(db):
    known = {
        (d["thread_id"], d["checkpoint_ns"], d["checkpoint_id"]) for d in db.checkpoints.find()
    }
    return [
        d
        for d in db.checkpoint_writes.find()
        if (d["thread_id"], d["checkpoint_ns"], d["checkpoint_id"]) not in known
    ]


def test_preview_is_the_default_and_changes_nothing(db, saver):
    talk(chat(saver), "a", 3)
    before = everything(db)
    result = trim(db)
    assert result.dry_run and result.remove_checkpoints > 0
    assert result.deleted_checkpoints == result.deleted_writes == 0
    assert everything(db) == before


def test_keeps_the_newest_and_removes_their_writes(db, saver):
    talk(chat(saver), "a", 4)
    newest = ids(db, "a")[:3]
    before = trim(db, keep=3)
    result = trim(db, keep=3, dry_run=False)
    assert ids(db, "a") == newest
    assert result.deleted_checkpoints == before.remove_checkpoints == before.checkpoints - 3
    assert result.deleted_writes == before.remove_writes > 0
    assert orphan_writes(db) == []


def test_reported_bytes_match_the_documents(db, saver):
    talk(chat(saver), "a", 3)

    def stored():
        pipeline = [{"$group": {"_id": None, "n": {"$sum": {"$bsonSize": "$$ROOT"}}}}]
        return sum(
            row["n"]
            for c in ("checkpoints", "checkpoint_writes")
            for row in db[c].aggregate(pipeline)
        )

    before = stored()
    result = trim(db, dry_run=False)
    assert result.bytes == before
    assert result.remove_bytes == before - stored()


def test_second_run_finds_nothing(db, saver):
    talk(chat(saver), "a", 3)
    trim(db, dry_run=False)
    again = trim(db, dry_run=False)
    assert again.checkpoints == 1
    assert again.remove_checkpoints == again.deleted_checkpoints == again.deleted_writes == 0


def test_conversation_continues_as_if_never_trimmed(db, saver):
    graph = chat(saver)
    for thread in ("trimmed", "untouched"):
        talk(graph, thread, 3)
    trim(db, threads=["trimmed"], dry_run=False)
    assert len(ids(db, "trimmed")) == 1
    for thread in ("trimmed", "untouched"):
        talk(graph, thread, 2)
    assert graph.get_state(config("trimmed")).values == graph.get_state(config("untouched")).values


def test_paused_agent_resumes(db, saver):
    graph = approval(saver)
    graph.invoke({"log": ["start"]}, config("a"))
    trim(db, finished_subgraphs=True, dry_run=False)
    assert graph.get_state(config("a")).next == ("ask",)
    result = graph.invoke(Command(resume="yes"), config("a"))
    assert result["log"] == ["start", "worked", "answer yes", "finished"]


@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("child_memory", [None, True])
def test_agent_paused_inside_a_subgraph_resumes(db, saver, depth, child_memory):
    graph = nested(saver, depth, child_memory)
    for thread in ("trimmed", "untouched"):
        graph.invoke({"log": ["start"]}, config(thread))
    trim(db, threads=["trimmed"], finished_subgraphs=True, dry_run=False)
    results = [
        graph.invoke(Command(resume="yes"), config(thread)) for thread in ("trimmed", "untouched")
    ]
    assert results[0] == results[1]
    assert "answer yes" in results[0]["log"]


def finish_nested_run(graph, thread):
    graph.invoke({"log": ["start"]}, config(thread))
    graph.invoke(Command(resume="yes"), config(thread))


def test_finished_subgraphs_go_only_when_asked(db, saver):
    graph = nested(saver, depth=2)
    finish_nested_run(graph, "a")
    trim(db, dry_run=False)
    assert len(namespaces(db, "a")) == 3
    state = graph.get_state(config("a"))
    trim(db, finished_subgraphs=True, dry_run=False)
    assert namespaces(db, "a") == {""}
    assert orphan_writes(db) == []
    assert graph.get_state(config("a")).values == state.values
    finish_nested_run(graph, "a")


def test_subgraph_with_its_own_memory_is_kept(db, saver):
    graph = nested(saver, child_memory=True)
    for thread in ("trimmed", "untouched"):
        finish_nested_run(graph, thread)
    trim(db, threads=["trimmed"], finished_subgraphs=True, dry_run=False)
    assert namespaces(db, "trimmed") == {"", "child"}
    for thread in ("trimmed", "untouched"):
        finish_nested_run(graph, thread)
    assert graph.get_state(config("trimmed")).values == graph.get_state(config("untouched")).values


def test_subgraph_of_a_kept_older_checkpoint_is_kept(db, saver):
    finish_nested_run(nested(saver), "a")
    trim(db, keep=50, finished_subgraphs=True, dry_run=False)
    assert len(namespaces(db, "a")) == 2


@pytest.mark.parametrize(
    "parents",
    [
        lambda: {"": ["msgpack", str(uuid6()).encode()]},
        lambda: {"": ["msgpack+aes", b"\x00\x01 not readable"]},
        lambda: {},
        lambda: None,
    ],
    ids=["run still writing", "encrypted", "empty", "missing"],
)
def test_subgraph_is_kept_when_it_may_be_in_use(db, saver, parents):
    finish_nested_run(nested(saver), "a")
    subgraphs = {"thread_id": "a", "checkpoint_ns": {"$ne": ""}}
    db.checkpoints.update_many(subgraphs, {"$set": {"metadata.parents": parents()}})
    trim(db, finished_subgraphs=True, dry_run=False)
    assert len(namespaces(db, "a")) == 2


@pytest.mark.parametrize("child_memory", [None, True])
def test_trimming_while_agents_run(db, saver, child_memory):
    graph = nested(saver, depth=2, child_memory=child_memory)
    busy = [f"busy {n}" for n in range(8)]
    finish_nested_run(graph, busy[0])
    stop, sweeps, errors = Event(), [], []

    def sweep():
        try:
            while not stop.is_set():
                sweeps.append(trim(db, threads=busy, finished_subgraphs=True, dry_run=False))
        except Exception as error:
            errors.append(error)

    worker = Thread(target=sweep)
    worker.start()
    try:
        for thread in [*busy[1:], *busy, *busy]:
            finish_nested_run(graph, thread)
    finally:
        stop.set()
        worker.join()
    for _ in range(3):
        finish_nested_run(graph, "calm")
    assert not errors
    assert sum(s.deleted_checkpoints for s in sweeps) > 50
    expected = graph.get_state(config("calm")).values
    assert all(graph.get_state(config(thread)).values == expected for thread in busy)


def test_delta_threads_are_left_alone(db, saver):
    graph = chat(saver, DeltaState)
    talk(graph, "delta", 5)
    talk(chat(saver), "plain", 5)
    before, saved = graph.get_state(config("delta")).values, ids(db, "delta")
    result = trim(db, finished_subgraphs=True, dry_run=False)
    assert result.skipped_delta_threads == 1 and result.threads_to_trim == 1
    assert ids(db, "delta") == saved
    assert graph.get_state(config("delta")).values == before
    assert len(ids(db, "plain")) == 1


def test_older_than_keeps_recent_checkpoints(db, saver):
    talk(chat(saver), "a", 3)
    assert trim(db, older_than=timedelta(hours=1)).remove_checkpoints == 0
    assert trim(db, older_than=timedelta(0)).remove_checkpoints > 0


def test_older_than_keeps_ids_without_a_date(db):
    db.checkpoints.insert_many(
        {"thread_id": "a", "checkpoint_ns": "", "checkpoint_id": str(n), "metadata": {}}
        for n in range(4)
    )
    assert trim(db, older_than=timedelta(0)).remove_checkpoints == 0
    assert trim(db).remove_checkpoints == 3


def test_checkpoint_time():
    made = checkpoint_time(str(uuid6()))
    assert abs(datetime.now(UTC) - made) < timedelta(seconds=5)
    assert checkpoint_time("not an id") is None
    assert checkpoint_time("4b1c8a52-6d0c-4b9e-9a0f-0d3c9d1f4c11") is None


def test_only_the_chosen_threads(db, saver):
    for thread in ("a", "b", "c"):
        talk(chat(saver), thread, 2)
    result = trim(db, threads=["a", "c", "missing"], dry_run=False)
    assert result.threads == 2
    assert [len(ids(db, t)) for t in ("a", "b", "c")] == [1, 6, 1]


def test_no_threads_chosen_means_none(db, saver):
    talk(chat(saver), "a", 2)
    assert trim(db, threads=[], dry_run=False).threads == 0
    assert len(ids(db, "a")) == 6


def test_many_threads_and_long_threads(db):
    db.checkpoints.insert_many(
        {
            "thread_id": f"t{thread}",
            "checkpoint_ns": "",
            "checkpoint_id": f"{n:06}",
            "metadata": {},
        }
        for thread in range(250)
        for n in range(2500 if thread == 0 else 3)
    )
    result = trim(db, keep=2, dry_run=False)
    assert result.threads == 250
    assert result.deleted_checkpoints == 2498 + 249
    assert ids(db, "t0") == ["002499", "002498"]
    assert db.checkpoints.count_documents({}) == 500


def test_threads_with_ids_that_are_not_text(db):
    db.checkpoints.insert_many(
        {"thread_id": thread, "checkpoint_ns": "", "checkpoint_id": str(n), "metadata": {}}
        for thread in (7, "7")
        for n in range(3)
    )
    assert trim(db, threads=[7], dry_run=False).deleted_checkpoints == 2
    assert (len(ids(db, 7)), len(ids(db, "7"))) == (1, 3)


def test_same_checkpoint_id_in_two_namespaces(db):
    db.checkpoints.insert_many(
        {"thread_id": "a", "checkpoint_ns": ns, "checkpoint_id": n, "metadata": {}}
        for ns, n in (("", "1"), ("", "2"), ("child", "1"))
    )
    trim(db, dry_run=False)
    assert (ids(db, "a"), ids(db, "a", "child")) == (["2"], ["1"])


def test_finishes_the_work_of_a_run_that_stopped_halfway(db, saver):
    talk(chat(saver), "a", 3)
    old = ids(db, "a")[1:]
    db.checkpoint_writes.delete_many({"checkpoint_id": {"$in": old}})
    trim(db, dry_run=False)
    assert len(ids(db, "a")) == 1


def test_going_back_to_a_kept_checkpoint(db, saver):
    graph = chat(saver)
    talk(graph, "a", 3)
    trim(db, keep=4, dry_run=False)
    oldest = ids(db, "a")[-1]
    assert graph.get_state(config("a", oldest)).config["configurable"]["checkpoint_id"] == oldest
    assert len(list(graph.get_state_history(config("a")))) == 4


def test_accepts_a_saver_with_its_own_collections(client, db):
    saver = MongoDBSaver(
        client,
        db_name=db.name,
        checkpoint_collection_name="my_saves",
        writes_collection_name="my_writes",
    )
    talk(chat(saver), "a", 2)
    trim(saver, dry_run=False)
    assert db.my_saves.count_documents({}) == 1


def test_accepts_collection_names(db, saver):
    talk(chat(saver), "a", 2)
    db.checkpoints.rename("other")
    assert trim(db, checkpoints="other").remove_checkpoints == 5


def test_plan_lists_the_ids_and_changes_nothing(db, saver):
    talk(chat(saver), "a", 2)
    before = everything(db)
    (thread,) = plan(db, keep=2)
    assert thread.remove == {"": ids(db, "a")[2:]}
    assert everything(db) == before


@pytest.mark.parametrize("keep", [0, -1, 1.5, True, "1", None])
def test_refuses_a_bad_keep(db, keep):
    with pytest.raises(ValueError):
        trim(db, keep=keep)


def test_refuses_other_bad_input(db):
    with pytest.raises(CollectionNotFound):
        trim(db)
    with pytest.raises(ValueError):
        trim(db, older_than=timedelta(days=-1))
    with pytest.raises(TypeError):
        trim(db, threads="abc")
    with pytest.raises(TypeError):
        trim("mongodb://localhost")
