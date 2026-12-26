"""Decide which checkpoints can go, and remove them.

LangGraph's MongoDB saver writes one self-contained document per checkpoint, plus
one document per pending write. Documents are grouped by thread and by namespace:
the main graph uses the namespace "", and subgraphs use names such as "child" or
"child:<task id>". Within a group, checkpoint ids are time-ordered UUIDv6 strings.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import groupby, islice
from typing import Any

from pymongo.collection import Collection
from pymongo.database import Database

CHECKPOINTS = "checkpoints"
WRITES = "checkpoint_writes"

DELTA_MARKER = "counters_since_delta_snapshot"
ROOT = ""

_THREADS_PER_BATCH = 100
_IDS_PER_DELETE = 1000
_UUID = re.compile(rb"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_UUID_EPOCH_OFFSET = 0x01B21DD213814000


class CollectionNotFound(LookupError):
    """The database has no collection with the given checkpoint name."""


@dataclass(frozen=True)
class _Checkpoint:
    ns: str
    id: str
    size: int
    delta: bool
    root_refs: frozenset[str]


@dataclass
class ThreadPlan:
    """What one thread holds and what can be removed from it."""

    thread_id: Any
    checkpoints: int = 0
    writes: int = 0
    bytes: int = 0
    remove: dict[str, list[str]] = field(default_factory=dict)
    """Checkpoint ids to remove, by namespace."""
    remove_checkpoints: int = 0
    remove_writes: int = 0
    remove_bytes: int = 0
    uses_delta: bool = False
    """True when the thread uses DeltaChannel. Nothing is removed from it."""


@dataclass
class Summary:
    """Totals over all the threads looked at."""

    dry_run: bool
    threads: int = 0
    checkpoints: int = 0
    writes: int = 0
    bytes: int = 0
    threads_to_trim: int = 0
    remove_checkpoints: int = 0
    remove_writes: int = 0
    remove_bytes: int = 0
    skipped_delta_threads: int = 0
    deleted_checkpoints: int = 0
    deleted_writes: int = 0

    def add(self, thread: ThreadPlan) -> None:
        self.threads += 1
        self.checkpoints += thread.checkpoints
        self.writes += thread.writes
        self.bytes += thread.bytes
        self.threads_to_trim += bool(thread.remove)
        self.remove_checkpoints += thread.remove_checkpoints
        self.remove_writes += thread.remove_writes
        self.remove_bytes += thread.remove_bytes
        self.skipped_delta_threads += thread.uses_delta


def checkpoint_time(checkpoint_id: str) -> datetime | None:
    """Return when a UUIDv6 checkpoint id was made, or None for any other id."""
    try:
        value = uuid.UUID(checkpoint_id)
    except (ValueError, AttributeError, TypeError):
        return None
    if value.version != 6:
        return None
    ticks = ((value.int >> 80) << 12) | ((value.int >> 64) & 0xFFF)
    seconds = (ticks - _UUID_EPOCH_OFFSET) / 10_000_000
    try:
        return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(seconds=seconds)
    except OverflowError:
        return None


def _root_refs(value: Any) -> frozenset[str]:
    """Collect the checkpoint ids found in a serialized ``parents[""]`` value."""
    if isinstance(value, str):
        value = value.encode()
    if isinstance(value, bytes):
        return frozenset(match.decode() for match in _UUID.findall(value))
    if isinstance(value, (list, tuple)):
        return frozenset().union(*(_root_refs(item) for item in value))
    return frozenset()


def _is_per_run(ns: str) -> bool:
    """Tell whether a namespace belongs to a single run of a subgraph."""
    return any(":" in part for part in ns.split("|"))


def _choose(
    checkpoints: Sequence[_Checkpoint],
    keep: int,
    cutoff: datetime | None,
    finished_subgraphs: bool,
) -> list[_Checkpoint]:
    """Return the checkpoints of one thread that can be removed."""

    def old_enough(checkpoint: _Checkpoint) -> bool:
        if cutoff is None:
            return True
        made = checkpoint_time(checkpoint.id)
        return made is not None and made < cutoff

    groups: dict[str, list[_Checkpoint]] = {}
    for checkpoint in checkpoints:
        groups.setdefault(checkpoint.ns, []).append(checkpoint)
    for group in groups.values():
        group.sort(key=lambda c: c.id, reverse=True)

    removable = {ns: [c for c in group[keep:] if old_enough(c)] for ns, group in groups.items()}

    root = groups.get(ROOT)
    if finished_subgraphs and root:
        dropped = {c.id for c in removable[ROOT]}
        kept = {c.id for c in root} - dropped
        for ns, group in groups.items():
            refs = group[0].root_refs
            # A reference newer than every main-graph checkpoint read so far
            # belongs to a run that is still writing.
            in_use = not refs or refs & kept or max(refs) > root[0].id
            if _is_per_run(ns) and not in_use and old_enough(group[0]):
                removable[ns] = group

    return [checkpoint for group in removable.values() for checkpoint in group]


def _resolve(source: Any, checkpoints: str, writes: str) -> tuple[Collection, Collection]:
    """Get both collections from a Database or from a MongoDBSaver."""
    if isinstance(source, Database):
        if checkpoints not in source.list_collection_names():
            raise CollectionNotFound(f"No collection {checkpoints!r} in database {source.name!r}.")
        return source[checkpoints], source[writes]
    try:
        return source.checkpoint_collection, source.writes_collection
    except AttributeError:
        raise TypeError(
            f"Expected a pymongo Database or a MongoDBSaver, got {type(source).__name__}."
        ) from None


def _read_threads(
    collection: Collection, threads: Sequence[Any] | None
) -> Iterator[tuple[Any, list[_Checkpoint]]]:
    """Stream every thread with a short description of each of its checkpoints."""
    pipeline: list[dict[str, Any]] = []
    if threads is not None:
        pipeline.append({"$match": {"thread_id": {"$in": list(threads)}}})
    pipeline += [
        {"$sort": {"thread_id": 1, "checkpoint_ns": 1, "checkpoint_id": -1}},
        {
            "$project": {
                "_id": 0,
                "thread_id": 1,
                "checkpoint_ns": 1,
                "checkpoint_id": 1,
                "parents": "$metadata.parents",
                "delta": {"$ne": [{"$type": f"$metadata.{DELTA_MARKER}"}, "missing"]},
                "size": {"$bsonSize": "$$ROOT"},
            }
        },
    ]
    with collection.aggregate(pipeline, allowDiskUse=True) as cursor:
        for thread_id, docs in groupby(cursor, key=lambda doc: doc["thread_id"]):
            yield (
                thread_id,
                [
                    _Checkpoint(
                        ns=doc["checkpoint_ns"],
                        id=doc["checkpoint_id"],
                        size=doc["size"],
                        delta=doc["delta"],
                        root_refs=_root_refs((doc.get("parents") or {}).get(ROOT)),
                    )
                    for doc in docs
                ],
            )


def _write_totals(
    collection: Collection, threads: Sequence[Any]
) -> dict[tuple[Any, str, str], tuple[int, int]]:
    """Count the pending writes of each checkpoint, with their size in bytes."""
    rows = collection.aggregate(
        [
            {"$match": {"thread_id": {"$in": list(threads)}}},
            {
                "$group": {
                    "_id": {"t": "$thread_id", "n": "$checkpoint_ns", "c": "$checkpoint_id"},
                    "count": {"$sum": 1},
                    "size": {"$sum": {"$bsonSize": "$$ROOT"}},
                }
            },
        ],
        allowDiskUse=True,
    )
    return {
        (row["_id"]["t"], row["_id"]["n"], row["_id"]["c"]): (row["count"], row["size"])
        for row in rows
    }


def _plan(
    checkpoints: Collection,
    writes: Collection,
    keep: int,
    older_than: timedelta | None,
    threads: Sequence[Any] | None,
    finished_subgraphs: bool,
) -> Iterator[ThreadPlan]:
    cutoff = None if older_than is None else datetime.now(UTC) - older_than
    stream = _read_threads(checkpoints, threads)
    while batch := list(islice(stream, _THREADS_PER_BATCH)):
        totals = _write_totals(writes, [thread_id for thread_id, _ in batch])
        for thread_id, found in batch:
            result = ThreadPlan(thread_id, uses_delta=any(c.delta for c in found))
            for checkpoint in found:
                count, size = totals.get((thread_id, checkpoint.ns, checkpoint.id), (0, 0))
                result.checkpoints += 1
                result.writes += count
                result.bytes += checkpoint.size + size
            if not result.uses_delta:
                for checkpoint in _choose(found, keep, cutoff, finished_subgraphs):
                    count, size = totals.get((thread_id, checkpoint.ns, checkpoint.id), (0, 0))
                    result.remove.setdefault(checkpoint.ns, []).append(checkpoint.id)
                    result.remove_checkpoints += 1
                    result.remove_writes += count
                    result.remove_bytes += checkpoint.size + size
            yield result


def _check(keep: int, older_than: timedelta | None, threads: Iterable[Any] | None) -> None:
    if isinstance(keep, bool) or not isinstance(keep, int) or keep < 1:
        raise ValueError("keep must be a whole number of 1 or more.")
    if older_than is not None and older_than < timedelta(0):
        raise ValueError("older_than cannot be negative.")
    if isinstance(threads, (str, bytes)):
        raise TypeError("threads must be a list of thread ids, not a single string.")


def plan(
    source: Any,
    *,
    keep: int = 1,
    older_than: timedelta | None = None,
    threads: Iterable[Any] | None = None,
    finished_subgraphs: bool = False,
    checkpoints: str = CHECKPOINTS,
    writes: str = WRITES,
) -> Iterator[ThreadPlan]:
    """Yield, thread by thread, what ``trim`` would remove. Changes nothing.

    Takes the same arguments as ``trim``.
    """
    _check(keep, older_than, threads)
    chosen = None if threads is None else list(threads)
    collections = _resolve(source, checkpoints, writes)
    return _plan(*collections, keep, older_than, chosen, finished_subgraphs)


def trim(
    source: Any,
    *,
    keep: int = 1,
    older_than: timedelta | None = None,
    threads: Iterable[Any] | None = None,
    finished_subgraphs: bool = False,
    dry_run: bool = True,
    checkpoints: str = CHECKPOINTS,
    writes: str = WRITES,
) -> Summary:
    """Remove old checkpoints and their pending writes.

    Args:
        source: A pymongo ``Database``, or a LangGraph ``MongoDBSaver``.
        keep: How many of the newest checkpoints to keep in each namespace of
            each thread.
        older_than: Only remove checkpoints older than this. Checkpoints whose
            age cannot be read from their id are kept.
        threads: Only look at these thread ids. All threads by default.
        finished_subgraphs: Also remove everything saved by subgraph runs that
            no kept checkpoint of the main graph refers to.
        dry_run: When True, the default, count what would go and change nothing.
        checkpoints: Name of the checkpoint collection. Ignored for a saver.
        writes: Name of the pending writes collection. Ignored for a saver.

    Returns:
        Totals for what was found, what can go and what was deleted.
    """
    _check(keep, older_than, threads)
    chosen = None if threads is None else list(threads)
    checkpoint_collection, writes_collection = _resolve(source, checkpoints, writes)
    summary = Summary(dry_run=dry_run)
    for thread in _plan(
        checkpoint_collection, writes_collection, keep, older_than, chosen, finished_subgraphs
    ):
        summary.add(thread)
        if dry_run:
            continue
        for ns, ids in thread.remove.items():
            for start in range(0, len(ids), _IDS_PER_DELETE):
                target = {
                    "thread_id": thread.thread_id,
                    "checkpoint_ns": ns,
                    "checkpoint_id": {"$in": ids[start : start + _IDS_PER_DELETE]},
                }
                # Writes go first: if the job stops here, the checkpoint is
                # still listed and the next run finishes the work.
                summary.deleted_writes += writes_collection.delete_many(target).deleted_count
                summary.deleted_checkpoints += checkpoint_collection.delete_many(
                    target
                ).deleted_count
    return summary
