"""Command line for langgraph-trim."""

from __future__ import annotations

import argparse
import heapq
import json
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import timedelta

from pymongo import MongoClient
from pymongo.errors import PyMongoError

from . import __version__
from .core import CHECKPOINTS, WRITES, CollectionNotFound, Summary, plan, trim

_UNITS = {"m": "minutes", "h": "hours", "d": "days", "w": "weeks"}


def parse_age(text: str) -> timedelta:
    """Read an age such as 30m, 12h, 7d or 2w."""
    match = re.fullmatch(r"(\d+)([mhdw])", text.strip().lower())
    if not match:
        raise argparse.ArgumentTypeError(f"{text!r} is not an age. Use 30m, 12h, 7d or 2w.")
    try:
        return timedelta(**{_UNITS[match[2]]: int(match[1])})
    except OverflowError:
        raise argparse.ArgumentTypeError(f"{text!r} is too long.") from None


def parse_keep(text: str) -> int:
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError("must be a whole number of 1 or more.")
    return int(text)


def size(count: float) -> str:
    """Write a number of bytes for a person to read."""
    for unit in ("B", "KB", "MB"):
        if count < 1024:
            return f"{count:.0f} {unit}" if unit == "B" else f"{count:.1f} {unit}"
        count /= 1024
    return f"{count:.1f} GB"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="langgraph-trim",
        description="Trim old LangGraph checkpoints in MongoDB without breaking paused agents.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--uri-env",
        default="MONGODB_URI",
        metavar="NAME",
        help="environment variable that holds the connection string (default: %(default)s)",
    )
    common.add_argument(
        "--db",
        default="checkpointing_db",
        help="database name (default: %(default)s, the same as LangGraph)",
    )
    common.add_argument("--checkpoints", default=CHECKPOINTS, metavar="COLLECTION")
    common.add_argument("--writes", default=WRITES, metavar="COLLECTION")
    common.add_argument("--json", action="store_true", help="print the result as JSON")

    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser(
        "report", parents=[common], help="show what uses the space (changes nothing)"
    )
    report.add_argument(
        "--top", type=parse_keep, default=10, metavar="N", help="how many threads to list"
    )

    clean = commands.add_parser(
        "clean", parents=[common], help="remove old checkpoints (a preview unless --yes is given)"
    )
    clean.add_argument(
        "--keep",
        type=parse_keep,
        required=True,
        metavar="N",
        help="newest checkpoints to keep in each thread and namespace",
    )
    clean.add_argument(
        "--older-than",
        type=parse_age,
        metavar="AGE",
        help="only remove checkpoints older than this, such as 12h, 7d or 2w",
    )
    clean.add_argument(
        "--thread",
        action="append",
        metavar="ID",
        help="only this thread; repeat for more than one",
    )
    clean.add_argument(
        "--finished-subgraphs",
        action="store_true",
        help="also remove all that finished subgraph runs saved",
    )
    clean.add_argument("--yes", action="store_true", help="delete for real")
    return parser


def _report(database, args: argparse.Namespace) -> None:
    summary = Summary(dry_run=True)
    threads = plan(database, keep=1, checkpoints=args.checkpoints, writes=args.writes)

    def counted():
        for thread in threads:
            summary.add(thread)
            yield thread

    biggest = heapq.nlargest(args.top, counted(), key=lambda thread: thread.bytes)
    if args.json:
        rows = [
            {
                "thread_id": str(t.thread_id),
                "bytes": t.bytes,
                "checkpoints": t.checkpoints,
                "writes": t.writes,
                "uses_delta": t.uses_delta,
            }
            for t in biggest
        ]
        print(json.dumps({"totals": asdict(summary), "biggest_threads": rows}, indent=2))
        return

    print(
        f"{summary.threads:,} threads, {summary.checkpoints:,} checkpoints, "
        f"{summary.writes:,} pending writes, {size(summary.bytes)}"
    )
    if biggest:
        print("\nBiggest threads:")
        print(f"  {'size':>10}  {'checkpoints':>11}  thread")
        for t in biggest:
            note = "  (delta, never trimmed)" if t.uses_delta else ""
            print(f"  {size(t.bytes):>10}  {t.checkpoints:>11,}  {t.thread_id}{note}")
    if summary.remove_checkpoints:
        print(
            f"\nKeeping only the newest checkpoint would free {size(summary.remove_bytes)} "
            f"({summary.remove_checkpoints:,} checkpoints)."
        )
        print("Preview it with: langgraph-trim clean --keep 1")


def _clean(database, args: argparse.Namespace) -> None:
    summary = trim(
        database,
        keep=args.keep,
        older_than=args.older_than,
        threads=args.thread,
        finished_subgraphs=args.finished_subgraphs,
        dry_run=not args.yes,
        checkpoints=args.checkpoints,
        writes=args.writes,
    )
    if args.json:
        print(json.dumps(asdict(summary), indent=2))
        return

    if args.yes:
        print(
            f"Deleted {summary.deleted_checkpoints:,} checkpoints and "
            f"{summary.deleted_writes:,} pending writes from {summary.threads_to_trim:,} of "
            f"{summary.threads:,} threads. Freed about {size(summary.remove_bytes)}."
        )
    else:
        print(
            f"Would delete {summary.remove_checkpoints:,} of {summary.checkpoints:,} checkpoints "
            f"and {summary.remove_writes:,} pending writes from {summary.threads_to_trim:,} of "
            f"{summary.threads:,} threads. That frees about {size(summary.remove_bytes)}."
        )
    if summary.skipped_delta_threads:
        print(
            f"Left {summary.skipped_delta_threads:,} threads alone because they use DeltaChannel."
        )
    if not args.yes and summary.remove_checkpoints:
        print("Nothing was deleted. Run it again with --yes to delete.")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    uri = os.environ.get(args.uri_env)
    if not uri:
        print(
            f"Set the {args.uri_env} environment variable to your MongoDB connection string.",
            file=sys.stderr,
        )
        return 2
    try:
        with MongoClient(uri, serverSelectionTimeoutMS=10_000, appname="langgraph-trim") as client:
            (_report if args.command == "report" else _clean)(client[args.db], args)
    except CollectionNotFound as error:
        print(f"{error} Check --db and --checkpoints.", file=sys.stderr)
        return 2
    except PyMongoError as error:
        message = str(error).replace(uri, "<connection string>").split(", Timeout:")[0]
        print(f"MongoDB error: {message}", file=sys.stderr)
        return 1
    return 0
