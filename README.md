# langgraph-trim

Trim old [LangGraph](https://github.com/langchain-ai/langgraph) checkpoints in MongoDB without breaking paused agents.

LangGraph saves the full state of an agent after every step. With `langgraph-checkpoint-mongodb` those saves are never thinned out: you can delete a whole thread, or let documents expire by age, but you cannot keep just the latest few. Long conversations fill the database, and a free 512 MB Atlas cluster fills quickly.

`langgraph-trim` shows what is using the space, then keeps the newest checkpoints of each thread and removes the rest along with their pending writes.

In a sample database of 20 chats with 30 messages each, `--keep 3` took data and indexes from 12.4 MB to 1.0 MB.

## Install

Not on PyPI yet. Install it from GitHub:

```
pip install git+https://github.com/Bhavithbhavi/langgraph-trim
```

It needs Python 3.11 or newer and MongoDB 4.4 or newer. The only dependency is `pymongo`.

## Use it from the command line

Put your connection string in the `MONGODB_URI` environment variable, so it stays out of your shell history. The database defaults to `checkpointing_db`, the same as LangGraph; use `--db` for another one.

See what uses the space. This changes nothing:

```
$ langgraph-trim report --top 3
20 threads, 1,800 checkpoints, 1,800 pending writes, 11.6 MB

Biggest threads:
        size  checkpoints  thread
    595.9 KB           90  user-10
    595.9 KB           90  user-11
    595.9 KB           90  user-12

Keeping only the newest checkpoint would free 11.4 MB (1,780 checkpoints).
Preview it with: langgraph-trim clean --keep 1
```

Preview a cleanup. This changes nothing either:

```
$ langgraph-trim clean --keep 3
Would delete 1,740 of 1,800 checkpoints and 1,740 pending writes from 20 of 20 threads. That frees about 10.9 MB.
Nothing was deleted. Run it again with --yes to delete.
```

Add `--yes` to delete. **Deleted checkpoints cannot be brought back, so take a backup first if the data matters.**

| Option | What it does |
|---|---|
| `--keep N` | Newest checkpoints to keep in each thread and namespace. Required, at least 1. |
| `--older-than AGE` | Only remove checkpoints older than this, such as `12h`, `7d` or `2w`. |
| `--thread ID` | Only this thread. Repeat it for more than one. |
| `--finished-subgraphs` | Also remove everything saved by subgraph runs that have finished. |
| `--json` | Print the result as JSON, for scheduled jobs. |
| `--checkpoints`, `--writes` | Collection names, if you changed them. |

## Use it from Python

```python
from datetime import timedelta

from langgraph.checkpoint.mongodb import MongoDBSaver
from pymongo import MongoClient

from langgraph_trim import trim

client = MongoClient("mongodb://localhost:27017")
saver = MongoDBSaver(client)

preview = trim(saver, keep=3, older_than=timedelta(days=7))
print(preview.remove_checkpoints, preview.remove_bytes)

trim(saver, keep=3, older_than=timedelta(days=7), dry_run=False)
```

`trim` also accepts a pymongo `Database`. It is a preview unless you pass `dry_run=False`. In async code, run it with `await asyncio.to_thread(trim, saver, keep=3)`.

## What stays safe

- **Paused agents resume.** The newest checkpoint of every thread is always kept, including inside subgraphs, so a run that is waiting for a person carries on.
- **Conversations continue.** Each checkpoint holds the full state, so an agent with one checkpoint left remembers as much as one with a thousand.
- **Agents can keep running.** Checkpoints written while a cleanup runs are not touched.
- **`DeltaChannel` threads are skipped.** They rebuild their state from older checkpoints, so removing those could silently empty it. The output says how many threads were skipped.
- **Subgraphs with their own memory are kept**, even with `--finished-subgraphs`.

## What you give up

- You can only go back to, or branch from, checkpoints that were kept. Raise `--keep` if you use time travel.
- MongoDB reuses the freed space but may not shrink the files on disk.
- This is an independent project, not part of LangGraph or MongoDB. It reads the collections that `langgraph-checkpoint-mongodb` writes, and is tested with version 0.5.1 on MongoDB 7 and 8. Try the preview first after upgrading either one.

If you only need to drop everything after a certain age, the saver's own `ttl` option does that without this tool.

## Run the tests

The tests run real LangGraph agents against a real MongoDB:

```
docker run -d --rm --name langgraph-trim-test -p 127.0.0.1:27117:27017 mongo:8
uv sync
uv run pytest
```

Set `TEST_MONGODB_URI` to use another server. Each test makes its own database and drops it afterwards.

## Licence

MIT
