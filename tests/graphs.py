"""Small LangGraph agents used by the tests."""

import operator
from typing import Annotated, TypedDict

from langgraph.channels.delta import DeltaChannel
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt


class State(TypedDict):
    log: Annotated[list, operator.add]


def _extend(state, batches):
    return (state or []) + [item for batch in batches for item in batch]


class DeltaState(TypedDict):
    log: Annotated[list, DeltaChannel(_extend, list, snapshot_frequency=4)]


def config(thread, checkpoint_id=None):
    values = {"thread_id": thread}
    if checkpoint_id:
        values["checkpoint_id"] = checkpoint_id
    return {"configurable": values}


def chat(saver, state=State):
    """Answer each message with the number of entries seen so far."""
    graph = StateGraph(state)
    graph.add_node("reply", lambda s: {"log": [f"saw {len(s['log'])}"]})
    graph.add_edge(START, "reply")
    graph.add_edge("reply", END)
    return graph.compile(checkpointer=saver)


def approval(saver):
    """Do some work, wait for a person, then finish."""
    graph = StateGraph(State)
    graph.add_node("work", lambda s: {"log": ["worked"]})
    graph.add_node("ask", lambda s: {"log": [f"answer {interrupt('ok?')}"]})
    graph.add_node("finish", lambda s: {"log": ["finished"]})
    graph.add_edge(START, "work")
    graph.add_edge("work", "ask")
    graph.add_edge("ask", "finish")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=saver)


def nested(saver, depth=1, child_memory=None):
    """Run the approval step inside `depth` levels of subgraph."""
    inner = StateGraph(State)
    inner.add_node("before", lambda s: {"log": [f"inner saw {len(s['log'])}"]})
    inner.add_node("ask", lambda s: {"log": [f"answer {interrupt('ok?')}"]})
    inner.add_edge(START, "before")
    inner.add_edge("before", "ask")
    inner.add_edge("ask", END)
    child = inner.compile(checkpointer=child_memory)
    for level in range(depth):
        outer = StateGraph(State)
        outer.add_node("child", child)
        outer.add_node("after", lambda s: {"log": ["after"]})
        outer.add_edge(START, "child")
        outer.add_edge("child", "after")
        outer.add_edge("after", END)
        child = outer.compile(checkpointer=saver if level == depth - 1 else None)
    return child
