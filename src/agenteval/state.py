from typing import Annotated, Literal, TypedDict


class Evidence(TypedDict):
    id: int
    tool: str
    source: str
    content: str


class ToolCallRecord(TypedDict):
    name: str
    args: dict


class Turn(TypedDict):
    role: Literal["user", "assistant"]
    content: str


RESET = "__reset__"


def append_or_reset(current: list | None, update: list | str) -> list:
    if update == RESET:
        return []
    return (current or []) + update


def append(current: list | None, update: list) -> list:
    return (current or []) + update


class AgentState(TypedDict, total=False):
    question: str
    standalone_question: str
    require_human: bool

    plan: list[str]
    pending_queries: list[str]

    evidence: Annotated[list[Evidence], append_or_reset]
    tool_calls: Annotated[list[ToolCallRecord], append_or_reset]

    draft: str
    critique: str
    revisions: int

    blocked: bool
    final_answer: str

    history: Annotated[list[Turn], append]
