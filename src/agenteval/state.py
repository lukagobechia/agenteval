import operator
from typing import Annotated, TypedDict


class Evidence(TypedDict):
    id: int
    tool: str
    source: str
    content: str


class ToolCallRecord(TypedDict):
    name: str
    args: dict


class AgentState(TypedDict, total=False):

    question: str
    require_human: bool

    plan: list[str]
    pending_queries: list[str]

    evidence: Annotated[list[Evidence], operator.add]
    tool_calls: Annotated[list[ToolCallRecord], operator.add]

    draft: str
    critique: str
    revisions: int

    blocked: bool
    final_answer: str