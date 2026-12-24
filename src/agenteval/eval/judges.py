from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agenteval.agents.nodes import format_evidence


class Judgement(BaseModel):
    reasoning: str = Field(description="Short justification, written BEFORE the score")
    score: float = Field(ge=0.0, le=1.0)


FAITHFULNESS = """You grade FAITHFULNESS. Score 1.0 if every factual claim in the
answer is supported by the evidence, 0.0 if the main claims are unsupported,
and in between for partial support. An answer saying it does not know scores 1.0."""

RELEVANCE = """You grade ANSWER RELEVANCE. Score 1.0 if the answer directly
addresses the question, 0.0 if it is off-topic. Do not judge correctness."""

CORRECTNESS = """You grade CORRECTNESS against a reference answer. Score 1.0 if the
answer agrees with the reference on all key points, 0.5 if partially, 0.0 if it
contradicts it or misses it. If the reference says the answer is unknown, score
1.0 only if the answer declines to answer instead of guessing."""


def _judge(llm, system: str, user: str) -> Judgement:
    return llm.with_structured_output(Judgement, method="function_calling").invoke([SystemMessage(system), HumanMessage(user)])


def faithfulness(llm, answer: str, evidence: list[dict]) -> Judgement:
    return _judge(llm, FAITHFULNESS, f"Evidence:\n{format_evidence(evidence)}\n\nAnswer:\n{answer}")


def relevance(llm, question: str, answer: str) -> Judgement:
    return _judge(llm, RELEVANCE, f"Question: {question}\n\nAnswer:\n{answer}")


def correctness(llm, question: str, answer: str, reference: str) -> Judgement:
    return _judge(
        llm, CORRECTNESS, f"Question: {question}\n\nReference answer: {reference}\n\nAnswer:\n{answer}"
    )


def tool_call_accuracy(expected: list[str], actual_calls: list[dict]) -> float:
    used = {c["name"] for c in actual_calls}
    expected_set = set(expected)
    if not expected_set:
        return 1.0 if not used else 0.5
    recall = len(expected_set & used) / len(expected_set)
    unexpected = len(used - expected_set)
    return max(0.0, recall - 0.25 * unexpected)