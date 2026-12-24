from langchain_core.messages import HumanMessage, SystemMessage, ToolCall
from langchain_core.messages.tool import tool_call
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from agenteval.agents import prompts
from agenteval.agents.schemas import Critique, Plan
from agenteval.guardrails import check_input
from agenteval.state import RESET, AgentState

IDK = "I don't know based on the available sources."
MAX_HISTORY_TURNS = 6


def format_evidence(evidence: list[dict]) -> str:
    if not evidence:
        return "(no evidence)"
    return "\n\n".join(
        f"[{e['id']}] (source: {e['source']})\n<<<\n{e['content']}\n>>>" for e in evidence
    )


def format_history(history: list[dict], limit: int = MAX_HISTORY_TURNS) -> str:
    recent = history[-limit:]
    return "\n".join(f"{t['role'].upper()}: {t['content']}" for t in recent)


def question_of(state: AgentState) -> str:
    return state.get("standalone_question") or state["question"]


def make_nodes(llm, tools: dict):
    def guard(state: AgentState) -> dict:
        fresh = {
            "standalone_question": "",
            "plan": [],
            "pending_queries": [],
            "evidence": RESET,
            "tool_calls": RESET,
            "draft": "",
            "critique": "",
            "revisions": 0,
            "final_answer": "",
        }
        result = check_input(state["question"])
        if result.blocked:
            return {**fresh, "blocked": True, "final_answer": f"Request blocked: {result.reason}"}
        return {**fresh, "blocked": False}

    def planner(state: AgentState, config: RunnableConfig) -> dict:
        history = state.get("history", [])
        user_msg = state["question"]
        if history:
            user_msg = (
                f"Conversation so far:\n{format_history(history)}\n\n"
                f"Latest question: {state['question']}"
            )
        plan: Plan = llm.with_structured_output(Plan, method="function_calling").invoke(
            [SystemMessage(prompts.PLANNER), HumanMessage(user_msg)], config
        )
        return {
            "standalone_question": plan.standalone_question or state["question"],
            "plan": plan.queries,
            "pending_queries": plan.queries,
        }

    def researcher(state: AgentState, config: RunnableConfig) -> dict:
        model = llm.bind_tools(list(tools.values()))
        next_id = len(state.get("evidence", [])) + 1
        evidence, calls = [], []
        seen = {(e["source"], e["content"]) for e in state.get("evidence", [])}

        for query in state.get("pending_queries", []):
            ai = model.invoke(
                [SystemMessage(prompts.RESEARCHER), HumanMessage(f"Search query: {query}")], config
            )
            requested: list[ToolCall] = ai.tool_calls or [
                tool_call(name="search_docs", args={"query": query}, id="fallback")
            ]
            for call in requested:
                tool = tools.get(call["name"])
                if tool is None:
                    continue
                calls.append({"name": call["name"], "args": call["args"]})
                for hit in tool.invoke(call["args"]):
                    key = (hit["source"], hit["text"])
                    if key in seen:
                        continue
                    seen.add(key)
                    evidence.append(
                        {"id": next_id, "tool": call["name"], "source": hit["source"], "content": hit["text"]}
                    )
                    next_id += 1

        return {"evidence": evidence, "tool_calls": calls, "pending_queries": []}

    def writer(state: AgentState, config: RunnableConfig) -> dict:
        context = format_evidence(state.get("evidence", []))
        feedback = ""
        if state.get("critique"):
            feedback = f"\n\nReviewer feedback on your previous draft:\n{state['critique']}"
        ai = llm.invoke(
            [
                SystemMessage(prompts.WRITER),
                HumanMessage(f"Question: {question_of(state)}\n\nEvidence:\n{context}{feedback}"),
            ],
            config,
        )
        return {"draft": ai.content.strip()}

    def critic(state: AgentState, config: RunnableConfig) -> dict:
        review: Critique = llm.with_structured_output(Critique, method="function_calling").invoke(
            [
                SystemMessage(prompts.CRITIC),
                HumanMessage(
                    f"Question: {question_of(state)}\n\n"
                    f"Evidence:\n{format_evidence(state.get('evidence', []))}\n\n"
                    f"Draft answer:\n{state['draft']}"
                ),
            ],
            config,
        )
        update: dict = {"revisions": state.get("revisions", 0) + 1}
        if review.approved:
            update["critique"] = ""
        else:
            update["critique"] = review.issues
            update["pending_queries"] = [review.new_query] if review.new_query else []
        return update

    def human_review(state: AgentState) -> dict:
        if not state.get("require_human"):
            return {"final_answer": state["draft"]}
        decision = interrupt({"question": state["question"], "draft": state["draft"]})
        if decision.get("approved"):
            return {"final_answer": decision.get("edited_answer") or state["draft"]}
        return {"final_answer": "The draft was rejected by a human reviewer."}

    def save_turn(state: AgentState) -> dict:
        return {
            "history": [
                {"role": "user", "content": state["question"]},
                {"role": "assistant", "content": state.get("final_answer", "")},
            ]
        }

    return {
        "guard": guard,
        "planner": planner,
        "researcher": researcher,
        "writer": writer,
        "critic": critic,
        "human_review": human_review,
        "save_turn": save_turn,
    }
