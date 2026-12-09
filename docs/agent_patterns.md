# Agent Design Patterns

An LLM agent is a system in which a language model decides which actions to take, such as calling tools, and observes the results before deciding the next step. The simplest agent loop is ReAct: the model alternates between reasoning, acting (calling a tool) and observing the tool output until it can answer.

## Multi-agent patterns

In the planner-executor pattern, one agent breaks the task into steps and another carries them out. Planning up front reduces wasted tool calls on complex questions.

In the reflection or critic pattern, a second agent reviews the first agent's output and either approves it or sends it back with feedback. The loop must be bounded by a maximum number of revisions, otherwise it can run forever and burn tokens.

In the supervisor pattern, a coordinating agent routes work to specialised worker agents.

## LangGraph

LangGraph models an agent as a state machine: nodes are functions that read and update a shared state, and edges decide which node runs next. Conditional edges implement branching and loops. A checkpointer saves the state after every step, which enables memory across turns, recovery after failures and human-in-the-loop workflows.

Human-in-the-loop is implemented with an interrupt: the graph pauses, a person inspects or edits the state, and the graph resumes from the same point with the person's decision.

## Guardrails

Prompt injection is an attack in which text supplied by a user, or found inside a retrieved document or web page, tries to override the system instructions. Defences include input filters, treating retrieved content strictly as data, separating instructions from data with clear delimiters, restricting which tools an agent may call, and requiring human approval for risky actions.

## Observability

Production agents need tracing: a record of every model call, tool call, prompt, latency and token count for each request. Tools such as Langfuse and LangSmith collect these traces, which makes it possible to debug failures and track cost per request.