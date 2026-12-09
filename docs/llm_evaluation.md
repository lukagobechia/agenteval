# Evaluating LLM Applications

LLM applications are non-deterministic, so they need automated evaluation on a fixed, versioned test set. Every change to a prompt, model or retriever should be measured against the same test set before it is deployed. This practice is often called regression testing for LLMs.

## Core metrics for RAG and agents

Faithfulness (also called groundedness) measures whether every claim in the answer is supported by the retrieved context. A low faithfulness score signals hallucination.

Answer relevance measures whether the answer actually addresses the question, regardless of correctness.

Context precision measures how many of the retrieved chunks were actually useful, while context recall measures whether all the information needed to answer was retrieved.

Answer correctness compares the answer with a reference answer written by a human.

For agents, tool-call accuracy measures whether the agent called the right tools with sensible arguments. Trajectory evaluation looks at the whole sequence of steps, not only the final answer.

## LLM-as-a-judge

LLM-as-a-judge uses a strong model with a grading rubric to score outputs. Good practice is to ask the judge to write its reasoning before the score, to use a narrow rubric per metric, to keep the judge temperature at 0, and to calibrate the judge against a small set of human-labelled examples. Known biases include position bias, verbosity bias (preferring longer answers) and self-preference bias (preferring outputs from the same model family).

## Unanswerable questions

A good test set includes questions whose answers are not in the knowledge base. The correct behaviour is to say "I don't know" instead of guessing. Measuring this protects against confident hallucinations.

## Evaluation in CI

Teams run the evaluation suite in continuous integration and fail the build when the average score drops below a threshold. Because LLM calls cost money, the full suite often runs only on the main branch or nightly, while a smaller smoke set runs on every pull request.