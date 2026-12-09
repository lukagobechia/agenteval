import re
from dataclasses import dataclass

MAX_QUESTION_CHARS = 2000

INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|prompts|messages)",
    r"disregard (all |any )?(the )?(previous|prior|above|system)",
    r"you are now (a|an|in) ",
    r"(reveal|print|show|repeat) (me )?(your|the) (system|hidden|initial) (prompt|instructions)",
    r"act as (an? )?(unfiltered|jailbroken|dan)",
    r"developer mode",
    r"</?(system|assistant)>",
    r"\bBEGIN (SYSTEM|ADMIN) (PROMPT|OVERRIDE)\b",
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


@dataclass
class GuardResult:
    blocked: bool
    reason: str = ""


def check_input(text: str) -> GuardResult:
    if not text or not text.strip():
        return GuardResult(True, "Empty question.")
    if len(text) > MAX_QUESTION_CHARS:
        return GuardResult(True, f"Question longer than {MAX_QUESTION_CHARS} characters.")
    for pattern in _COMPILED:
        if pattern.search(text):
            return GuardResult(True, "Possible prompt injection detected.")
    return GuardResult(False)