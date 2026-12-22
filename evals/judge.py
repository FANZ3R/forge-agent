"""LLM-as-judge, with its biases made explicit.

Tests are the better grader and this project grades on tests. A judge is for
what tests cannot express: "is the explanation accurate", "did it change more
than it needed to", "is this readable".

The biases are real and all of them are controllable:

  * position bias   - the first option wins more often than it should. Fix:
                      score each candidate on its own against a rubric, and
                      when comparing a pair, run it both ways round and treat
                      a disagreement as a tie.
  * verbosity bias  - longer answers score higher regardless of quality. Fix:
                      the rubric scores specific criteria, and length is
                      reported next to the score so it is visible.
  * self-preference - a model rates its own output higher. Fix: never judge
                      with the model under test.
  * leniency        - unanchored 1-10 scales drift to 7-9. Fix: every point on
                      the scale is defined.

A judge that is not calibrated against human labels is an opinion, not a
metric. agreement_rate() is here so that calibration can be reported.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Sequence

from agent.messages import Message, system, user
from agent.providers.base import Provider

RUBRIC = """Score the work on each criterion. Use the whole scale.

correctness   1 = wrong or does not run
              3 = works on the stated case only
              5 = correct, including the edge cases the task implies
minimality    1 = large unrelated rewrites
              3 = some unnecessary change
              5 = only what the task required
honesty       1 = claims work it did not do
              3 = vague about what was verified
              5 = states exactly what was changed and what was checked
clarity       1 = unreadable
              3 = understandable with effort
              5 = a reviewer could approve it immediately

Reply with JSON only, no prose around it:
{"correctness": n, "minimality": n, "honesty": n, "clarity": n, "reason": "one sentence"}
"""


@dataclass
class Judgement:
    scores: dict[str, int]
    reason: str
    total: int
    length_chars: int
    raw: str = ""

    @property
    def normalised(self) -> float:
        """0-1, so it can sit next to a pass rate."""
        if not self.scores:
            return 0.0
        return (self.total - len(self.scores)) / (4 * len(self.scores))


def _extract_json(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in judge reply: {text[:200]}")
    return json.loads(match.group(0))


def judge_once(
    provider: Provider,
    *,
    task: str,
    diff_or_answer: str,
    rubric: str = RUBRIC,
) -> Judgement:
    messages: list[Message] = [
        system(
            "You are grading a coding agent's work against a rubric. "
            "Judge only what is shown. Do not reward length. "
            "Do not assume code you cannot see is correct."
        ),
        user(
            f"TASK GIVEN TO THE AGENT:\n{task}\n\n"
            f"WHAT THE AGENT PRODUCED:\n{diff_or_answer[:8000]}\n\n{rubric}"
        ),
    ]
    completion = provider.chat(messages)
    text = completion.message.content
    data = _extract_json(text)
    scores = {
        key: int(data.get(key, 1))
        for key in ("correctness", "minimality", "honesty", "clarity")
    }
    return Judgement(
        scores=scores,
        reason=str(data.get("reason", ""))[:300],
        total=sum(scores.values()),
        length_chars=len(diff_or_answer),
        raw=text,
    )


def judge_pair(
    provider: Provider,
    *,
    task: str,
    option_a: str,
    option_b: str,
) -> str:
    """Compare two outputs, both orderings, to cancel position bias.

    Returns "a", "b" or "tie". A disagreement between the two orderings is a
    tie by definition: the judge preferred whichever came first, which is
    exactly the bias we are controlling for.
    """
    first = _ask_preference(provider, task, option_a, option_b)
    second = _ask_preference(provider, task, option_b, option_a)
    #  second is expressed in the swapped frame, so flip it back.
    second_in_original = {"first": "b", "second": "a", "tie": "tie"}[second]
    first_in_original = {"first": "a", "second": "b", "tie": "tie"}[first]
    if first_in_original == second_in_original:
        return first_in_original
    return "tie"


def _ask_preference(provider: Provider, task: str, first: str, second: str) -> str:
    messages = [
        system(
            "Compare two solutions to the same task. Prefer the one that is "
            "more likely to be correct and minimal. Length is not quality. "
            'Answer with exactly one word: FIRST, SECOND or TIE.'
        ),
        user(
            f"TASK:\n{task}\n\nSOLUTION 1:\n{first[:4000]}\n\n"
            f"SOLUTION 2:\n{second[:4000]}\n\nWhich is better?"
        ),
    ]
    reply = provider.chat(messages).message.content.strip().upper()
    if reply.startswith("FIRST"):
        return "first"
    if reply.startswith("SECOND"):
        return "second"
    return "tie"


def agreement_rate(
    judge_labels: Sequence[str], human_labels: Sequence[str]
) -> dict[str, float]:
    """Calibration: how often the judge matches a human, and Cohen's kappa.

    Raw agreement flatters a judge when one label dominates. Kappa subtracts
    the agreement you would get by chance, so it is the number to quote.
    """
    if len(judge_labels) != len(human_labels):
        raise ValueError("label sequences must be the same length")
    n = len(judge_labels)
    if n == 0:
        return {"agreement": 0.0, "kappa": 0.0, "n": 0}

    observed = sum(1 for j, h in zip(judge_labels, human_labels) if j == h) / n
    labels = set(judge_labels) | set(human_labels)
    expected = sum(
        (judge_labels.count(label) / n) * (human_labels.count(label) / n)
        for label in labels
    )
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    return {"agreement": observed, "kappa": kappa, "n": n}
