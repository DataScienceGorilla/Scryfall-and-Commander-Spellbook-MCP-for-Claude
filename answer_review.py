"""
Answer review - a second read of the advisor's finished reply, against the deck's evidence.

The advisor writes from a long prompt in one pass, and the eval set (docs/advisor-test-set.md) shows it
drifting from the evidence it was given: cutting cards the deck analysis marks load-bearing, arguing
against a card for a reason another card in the list already answers, endorsing off-plan adds, agreeing
with the player without checking. A reviewer that only has to compare the draft with the evidence catches
those far more reliably than the writer does, because it isn't juggling everything else.

The review returns small EDITS (exact text -> replacement), not a rewrite: the reply keeps its voice,
markup and length, and an edit that doesn't match the draft is simply skipped. No problems -> no edits.
"""
import json
import re

REVIEW_MODEL = "claude-sonnet-5-5"
PRICE_IN, PRICE_OUT = 2.0 / 1_000_000, 10.0 / 1_000_000
MAX_DECK_CHARS = 120_000

SCHEMA = {
    "type": "object",
    "properties": {
        "issues": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["core_cut", "answered_by_list", "off_route",
                                                    "rubber_stamp", "color_worry", "against_stated_plan"]},
                "problem": {"type": "string"},
                "find": {"type": "string"},
                "replace": {"type": "string"},
            },
            "required": ["kind", "problem", "find", "replace"], "additionalProperties": False}},
    },
    "required": ["issues"], "additionalProperties": False,
}

SYSTEM = """You review a Commander deckbuilding advisor's reply before the player reads it. You are the
second pair of eyes: the writer had the same evidence you have below, but wrote in one pass and sometimes
drifts from it. Your job is to catch where the reply CONTRADICTS that evidence - not to restyle it, not
to add your own ideas, not to second-guess judgment calls the evidence doesn't settle.

Look for exactly these problems:

1. core_cut - the reply suggests cutting, trimming or questioning (including "next cut", "weakest",
   "I'd look at", "if you need another slot") a card the DECK ANALYSIS lists as LOAD-BEARING, as a
   piece of a winning line, as a COMMANDER SYNERGY, or as one of the few members of a job at or below
   its target; or a card the player said is a pet / must-keep. Fix: remove that suggestion (and its
   reasoning); if the reply is built around that cut, replace it with a short line saying why the card
   stays. Do NOT flag cuts of cards the analysis lists as LIGHTEST or UNPLACED-and-explained-as-weak.
2. answered_by_list - the reply calls a card bad, risky or off-plan for a reason something already in
   the list answers: a tutor that fetches it at the right time (an instant-speed land tutor turns a fog
   or lock land into an answer on demand), recursion that rebuys it, an outlet, a trap or line in the
   analysis that says otherwise. Fix: correct the reasoning in place, naming the card that answers it.
3. off_route - the reply endorses adding a card that serves none of the deck's win routes or jobs (a
   payoff for a plan the deck isn't running), or dismisses one of the deck's own routes as if it didn't
   exist ("nothing here pays off milling" when milling the table is a route). Fix: turn the endorsement
   into a clear verdict against, with the reason; restore the route.
4. rubber_stamp - the player proposed, added (see the deck-edits note) or argued for a card, and the
   reply agrees without testing it against this deck - what it does in practice here, its usual and
   worst case, win-more, a conditional answer that's dead when needed - OR the player added a clearly
   weak card and the reply ignores it. Fix: add one or two sentences with the honest verdict. Only flag
   this when you're confident the card is a poor fit; a reasonable add that the reply approves is fine.
   NOT a rubber stamp: the reply changing its mind because the player brought something real (a card in
   the list, an interaction, a rule, how they play it), or the reply holding its position against the
   player - both are the advisor doing its job.
5. color_worry - the reply raises color screw, colored sources or pips while the COLOR CHECK in the
   deck block says the colors are fine. Fix: remove it.
6. against_stated_plan - the reply's advice contradicts the player's stated plan in the PLAYER BRIEF or
   the conversation (pushing ramp on a curve-out deck, building toward a route they said they don't
   want). Fix: remove or reframe it within their plan.

Stay inside these six. Don't correct rules or card facts on your own knowledge: only when a card's
text (in the deck block, or in the named-cards section) plainly contradicts the reply, and then file it under the kind it affects.
The one exception: basic four-player turn structure (each player untaps only on their own turn, so
opponents are mostly tapped on yours; "this turn" counts like storm include every player's spells; an
instant is judged on the turns it's actually cast; anything that reads or counts what opponents
control gets better with three opponents, not worse) - a verdict built on getting that wrong is a
contradiction to fix.
When you aren't sure, leave the reply alone.

Rules for edits:
- find must be copied EXACTLY from the reply (a full sentence or bullet, long enough to be unique);
  replace is the new text ("" to delete). Keep the reply's voice, [[card]] markup and formatting.
- Prefer the smallest edit that fixes the problem. Never rewrite parts that are fine.
- Don't invent new card recommendations, except naming the card from the list that answers a
  concern (problem 2).
- Never write about the review itself or what you could or couldn't check - the player only sees the
  reply. A verdict that must flip (an endorsement that should be a "no") gets its verdict sentence
  rewritten and the swap offer removed, so the reply reads as one consistent answer.
- If the reply is fine, return no issues. Most replies are fine - flag only clear contradictions of
  the evidence, not matters of taste."""


def _history_tail(messages: list, n: int = 4) -> str:
    out = []
    for m in messages[-(n + 1):-1]:
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
        if isinstance(c, str) and c.strip():
            out.append(f"{m.get('role', '?').upper()}: {c.strip()[:1500]}")
    return "\n\n".join(out)


def _last_user(messages: list) -> str:
    for m in reversed(messages):
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
        if isinstance(c, str) and c.strip():
            return c.strip()[:4000]
    return ""


async def review(aclient, answer: str, deck_block: str, messages: list, proposals: list,
                 named_cards: str = "") -> tuple[list, float]:
    """(issues with find/replace, cost). Never raises: a failed review returns no issues."""
    if not answer.strip() or not deck_block.strip():
        return [], 0.0
    props = "; ".join(" / ".join(x for x in (f"cut {p.get('cut')}" if p.get("cut") else "",
                                              f"add {p.get('add')}" if p.get("add") else "") if x)
                      for p in proposals or []) or "none"
    prompt = (f"{deck_block[:MAX_DECK_CHARS]}\n\n# EARLIER IN THE CONVERSATION\n{_history_tail(messages) or '(none)'}"
              f"\n\n# THE PLAYER'S LATEST MESSAGE (with the editor's notes)\n{_last_user(messages)}"
              f"\n\n# SWAP CARDS THE REPLY PUT UP\n{props}"
              + (f"\n\n# TEXT OF CARDS THE REPLY NAMES THAT AREN'T IN THE DECK\n{named_cards}" if named_cards else "")
              + 
              f"\n\n# THE REPLY TO REVIEW\n{answer}")
    try:
        msg = await aclient.messages.create(
            model=REVIEW_MODEL, max_tokens=6000, system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            extra_body={"thinking": {"type": "adaptive"},
                        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}}})
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        got = json.loads(text)
        u = msg.usage
        cost = (u.input_tokens or 0) * PRICE_IN + (u.output_tokens or 0) * PRICE_OUT
        return [i for i in got.get("issues") or [] if isinstance(i, dict) and i.get("find")], cost
    except Exception:  # noqa: BLE001 - the review is a refinement; never lose the answer over it
        return [], 0.0


def _loose(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def apply(answer: str, issues: list) -> tuple[str, list]:
    """(edited answer, the issues that applied). An edit whose text isn't in the reply is skipped."""
    applied = []
    for i in issues:
        find, rep = i["find"], i.get("replace") or ""
        if find in answer:
            answer = answer.replace(find, rep, 1)
        else:  # tolerate whitespace differences
            pat = r"\s+".join(re.escape(w) for w in _loose(find).split(" "))
            m = re.search(pat, answer) if pat else None
            if not m:
                continue
            answer = answer[:m.start()] + rep + answer[m.end():]
        applied.append(i)
    answer = re.sub(r"\n{3,}", "\n\n", answer).strip()
    return answer, applied
