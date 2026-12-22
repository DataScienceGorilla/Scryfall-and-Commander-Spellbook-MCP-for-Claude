"""Attach the Comprehensive Rules that govern a deck's tricky interactions - deterministically.

The model almost never calls mtg_rules_search on its own (6 calls in 721 production answers), and
on the deckbuilding surface it has every card's Oracle text in context, so it never feels unsure.
That is exactly where it misvalued cards (a doubled "becomes 4/4" trigger sold as value). So instead
of hoping for a tool call, scan the cards' text for interaction patterns and put the exact rules -
pulled from the same rules corpus mtg_rules_search uses - next to the cards they apply to.

- deck_block(details, collection): the block for the CURRENT DECK context (rule text + value note).
- tool_notes(text): a short note appended to scryfall_get_card / scryfall_search_cards results, so
  candidate cards (not just deck cards) get the same treatment.
"""
from __future__ import annotations

import re

# Each hook: oracle-text pattern -> the rules that settle it + what it means for card value.
HOOKS = [
    {
        "key": "doubling",
        "title": "Trigger doublers / repeated triggers",
        "pattern": r"triggers? an additional time|copy target triggered ability|triggered abilit(?:y|ies)[^.]{0,60}twice",
        "rules": ["603.2d", "113.3b", "113.3c"],
        "note": "A doubled trigger is only worth more if the second resolution ADDS something. Cumulative "
                "effects (tokens, counters, cards, damage, life, mana, +N/+N) double; idempotent ones (set "
                "P/T, become a creature, gain a keyword like double strike or flying) do nothing the second "
                "time - unless the second copy can pick NEW targets. Trigger doublers never touch ACTIVATED "
                "abilities ('{cost}: effect', e.g. a tap ability) or static abilities.",
    },
    {
        "key": "set_pt",
        "title": "Effects that set power/toughness (layer 7)",
        "pattern": r"base power and toughness|\bbecomes? (?:an? )?(?:\d+|X)/(?:\d+|X)\b|power and toughness (?:are )?each equal"
                   r"|(?:is|are|become) (?:an? )?\d+/\d+",
        "rules": ["613.4a", "613.4b", "613.4c", "613.4d"],
        "note": "Setting P/T (7b) happens BEFORE counters and +N/+N effects (7c), regardless of timestamp - so "
                "+1/+1 counters, anthems and pumps still apply on top of a 'becomes X/X' or 'base P/T' effect. "
                "Setting P/T twice is the same as once (idempotent - no value from doublers).",
    },
    {
        "key": "copy",
        "title": "Copy effects",
        "pattern": r"\bcopy of\b|\bcopies of\b|\bmyriad\b",
        "rules": ["707.2", "704.5j"],
        "note": "A plain copy of a legendary creature is legendary too, so the legend rule keeps only one. "
                "Copies whose text says 'except it isn't legendary' (or that it isn't legendary) dodge that. "
                "Read each card's exact wording - some only target NONLEGENDARY creatures.",
    },
    {
        "key": "enters_attacking",
        "title": "Creatures put onto the battlefield attacking",
        "pattern": r"tapped and attacking|onto the battlefield attacking|enters? (?:the battlefield )?attacking",
        "rules": ["508.4"],
        "note": "These were never DECLARED as attackers: 'whenever a creature attacks' triggers don't fire for "
                "them and attack costs (Ghostly Prison) don't apply. Triggers on 'whenever you attack' fire "
                "from the declared attackers.",
    },
]
for _h in HOOKS:
    _h["rx"] = re.compile(_h["pattern"], re.I)

# A card line in scryfall_get_decklist_details: "[WU] Name {cost} - Type [P/T]: text"
_DETAIL_LINE = re.compile(r"^\[[^\]]*\] (.+?) (?:\{[^}]*\})* ?- (.*)$")

_RULE_TEXT: dict[str, str] = {}


def rule_text(collection, number: str) -> str:
    """Exact text of one rule from the rules corpus (by number; some subrules are folded into a
    neighbouring chunk, so fall back to finding 'N. ' inside a document)."""
    if number in _RULE_TEXT:
        return _RULE_TEXT[number]
    text = ""
    if collection is not None:
        try:
            got = collection.get(where={"rule_number": number}, include=["documents"])
            docs = got.get("documents") or []
            if docs:
                text = docs[0].split("): ", 1)[-1]
            else:
                got = collection.get(where_document={"$contains": f"{number}. "}, include=["documents"])
                for d in got.get("documents") or []:
                    i = d.find(f"{number}. ")
                    if i >= 0:
                        rest = d[i + len(number) + 2:]
                        nxt = re.search(r"\s\d{3}\.\d+[a-z]?\.? ", rest)
                        text = rest[: nxt.start()] if nxt else rest
                        break
        except Exception:
            text = ""
    text = " ".join(text.split())
    if len(text) > 420:  # whole sentences only
        cut = text.rfind(". ", 0, 420)
        text = text[: cut + 1] if cut > 100 else text[:420] + "..."
    _RULE_TEXT[number] = text
    return text


def _card_lines(text: str) -> list[tuple[str, str]]:
    out = []
    for line in str(text).splitlines():
        m = _DETAIL_LINE.match(line.strip())
        if m:
            out.append((m.group(1).replace("[GAME CHANGER]", "").strip(), m.group(2)))
    return out


def matches(text: str) -> list[tuple[dict, list[str]]]:
    """[(hook, [card names])] for hooks whose pattern appears in some card's text. Takes decklist
    details (one card per line) or a single scryfall_get_card result ('**Name** {cost}' + text)."""
    cards = _card_lines(text)
    if not cards:
        m = re.match(r"\s*\*\*(.+?)\*\*", str(text))
        if m:
            cards = [(m.group(1), str(text).split("Price:")[0])]
    out = []
    for h in HOOKS:
        names = [n for n, body in cards if h["rx"].search(body)]
        if names:
            out.append((h, names))
    return out


def deck_block(details: str, collection) -> str:
    found = matches(details)
    if not found:
        return ""
    lines = ["", "# RULES THAT GOVERN THIS DECK'S INTERACTIONS (exact Comprehensive Rules, attached because "
                 "these cards are in the deck - value the cards by these rules, not by memory; "
                 "mtg_rules_search has the rest)"]
    for h, names in found:
        shown = ", ".join(names[:12]) + (f" (+{len(names) - 12} more)" if len(names) > 12 else "")
        lines.append(f"## {h['title']} - in this deck: {shown}")
        for n in h["rules"]:
            t = rule_text(collection, n)
            if t:
                lines.append(f"CR {n}: {t}")
        lines.append(f"Card value: {h['note']}")
    return "\n".join(lines)


def tool_notes(text: str) -> str:
    """Short rules notes for card lookup results (no CR text - just the rule numbers + value note)."""
    found = matches(text)
    if not found:
        return ""
    lines = ["", "RULES NOTES (auto-attached for the cards above - check before valuing them):"]
    for h, names in found:
        lines.append(f"- {', '.join(names[:8])}: {h['note']} (CR {', '.join(h['rules'])}; "
                     f"mtg_rules_search for more)")
    return "\n".join(lines)
