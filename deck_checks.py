"""
Deterministic deck checks the advisor gets as facts instead of having to reason them out
(docs/prompt-audit.md, section A; the cases in docs/advisor-test-set.md):

- combo completions: an add that completes a Commander Spellbook combo with cards already in the
  deck is flagged in the tool results the model reads, and noted under the answer if it still
  recommends one without saying so (stumble 1: Dakmor Salvage next to The Gitrog Monster).
- color sources: colored sources against the deck's pip demand, with a verdict, so the advisor
  doesn't guess about color screw from double pips (stumble 6: Kwia).
"""
import re

# --- combo completions --------------------------------------------------------------------------

_COMBO_WORDS = re.compile(r"\b(combo|combos|infinite|loop|loops|wins? the game)\b", re.I)


def _describe(c: dict) -> str:
    what = ", ".join(c.get("produces") or []) or "a combo"
    needs = f" (also needs {', '.join(c['needs'])})" if c.get("needs") else ""
    kind = "two-card combo" if c.get("pieces") == 2 else f"{c.get('pieces')}-card combo"
    return f"{c['card']} + {' + '.join(c.get('with') or [])}: {kind} -> {what}{needs}"


def _smallest(combos: list[dict]) -> dict:
    """The combo a card completes with the fewest pieces (the one that matters for the bracket)."""
    return min(combos, key=lambda c: c.get("pieces") or 99)


def _more(combos: list[dict]) -> str:
    return f" (and {len(combos) - 1} larger combo{'s' if len(combos) > 2 else ''})" if len(combos) > 1 else ""


def _mentioned(text: str, completions: dict) -> list[str]:
    """Keys of `completions` whose card name appears in text (whole-name match, case-insensitive)."""
    low = text.lower()
    return [k for k in completions if re.search(r"(?<![\w'])" + re.escape(k) + r"(?![\w'])", low)]


def tool_note(result: str, completions: dict) -> str:
    """Appended to a card-lookup tool result: which of the cards in it would complete a combo."""
    if not completions or not isinstance(result, str):
        return ""
    hits = _mentioned(result, completions)
    if not hits:
        return ""
    lines = [_describe(_smallest(completions[k])) + _more(completions[k]) for k in hits][:8]
    return ("\n\nCOMBO CHECK (computed from Commander Spellbook for this deck): these cards in the result would "
            "COMPLETE a combo with cards already in the deck. If you recommend one, say it makes a combo and "
            "what it does, and weigh it against the target bracket:\n- " + "\n- ".join(lines))


def answer_note(answer: str, completions: dict, deck_names: set[str]) -> str:
    """A note to append under the answer for any recommended card (named in [[ ]], not in the deck) that
    completes a combo when the answer doesn't mention the combo near it. '' when nothing to add."""
    if not completions or not answer:
        return ""
    named = {m.strip().lower() for m in re.findall(r"\[\[([^\]]+)\]\]", answer)}
    missed = []
    for key in named & set(completions):
        if key in deck_names:
            continue
        pos = answer.lower().find(key)
        window = answer[max(0, pos - 400): pos + 400] if pos >= 0 else answer
        partners = {p.lower() for c in completions[key] for p in c.get("with") or []}
        if _COMBO_WORDS.search(window) and any(p in window.lower() for p in partners):
            continue  # the answer already names the combo next to the card
        missed.append(_smallest(completions[key]))
    if not missed:
        return ""
    parts = [f"adding [[{c['card']}]] completes a "
             + ("two-card combo" if c.get("pieces") == 2 else f"{c.get('pieces')}-card combo")
             + " with " + " and ".join(f"[[{w}]]" for w in c.get("with") or []) + ", already in your deck"
             + (f" ({', '.join(c.get('produces') or [])})" if c.get("produces") else "")
             for c in missed[:4]]
    return ("\n\n_(Combo check: " + "; ".join(parts) + ". Worth checking against your bracket before "
            "adding it.)_")


# --- color sources -------------------------------------------------------------------------------

COLORS = "WUBRG"
# Your rule of thumb (2026-12-10): in two colors, double pips aren't a real problem; it starts to matter
# around three or four pips of one color. So only 3+ pip costs get a source check, plus a floor for any
# color the deck casts at all. Absolute counts, not shares: in three colors, shared duals make every
# color's share look small. Tune these against the eval cases.
HEAVY_PIPS = 3
HEAVY_MIN_SOURCES = 20   # sources of a color wanted when the deck runs 3+ pip costs in it
MIN_SOURCES = 15         # below this, even single-pip cards of the color get stuck
CHEAP_SOURCE_MV = 2      # nonland mana producers counted as sources: dorks and rocks up to this mana value


def _pips(mana_cost: str) -> dict[str, int]:
    """Colored pips per color; hybrid and Phyrexian symbols aren't counted (they can be paid otherwise)."""
    out = {c: 0 for c in COLORS}
    for sym in re.findall(r"\{([^}]+)\}", mana_cost or ""):
        if sym in out:
            out[sym] += 1
    return out


def color_lines(cards: list[dict], identity: str) -> list[str]:
    """The CURRENT DECK block's COLOR CHECK: sources vs. pip demand per color, and a verdict. [] for a
    mono-colored or colorless deck, where there's nothing to balance."""
    colors = [c for c in COLORS if c in (identity or "")]
    if len(colors) < 2:
        return []
    sources = {c: 0 for c in colors}
    demand = {c: 0 for c in colors}
    heavy: dict[str, list[str]] = {c: [] for c in colors}
    for card in cards:
        if not isinstance(card, dict):
            continue
        qty = int(card.get("qty") or 1)
        made = set(card.get("produced_mana") or [])
        if card.get("is_land") and (card.get("sim") or {}).get("fetch"):
            # a fetchland makes no mana itself; count it for every deck color (an approximation: most
            # fetches find a land of either of their types, and dual-typed lands cover the rest)
            made = set(colors)
        cheap = (card.get("cmc") or 0) <= CHEAP_SOURCE_MV
        if card.get("is_land") or (made and cheap):
            for c in colors:
                if c in made:
                    sources[c] += qty
        if card.get("is_land"):
            continue
        pips = _pips(card.get("mana_cost") or "")
        for c in colors:
            demand[c] += pips[c] * qty
            if pips[c] >= HEAVY_PIPS:
                heavy[c].append(f"{card.get('name')} ({pips[c]}{c})")
    verdicts, problems = [], []
    for c in colors:
        notes = []
        if demand[c] and sources[c] < MIN_SOURCES:
            notes.append(f"LIGHT: {sources[c]} sources, want ~{MIN_SOURCES}")
        if heavy[c] and sources[c] < HEAVY_MIN_SOURCES:
            notes.append(f"SHORT for {', '.join(heavy[c][:4])}: {sources[c]} sources, want ~{HEAVY_MIN_SOURCES}")
        verdicts.append(f"{c}: {sources[c]} sources, {demand[c]} pips" + (f" - {'; '.join(notes)}" if notes else " - fine"))
        problems += notes
    head = ("COLOR CHECK (computed; lands plus dorks/rocks up to 2 mana): " + " | ".join(verdicts))
    if problems:
        return [head, "  -> Only the colors marked LIGHT or SHORT are a real color risk; raise color only for those."]
    return [head, "  -> Colors are fine. Don't raise color screw, colored sources or double pips (WW/GG) as a "
                  "problem or as a reason to cut a card; double pips in two colors aren't a real risk."]
