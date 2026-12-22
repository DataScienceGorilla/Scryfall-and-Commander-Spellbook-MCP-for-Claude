"""
The Commander brackets, the Game Changers list and the ban-list corrections: one source of truth.

From the Commander Format Panel's December 14, 2026 posts ("Commander Banned and Restricted
Announcement" and "Commander Brackets Beta Update", magic.wizards.com). Next check-ins:
March 8, June 21, October 4 and December 13, 2027 - update this file then.

Scryfall's card records lag the announcement (the day after, Griselbrand still came back
"banned" and not a Game Changer), so `normalize_card` overrides its flags with this list on
every Scryfall response the app reads (see mtg_tools._PacedTransport).
"""

UPDATED = "2026-12-14"

# --- Game Changers, by the official category (each card in exactly one, as the official table lists it)
GC_CATEGORIES = {
    "disruption": ("Disruption", "Makes it hard to interact with you, or hard for others to play their game."),
    "tutors": ("Tutors", "Searches the library: raises consistency."),
    "resource": ("Resource Advantage", "Tremendous resource advantage, immediately or snowballing."),
    "fast_mana": ("Permanent Fast Mana", "Permanents that accelerate mana."),
    "combo": ("Combo Pieces", "Cards whose main job is to be part of a combo."),
}

_GC_BY_CATEGORY = {
    "disruption": [
        "Aura Shards", "Braids, Cabal Minion", "Cyclonic Rift", "Drannith Magistrate", "Farewell",
        "Fierce Guardianship", "Force of Will", "Glacial Chasm", "Grand Arbiter Augustin IV", "Humility",
        "Narset, Parter of Veils", "Notion Thief", "Opposition Agent", "Orcish Bowmasters",
        "Teferi's Protection", "Tergrid, God of Fright", "The Tabernacle at Pendrell Vale",
    ],
    "tutors": [
        "Crop Rotation", "Demonic Consultation", "Demonic Tutor", "Enlightened Tutor", "Entomb", "Gamble",
        "Gifts Ungiven", "Imperial Seal", "Intuition", "Mystical Tutor", "Natural Order",
        "Survival of the Fittest", "Tainted Pact", "Vampiric Tutor", "Worldly Tutor",
    ],
    "resource": [
        "Bolas's Citadel", "Field of the Dead", "Griselbrand", "Jeska's Will", "Mana Drain", "Necropotence",
        "Rhystic Study", "Seedborn Muse", "Smothering Tithe", "Sylvan Primordial", "The One Ring",
    ],
    "fast_mana": [
        "Ancient Tomb", "Chrome Mox", "Gaea's Cradle", "Gemstone Caverns", "Grim Monolith",
        "Lion's Eye Diamond", "Mana Vault", "Mishra's Workshop", "Mox Amber", "Mox Diamond", "Mox Opal",
        "Serra's Sanctum",
    ],
    "combo": ["Ad Nauseam", "Displacer Kitten", "Thassa's Oracle", "Underworld Breach"],
}

GAME_CHANGERS = {name: cat for cat, names in _GC_BY_CATEGORY.items() for name in names}
GC_ADDED = ["Griselbrand", "Sylvan Primordial", "Entomb", "Demonic Consultation", "Tainted Pact",
            "Displacer Kitten", "Mana Drain", "Mox Opal", "Mox Amber", "Gemstone Caverns"]
GC_REMOVED = ["Biorhythm", "Coalition Victory", "Consecrated Sphinx", "Panoptic Mirror"]

# --- Ban list (Commander). Conspiracies, ante cards and offensive cards are banned too (Scryfall has those).
BANNED = {
    "Ancestral Recall", "Balance", "Black Lotus", "Channel", "Chaos Orb", "Dockside Extortionist",
    "Emrakul, the Aeons Torn", "Erayo, Soratami Ascendant", "Falling Star", "Fastbond", "Flash",
    "Golos, Tireless Pilgrim", "Hullbreacher", "Iona, Shield of Emeria", "Jeweled Lotus", "Karakas",
    "Leovold, Emissary of Trest", "Library of Alexandria", "Limited Resources", "Mana Crypt", "Mox Emerald",
    "Mox Jet", "Mox Pearl", "Mox Ruby", "Mox Sapphire", "Nadu, Winged Wisdom", "Paradox Engine",
    "Primeval Titan", "Prophet of Kruphix", "Recurring Nightmare", "Rofellos, Llanowar Emissary",
    "Shahrazad", "Sundering Titan", "Time Vault", "Time Walk", "Tinker", "Tolarian Academy",
    "Trade Secrets", "Upheaval", "Yawgmoth's Bargain",
}
BANNED_AS_COMPANION = {"Lutri, the Spellchaser"}
UNBANNED = {"Griselbrand", "Sylvan Primordial"}  # Dec 14, 2026 - legal, and now Game Changers

# --- The brackets. "Unless players agree otherwise" applies to all of them.
BRACKETS = {
    1: {"name": "Exhibition", "turns": 9, "gc_max": 0, "fast_mana_max": 0,
        "two_card_combos": False, "extra_turns": False, "mld": False,
        "intent": "Guided by flavor, novelty and entertainment, not power. Theme first; legality and "
                  "commander rules can flex by pod."},
    2: {"name": "Battlecruiser", "turns": 8, "gc_max": 0, "fast_mana_max": 0,
        "two_card_combos": False, "extra_turns": False, "mld": False,
        "intent": "Low early-game pressure; wins are incremental and set up over several turns. "
                  "No longer tied to precon power."},
    3: {"name": "Clash", "turns": 7, "gc_max": 3, "fast_mana_max": 0,
        "two_card_combos": False, "extra_turns": False, "mld": False,
        "intent": "A lot more disruption, consistency and power."},
    4: {"name": "High-Power", "turns": 5, "gc_max": 6, "fast_mana_max": 3,
        "two_card_combos": True, "extra_turns": True, "mld": False,
        "intent": "Explosive, powerful, well-tuned decks - but not the strongest possible."},
    5: {"name": "Unlimited", "turns": None, "gc_max": None, "fast_mana_max": None,
        "two_card_combos": True, "extra_turns": True, "mld": True,
        "intent": "You're trying to win. Includes cEDH but isn't limited to it; games can end very "
                  "quickly."},
}
DEFAULT_BRACKET = 3


def window(bracket) -> tuple[int, int] | None:
    """The turns games at this bracket are usually won in: "~N turns of setup before anyone loses" means N
    full rotations finish first, so wins land on turn N+1, or N+2 for a deck that has put real pressure on
    the table by then (B4: turns 6-7). Turn N itself is a god hand, never the aim. None for B5, which has no
    setup expectation."""
    t = BRACKETS.get(bracket if bracket in BRACKETS else DEFAULT_BRACKET)["turns"]
    return (t + 1, t + 2) if t else None


def pace_text(bracket) -> str:
    """The bracket's pace, in words, for prompts and the deck analysis."""
    w = window(bracket)
    if not w:
        return "no setup expectation - games can end very quickly"
    a, b = w
    return (f"wins usually land on turn {a}-{b} (turn {a - 1} only off a god hand - don't build toward it); by turn "
            f"{b} a deck should be winning, stopping a win, or putting real pressure on the table (a control deck "
            "instead drags the game past it)")


def front(name: str) -> str:
    """A card's front-face name ("Tergrid, God of Fright // Tergrid's Lantern" -> "Tergrid, God of Fright")."""
    return (name or "").split(" // ")[0].strip()


_GC_LOWER = {n.lower(): c for n, c in GAME_CHANGERS.items()}
_BANNED_LOWER = {n.lower() for n in BANNED}
_UNBANNED_LOWER = {n.lower() for n in UNBANNED}


def is_game_changer(name: str) -> bool:
    return front(name).lower() in _GC_LOWER


def gc_category(name: str) -> str | None:
    """'disruption' | 'tutors' | 'resource' | 'fast_mana' | 'combo', or None."""
    return _GC_LOWER.get(front(name).lower())


def is_banned(name: str) -> bool:
    return front(name).lower() in _BANNED_LOWER


def label(bracket: int | None) -> str:
    b = BRACKETS.get(bracket or 0)
    return f"Bracket {bracket} ({b['name']})" if b else "Bracket not set"


def normalize_card(card: dict) -> dict:
    """Bring one Scryfall card object in line with this file (in place; returns it)."""
    if not isinstance(card, dict) or card.get("object") != "card":
        return card
    name = front(card.get("name", "")).lower()
    card["game_changer"] = name in _GC_LOWER
    legal = card.get("legalities")
    if isinstance(legal, dict):
        if name in _UNBANNED_LOWER and legal.get("commander") == "banned":
            legal["commander"] = "legal"
        elif name in _BANNED_LOWER:
            legal["commander"] = "banned"
    return card


def normalize_payload(data):
    """Normalize every card in a Scryfall response (a card, a list, or a collection)."""
    if isinstance(data, dict):
        if data.get("object") == "card":
            normalize_card(data)
        items = data.get("data")
        for c in items if isinstance(items, list) else []:
            normalize_card(c)
    return data


def gc_counts(names) -> tuple[int, int]:
    """(Game Changers, of which Permanent Fast Mana) among these card names."""
    cats = [gc_category(n) for n in names]
    return sum(1 for c in cats if c), sum(1 for c in cats if c == "fast_mana")


def can_add_gc(bracket: int | None, deck_names, card_name: str) -> bool:
    """Whether adding this card keeps the deck inside the bracket's Game Changer limits."""
    cat = gc_category(card_name)
    if not cat:
        return True
    b = BRACKETS.get(bracket or 0)
    if not b or b["gc_max"] is None:
        return True
    total, fast = gc_counts(deck_names)
    if total + 1 > b["gc_max"]:
        return False
    return not (cat == "fast_mana" and fast + 1 > b["fast_mana_max"])


def gc_room(bracket: int | None, deck_names) -> tuple[int, int]:
    """(Game Changer slots left, Permanent Fast Mana slots left); 99 = no limit."""
    b = BRACKETS.get(bracket or 0)
    if not b or b["gc_max"] is None:
        return 99, 99
    total, fast = gc_counts(deck_names)
    room = max(0, b["gc_max"] - total)
    return room, min(room, max(0, b["fast_mana_max"] - fast))


def violations(bracket: int | None, names) -> list[str]:
    """Game Changer / ban problems for this list at this bracket (combos, MLD and extra turns are
    judged elsewhere - they need card text, not names)."""
    out = []
    banned = sorted({front(n) for n in names if is_banned(n)})
    if banned:
        out.append("banned in Commander: " + ", ".join(banned))
    b = BRACKETS.get(bracket or 0)
    if not b or b["gc_max"] is None:
        return out
    gcs = sorted({front(n) for n in names if is_game_changer(n)})
    fast = [n for n in gcs if gc_category(n) == "fast_mana"]
    if len(gcs) > b["gc_max"]:
        out.append(f"{len(gcs)} Game Changers, {label(bracket)} allows {b['gc_max']}: " + ", ".join(gcs))
    if len(fast) > b["fast_mana_max"]:
        out.append(f"{len(fast)} Permanent Fast Mana Game Changers, {label(bracket)} allows "
                   f"{b['fast_mana_max']}: " + ", ".join(fast))
    return out


def bracket_line(bracket: int) -> str:
    """One bracket's rules as a single line, for prompts."""
    b = BRACKETS[bracket]
    if b["gc_max"] is None:
        return f"B{bracket} {b['name']}: no restrictions whatsoever. {b['intent']}"
    gc = "0 Game Changers" if b["gc_max"] == 0 else f"up to {b['gc_max']} Game Changers"
    if b["gc_max"]:
        gc += (", none of them Permanent Fast Mana" if b["fast_mana_max"] == 0
               else f", up to {b['fast_mana_max']} of them Permanent Fast Mana")
    rules = [f"~{b['turns']} turns of setup before anyone loses: {pace_text(bracket)}", gc]
    if not b["extra_turns"]:
        rules.append("no intent to take multiple extra turns")
    if not b["two_card_combos"]:
        rules.append("NO two-card combos")
    else:
        rules.append("extra turns and combos fully allowed")
    if not b["mld"]:
        rules.append("no mass land denial")
    return f"B{bracket} {b['name']}: " + "; ".join(rules) + f". {b['intent']}"


def gc_list_text() -> str:
    return "\n".join(f"- {GC_CATEGORIES[c][0]} ({GC_CATEGORIES[c][1]}): " + "; ".join(ns)
                     for c, ns in _GC_BY_CATEGORY.items())


def rules_text() -> str:
    """The full bracket rules block for system prompts."""
    return (
        f"Commander Brackets (beta, updated {UPDATED}; all rules apply 'unless players agree otherwise'):\n"
        + "\n".join("- " + bracket_line(b) for b in BRACKETS) + "\n"
        "Notes on the rules:\n"
        "- Two-card combos: B1-B3 bar them outright - there is no longer an 'early game' exception, and "
        "the rule doesn't say 'infinite'. Read it as two cards that together win, lock the game or loop "
        "(what Commander Spellbook lists as a two-card combo); the panel frames it as intent - you built "
        "the deck for those two cards to meet. A combo that only works with an OPPONENT's cards isn't barred. "
        "Combos of three or more cards are not restricted by this rule at any bracket.\n"
        "- Extra turns: the question is 'do you intend to take more than one additional turn?' Rule of thumb: "
        "at most one extra-turn card in B1-B3. One Time Warp is fine; two, or one plus a way to recur or "
        "copy it, is not.\n"
        "- Tutors have no separate limit: the strong ones are Game Changers (Tutors category) and count "
        "against the cap. Other tutors are fine at any bracket.\n"
        "- Sol Ring is not a Game Changer, and there is no fast-mana limit outside the Game Changers list.\n"
        "- Old names: B2 was 'Core', B3 'Upgraded', B4 'Optimized', B5 'cEDH'. Old B4 and B5 merged into "
        "B5 Unlimited; the new B4 High-Power is a capped tier between Clash and Unlimited.\n"
        f"- Recent changes: Griselbrand and Sylvan Primordial UNBANNED (both now Game Changers). "
        f"Added to Game Changers: {', '.join(GC_ADDED)}. Removed (no longer Game Changers): "
        f"{', '.join(GC_REMOVED)}."
    )
