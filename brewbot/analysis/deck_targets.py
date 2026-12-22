"""
The deck's UTILITY buckets and its computed TARGETS - the numbers half of the plan.

The plan splits a deck three ways (Rebel Lily's structure, BDD's philosophy for the plan itself):
  - LANDS: their own category (deck_insight.is_land_card); an MDFC is a land first and also counts
    toward its spell side's job.
  - UTILITY: Ramp, Card draw and Interaction (protection included). Membership comes from Scryfall's
    human-curated oracle tags (role_index), never from a model, so a card sits in the same bucket in
    every deck.
  - GAMEPLAN SKILLS: the 1-4 categories the deck's win needs (BDD's character sheet). The model names
    them; this module sizes them.

Every target here is CALCULATED from the commander and the plan, not guessed:
  - mana threshold: the mana the deck needs before its plan starts (Lily's operational threshold) -
    the commander's mana value, or the plan's flip cards when they cost more;
  - the turn it should get there, from the bracket's pressure;
  - lands and ramp: the fewest mana slots that reach the threshold on time in a seeded simulation, with
    enough lands for a keepable opening hand (Lily: lands and ramp trade against each other);
  - card draw: enough to put the primary winning line together by the win turn (computed in
    deck_insight.compute, where the line odds live);
  - interaction: a baseline moved by the plan's stance (BDD: "am I the problem, or stopping it?");
  - each skill: enough copies to see one by the turn the plan needs it (BDD's 12 / 9 / 6 maths).
"""
import functools
from math import comb

import numpy as np

UTILITY = [
    ("ramp", "Ramp", "Mana or lands beyond one land drop a turn: rocks, dorks, land ramp, cost reducers, "
                     "rituals, Treasure (Scryfall tags; lands themselves never count)"),
    ("card_flow", "Card draw", "Card advantage, dig and refills (Scryfall tags, plus cheap dig spells)"),
    ("interaction", "Interaction", "Removal, counters, board wipes and protection (Scryfall tags)"),
]
UTILITY_KEYS = [k for k, _, _ in UTILITY]
_OTAG_TO_UTILITY = {"Ramp": "ramp", "Draw": "card_flow", "Target Interaction": "interaction",
                    "Mass Interaction": "interaction", "Protection": "interaction"}

# The turn each bracket expects a deck to be executing its plan (its "pressure"): later tables give
# more time to reach the threshold. From the brackets' own game lengths (Dec 2026: B1 ~9 turns of setup,
# B2 ~8, B3 ~7, B4 ~5, B5 Unlimited can end very fast).
PRESSURE_TURN = {1: 7, 2: 6, 3: 5, 4: 4, 5: 3}
# BDD's total mana test: roughly the mana you'll have across a whole game at each bracket.
MANA_BUDGET = {1: 50, 2: 45, 3: 35, 4: 15, 5: 10}

KEEP_GOAL = 0.76      # an opening hand with 2+ lands this often (mulligans cover the rest)
SKILL_GOAL = 0.70     # see one of a CORE skill by the turn it's needed (BDD's ~70%)
SUPPORT_GOAL = 0.50   # see one of a SUPPORT skill by the win turn about half the time
RAMP_FLOOR = 8        # ramp even a cheap commander wants (two spells a turn sooner; Lily's lowest count)
LINE_GOAL = 0.70      # the primary winning line drawn by the win turn
INTERACTION_BY_STANCE = {"threat": 10, "balanced": 10, "controller": 12}
LIBRARY = 99
_FACT_FALLBACK = {"ramp": {"mana_rock", "mana_dork", "ramp_land", "ritual", "treasure_maker", "cost_reducer"},
                  "card_flow": {"draw_burst", "draw_engine"},
                  "interaction": {"removal", "counterspell", "board_wipe", "protection"}}


def utility_of(name: str, facts: dict | None, card: dict | None = None) -> set[str]:
    """The utility buckets a nonland card fills: Scryfall's oracle tags, plus cheap instant / sorcery
    dig (Impulse, Ponder - Lily counts dig as card draw). Lands are never utility (the caller drops them)."""
    try:
        from brewbot.analysis import role_index
        roles = role_index.roles_for(name)
    except Exception:  # noqa: BLE001 - no index: no utility counts rather than a broken analysis
        roles = []
    out = {_OTAG_TO_UTILITY[r] for r in roles if r in _OTAG_TO_UTILITY}
    tags = {f.get("tag") for f in (facts or {}).get("facts") or []}
    if not roles and facts:  # not in the index at all: fall back on the card's own facts
        out |= {u for u, ts in _FACT_FALLBACK.items() if tags & ts}
    # Scryfall's ramp tag also covers removal that hands the OPPONENT a land (Path to Exile): an
    # interaction card is ramp only when its own facts say it makes mana or lands
    if "ramp" in out and "interaction" in out and facts and not tags & _FACT_FALLBACK["ramp"]:
        out.discard("ramp")
    if card is not None and facts:
        tl = (card.get("type_line") or "").split("//")[0]
        if ("Instant" in tl or "Sorcery" in tl) and (card.get("cmc") or 0) <= 3 and any(
                f.get("tag") == "card_selection" for f in facts.get("facts") or []):
            out.add("card_flow")
    return out


def p_at_least(K, k, n, N=LIBRARY):
    """Chance of at least k of K cards in n cards drawn from N (hypergeometric)."""
    if k <= 0:
        return 1.0
    if K < k:
        return 0.0
    n = max(0, min(n, N))
    return sum(comb(K, i) * comb(N - K, n - i) for i in range(k, min(K, n) + 1)) / comb(N, n)


def copies_for(seen: int, goal: float, lo: int, hi: int) -> int:
    """The fewest copies that put at least one in `seen` cards `goal` of the time, kept within lo..hi."""
    for k in range(1, hi + 1):
        if p_at_least(k, 1, seen) >= goal:
            return max(lo, k)
    return hi


def skill_target(needed_by: int, seen: int | None = None, core: bool = True, seen_win: int | None = None) -> int:
    """Copies a gameplan skill wants. CORE (the primary win needs it): see one by turn `needed_by`
    SKILL_GOAL of the time - BDD's 12 / 9 / 6 with no draw, fewer as card draw raises the cards seen.
    SUPPORT (it only feeds backup lines or makes the plan better): a few - see one by the win turn about
    half the time (BDD: "a few are fine")."""
    if not core:
        return copies_for(seen_win or 20, SUPPORT_GOAL, 2, 8)
    return copies_for(seen or 7 + max(1, min(12, int(needed_by or 5))), SKILL_GOAL, 4, 16)


# ---------------------------------------------------------------------------------------------------
# mana: lands + ramp, simulated
# ---------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=8)
def _orders(turns: int, games: int, seed: int):
    """The first 7 + turns - 1 card positions of `games` shuffled 99-card libraries (common random
    numbers: every land / ramp split is tested on the same shuffles, so comparisons are fair)."""
    rng = np.random.default_rng(seed)
    return np.argsort(rng.random((games, LIBRARY)), axis=1)[:, :7 + turns - 1]


@functools.lru_cache(maxsize=20000)
def mana_odds(lands: int, ramp: int, ramp_cost: int, threshold: int, turn: int,
              games: int = 3000, seed: int = 7) -> float:
    """Chance the deck has `threshold` mana available on `turn` (on the play): a land a turn when it has
    one, ramp cast whenever it can be paid for (each gives +1 mana from the next turn on)."""
    turn = max(1, turn)
    order = _orders(turn, games, seed)
    is_land = order < lands
    is_ramp = (order >= lands) & (order < lands + ramp)
    hand_l = is_land[:, :7].sum(axis=1)
    hand_r = is_ramp[:, :7].sum(axis=1)
    played = np.zeros(games, dtype=int)
    ramp_out = np.zeros(games, dtype=int)
    for k in range(1, turn + 1):
        if k > 1:
            hand_l = hand_l + is_land[:, 7 + k - 2]
            hand_r = hand_r + is_ramp[:, 7 + k - 2]
        drop = hand_l > 0
        played += drop
        hand_l = hand_l - drop
        mana = played + ramp_out
        if k == turn:
            return float((mana >= threshold).mean())
        cast = np.minimum(hand_r, mana // max(1, ramp_cost))
        ramp_out += cast
        hand_r = hand_r - cast
    return 0.0


def keep_odds(lands: int) -> float:
    """Chance of 2+ lands in the opening seven."""
    return p_at_least(lands, 2, 7)


def target_turn(threshold: int, bracket: int | None) -> int:
    """The turn the deck should have its threshold mana: on curve (a 4-drop on turn 4), but a bracket's
    pressure caps how long a big threshold may take (B3: by turn 7)."""
    pressure = PRESSURE_TURN.get(bracket or 3, 5)
    return max(2, min(threshold, pressure + 2))


def mana_goal(threshold: int) -> float:
    """How reliably the threshold must be reached on time. Anchored on Lily's template - 36 lands and
    12 ramp put a 4-mana commander out on turn 4 about 75% of the time - and eased for bigger
    thresholds, which no list reaches on curve as often (they lean on the turns ramp buys back)."""
    return round(0.75 - 0.08 * max(0, threshold - 4), 2)


def ahead_goal(threshold: int) -> float:
    """What ramp is for: reaching the threshold a turn EARLY part of the time (Lily's 36 + 12 does it for
    a 4-drop ~44% of games). Only asked of thresholds of 4+, where a 2-mana ramp spell on turn 2 can do it."""
    return 0.0 if threshold < 4 else round(0.40 - 0.03 * (threshold - 4), 2)


@functools.lru_cache(maxsize=512)
def solve_mana(threshold: int, bracket: int | None, ramp_cost: int = 2) -> dict:
    """The fewest lands + ramp that reach `threshold` mana by the target turn MANA_GOAL of the time with
    a keepable opener KEEP_GOAL of the time; ties go to fewer lands (ramp is the faster mana)."""
    threshold = max(1, min(10, int(threshold)))
    turn = target_turn(threshold, bracket)
    goal = mana_goal(threshold)
    ahead = ahead_goal(threshold) if turn >= 3 else 0.0
    best = None
    for lands in range(30, 43):
        if keep_odds(lands) < KEEP_GOAL:
            continue
        for ramp in range(0, 21):
            p = mana_odds(lands, ramp, ramp_cost, threshold, turn)
            early = mana_odds(lands, ramp, ramp_cost, threshold, turn - 1) if ahead else 1.0
            if p >= goal and early >= ahead:
                cand = (lands + ramp, lands, ramp, p)
                if best is None or cand[:2] < best[:2]:
                    best = cand
                break
    if best is None:  # unreachable on time: the most mana we'd ever suggest
        lands, ramp = 40, 20
        best = (60, lands, ramp, mana_odds(lands, ramp, ramp_cost, threshold, turn))
    ramp_floor = RAMP_FLOOR if threshold >= 3 else RAMP_FLOOR // 2
    if best[2] < ramp_floor:  # a cheap commander doesn't need ramp to land, but still uses it to double-spell
        best = (best[1] + ramp_floor, best[1], ramp_floor, mana_odds(best[1], ramp_floor, ramp_cost, threshold, turn))
    return {"threshold": threshold, "turn": turn, "goal": goal, "ahead_goal": ahead, "lands": best[1], "ramp": best[2],
            "p": round(best[3], 2), "ramp_cost": ramp_cost}


def mana_report(threshold: int, bracket: int | None, lands_now: int, ramp_now: int, ramp_cost: int) -> dict:
    """Targets plus how the list as it is does against them."""
    t = solve_mana(threshold, bracket, ramp_cost)
    p_now = mana_odds(max(0, min(60, lands_now)), max(0, min(40, ramp_now)), ramp_cost, t["threshold"], t["turn"])
    return {**t, "lands_now": lands_now, "ramp_now": ramp_now, "p_now": round(p_now, 2),
            "keep_now": round(keep_odds(lands_now), 2)}


if __name__ == "__main__":  # calibration table
    for b in (2, 3, 4):
        for T in (2, 3, 4, 5, 6, 7, 8):
            r = solve_mana(T, b)
            print(f"B{b} T={T}: by turn {r['turn']} -> {r['lands']} lands + {r['ramp']} ramp ({r['p']:.0%})")
