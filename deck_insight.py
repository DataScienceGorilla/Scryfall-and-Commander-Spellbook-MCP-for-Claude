"""
Deck insight - the card lab's analysis, cheap enough to run on every deck.

Three layers, so the expensive thinking is shared instead of repeated:
  1. CARD FACTS (card_facts.py): what each card does - speed, cost, what it takes, what it needs -
     judged once per card and cached for every deck.
  2. THE DECK'S PLAN (one Sonnet call per deck): the commander's role, the engine, the plan and its
     peak turns, the deck's JOBS defined as filters over those facts, and the winning lines as the
     jobs / cards that must come together. Cached per list; a list that changes a few cards reuses it.
  3. EVERYTHING ELSE IN CODE (free, recomputed on every edit): which cards do each job, which jobs
     are thin, which cards compete for a slot, how often each card's needs are met and each winning
     line comes together (hypergeometric), which cards do nothing the plan counts.

The advisor reads the result as a DECK ANALYSIS block of evidence (see context_lines) and writes the
judgment itself - best / usual / worst case, the comparison, the swap - from that evidence.
"""
import hashlib
import json
import re
import time
from math import comb
from pathlib import Path

import card_facts as cf
import card_power as cpw

ROOT = Path(__file__).parent
DIR = ROOT / "lab_cache" / "insight"
MODEL = "claude-sonnet-5-5"
REUSE_JACCARD = 0.8  # a list this similar to an analysed one reuses its plan (counts are recomputed)
REUSE_CONTAIN = 0.8  # ...or one that still holds this share of the analysed list (cards only being added)
REGROW = 1.5  # ...unless the list has grown past this multiple of the analysed one (nonbasic cards)
# Bump when PROMPT / PLAN_SCHEMA change in a way that makes old plans wrong: older cached plans are then
# never reused, so every deck gets a fresh plan the next time it's analysed (~$0.10 each).
# v2 (2026-12-10): every win route gets a line, traps are rules facts only, unplaced cards are questions.
PLAN_VERSION = 2
MIN_CARDS = 40  # below this many non-commander cards there is no plan to count yet: no model call
BASICS = {"plains", "island", "swamp", "mountain", "forest", "wastes"} | {
    f"snow-covered {b}" for b in ("plains", "island", "swamp", "mountain", "forest")}

BRACKETS = {
    1: "Bracket 1 (Exhibition): theme first, very low power.",
    2: "Bracket 2 (Core): precon-level, games run to turn 9+, no Game Changers or two-card infinites.",
    3: "Bracket 3 (Upgraded): tuned and synergistic, up to 3 Game Changers, no early two-card infinites; "
       "games end turn 7-9, a strong deck threatens a win around turn 6-8.",
    4: "Bracket 4 (Optimized): high power, anything legal; wins threatened turn 5-7.",
    5: "Bracket 5 (cEDH): competitive, fastest possible wins.",
}


def _obj(props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


S, I, B = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}


def _arr(x):
    return {"type": "array", "items": x}


MATCH = _obj({"tag": {"type": "string", "enum": list(cf.TAGS)}, "scope": {"type": "string", "enum": cf.SCOPES},
              "speeds": _arr({"type": "string", "enum": cf.SPEEDS}), "repeatable_only": B, "free_only": B})
PLAN_SCHEMA = _obj({
    "role": _obj({"role": {"type": "string", "enum": ["engine", "amplifier", "support", "color_identity"]},
                  "evidence": S, "covers": _arr(S)}),
    "engine": S,
    "traps": _arr(S),
    "plan": _obj({"name": S, "win": S, "engine_turn": I, "win_turn": I}),
    "jobs": _arr(_obj({"key": S, "description": S, "target": I, "match": _arr(MATCH),
                       "also": _arr(S), "except": _arr(S)})),
    "lines": _arr(_obj({"key": S, "name": S, "needs": _arr(_obj({
        "kind": {"type": "string", "enum": ["job", "card"]}, "name": S, "count": I}))})),
    "commander_synergies": _arr(_obj({"card": S, "why": S})),
})

SYSTEM = """You are an expert Commander (EDH) deck designer who reasons from first principles: what the
cards actually say and what four-player Commander actually rewards, never an archetype template. Rules
precision matters: a doubled trigger only helps effects that stack; a combat-damage trigger is not an
attack trigger; an outlet that only fires on a trigger can't answer a spell on the stack; a "once each
turn" limit belongs to the object, so a blinked or flickered permanent returns as a new object and its
once-per-turn ability can trigger again - a blink outlet on such a permanent is often a loop. Every field
holds settled conclusions only - no thinking aloud."""

PROMPT = """COMMANDER(S):
{cmdrs}

COLOR IDENTITY: {identity}. The deck can only run cards inside it, so the plan, the win route, the jobs
and the lines must stay inside it too: never build a win around an effect only other colors get (no red
"fling" or blue "draw-go" in a deck without those colors) - use what these colors and this list do.

Target: {bracket}{theme}{combos}

THE LIST ({n} cards; Oracle text, then its FACTS from a shared card database - tag(scope, speed, cost,
rep = repeatable). Read the text to find the deck's own engine and combos; the facts are what the jobs
below filter on):
{deck}

Work out what this deck is doing and what it needs, so its coverage and odds can be COUNTED:
1. role: is the commander the engine (most of the plan stops without it), an amplifier (the plan
   stands alone, the commander multiplies it), support (fills a gap: draw, protection, a counterweight)
   or color_identity (mainly there for its colors)? Measure it from the list: how many cards actually
   interact with it, and could a different commander run nearly the same 99? evidence = that
   measurement in 1-3 sentences; covers = the jobs it does that the 99 would otherwise need slots for.
   If the player stated a gameplan, that is the plan, whatever the commander does. A commander that is
   a piece of the deck's main winning loop is the engine, not an amplifier.
2. engine: the core engine of the plan in plain terms - what feeds what, and what it produces.
   traps: what the engine does NOT affect (the mistakes a careless builder makes) - 2-6 items. A trap
   is a RULES fact about how cards interact ("landfall doesn't see lands put into the graveyard"),
   never a verdict that a card is weak, off-plan or "not part of the win". Before writing one about a
   card, check what else in the list changes it: a tutor that fetches it at instant speed (a land
   tutor like Crop Rotation turns a lock or fog land into an answer on demand), a way to recur it, a
   sacrifice outlet. A card that looks like it works against the deck is usually there for one of
   those reasons - put that reason in a job or line instead.
3. plan: a short name; how it wins; the turn the engine is usually online and the turn it usually
   threatens to win, for this list at this bracket. Many decks have MORE THAN ONE way to win - a
   primary route and a backup (combat, a combo, draining, milling the table, an alt-win). Find every
   route the list actually supports and name them all in "win", primary first. Milling opponents out
   IS a win: cards that mill opponents are payoffs of a mill route, not filler that needs a payoff.
4. jobs: the 6-14 functional JOBS this deck's plan depends on - groups where any member does the job,
   so having one can be counted. Always include the core jobs under these exact keys: ramp, card_flow,
   spot_interaction, and - when the list runs them - mass_interaction, protection, tutors, recursion
   (narrow one with a suffix, e.g. spot_interaction_instant, only when you split it). Add the jobs
   specific to its engine and its combos
   (cost reducers, untappers, recursion pieces a loop needs). Every nonland card that does something
   the plan uses should land in at least one job. Before you finish, go through the list once more: a
   nonland card (or utility land) you haven't placed is almost always serving a route, an interaction
   or a protection plan you haven't named yet - a mass land return in a landfall deck, a fog land plus
   an instant-speed land tutor, mill creatures in a deck that mills the table. Add the job or line it
   serves; leave a card unplaced only when it truly does nothing for any route. Define each as filters over the FACT tags (match: a card qualifies
   if any filter matches - tag plus optional scope / speeds / repeatable_only / free_only; leave speeds
   empty for any speed). SPLIT a job wherever speed or scope decides whether a card can do it: an
   attack-triggered outlet can't answer a tutor on the stack; a creature-only outlet can't sacrifice an
   artifact. Use also / except (exact card names from the list) only for deck-specific membership the
   tags can't express, e.g. which creatures are the plan's real threats. target = how many a
   well-built version of this deck runs. snake_case keys, a one-line description each. When the deck
   sacrifices creatures, keep a cheap-fodder job (disposable bodies: token makers, creatures that leave
   value when they die, cheap bodies with high power for their cost).
5. lines: the deck's 1-5 real WINNING LINES - the pieces that must be on the battlefield together.
   Every win route named in the plan gets at least one line (a broad route like "mill the table with
   landfall millers" is a line made of jobs).
   Each need is a job key (any member works - prefer this) or a specific card (only when that exact
   card is required). count = members needed at once. Check the COMMANDER first: it is always
   available, so a loop it is part of needs fewer drawn cards than any other - list every loop the
   commander forms with cards in the list (a blink outlet, an untapper, a trigger that pays for its own
   repeat) as a line, with the commander as a card need. Do the arithmetic: for each REPEATABLE outlet
   in the list (rep - a one-shot spell is not a loop), aimed at the commander, does what the commander's
   trigger makes on the re-run pay the outlet's cost again? If so it is an infinite loop - name it as
   one, with the exact outlet card and whatever enabler the trigger needs, and say what the loop makes
   unbounded. A trap must never contradict such a loop. Then the combos and loops the 99 makes on its
   own. Every loop or combo you name in the engine must appear here as a line, and when the player's
   stated gameplan is a commander combo, its loop is the first line.
6. commander_synergies: the few cards (usually 0-6) that get most of their value FROM the commander -
   the commander supplies what they need, or their payoff scales off what the commander does (a card
   that draws for each +1/+1 counter placed, beside a commander that places X counters every turn), so
   they look weak judged alone. Not cards that merely feed the commander or do its job beside it (a
   second sacrifice outlet that also triggers the commander's draw is redundancy, not a synergy). Exact
   card names; why = one line naming the interaction. These are never cut candidates. Empty if none."""


# --------------------------------------------------------------------------------------------------
# plan (one call per deck, cached)
# --------------------------------------------------------------------------------------------------
def _ask(prompt):
    import anthropic
    client = anthropic.Anthropic(timeout=240, max_retries=2)
    extra = {"thinking": {"type": "adaptive"}, "fallbacks": "default",
             "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": PLAN_SCHEMA}}}
    last = None
    for attempt in range(3):
        try:
            with client.beta.messages.stream(model=MODEL, max_tokens=24000, system=SYSTEM,
                                             messages=[{"role": "user", "content": prompt}],
                                             extra_body=extra, betas=["server-side-fallback-2026-07-01"]) as s:
                msg = s.get_final_message()
            u = msg.usage
            pin, pout = cf.PRICES[MODEL]
            cost = (u.input_tokens * pin + u.output_tokens * pout) / 1e6
            text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
            return json.loads(text), cost
        except json.JSONDecodeError as e:
            last = e
        except Exception as e:  # noqa: BLE001 - network / API errors: retry, then give up
            last = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"deck plan failed: {last}")


CHECK_SCHEMA = _obj({"jobs": _arr(_obj({"key": S, "remove": _arr(S), "add": _arr(S)}))})

CHECK_PROMPT = """A deck plan defined its JOBS as filters over shared card tags. Tags are broad (an
"attack trigger" tag catches a card that makes tokens on attack as well as one that deals damage), so
the filters caught some cards that don't do the job as described, and missed some that do. Below are the
list's card texts, then each job with the cards its filters caught.

For each job, judge by the CARD TEXT against the job's DESCRIPTION, in this deck:
- remove: caught cards that don't actually do this job here (exact names from its list).
- add: cards from the list that do this job but weren't caught (exact names from THE LIST).
Only clear calls - a card that does the job weakly or now and then still counts. Most jobs need no
change: return empty lists for them. Lands only belong in a job whose description is about lands,
except a utility land that does a spell's job (a fog land is protection, a removal land is interaction).

Then the UNPLACED cards at the end: the filters put them in no job, and a card in no job is read as a
cut candidate. Most are there for a reason the tags missed (a card that untaps lands entering tapped is
ramp; a fog land an instant-speed tutor can fetch is protection). Add each one to the job it actually
serves; leave it out only if it serves none.

COMMANDER(S): {cmdrs}

THE LIST:
{deck}

JOBS:
{jobs}

UNPLACED (nonland cards and utility lands in no job): {unplaced}"""


def _ask_check(prompt):
    """The check pass: one short call that edits the jobs' membership. (result, cost)."""
    import anthropic
    client = anthropic.Anthropic(timeout=240, max_retries=2)
    extra = {"thinking": {"type": "adaptive"}, "fallbacks": "default",
             "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": CHECK_SCHEMA}}}
    with client.beta.messages.stream(model=MODEL, max_tokens=16000, system=SYSTEM,
                                     messages=[{"role": "user", "content": prompt}],
                                     extra_body=extra, betas=["server-side-fallback-2026-07-01"]) as s:
        msg = s.get_final_message()
    u = msg.usage
    pin, pout = cf.PRICES[MODEL]
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    return json.loads(text), (u.input_tokens * pin + u.output_tokens * pout) / 1e6


def check_jobs(plan, cmdr_cards, deck_cards, facts, log=print):
    """The plan with each job's membership checked against the card text: misfits the filters caught go
    to the job's except list, cards they missed to its also list. (plan, cost). On failure the plan is
    returned unchanged - the filters alone are still a usable plan."""
    nonbasic = list({c["name"].lower(): c for c in deck_cards if c["name"].lower() not in BASICS}.values())
    nameset = {c["name"].lower() for c in nonbasic}
    proper = {c["name"].lower(): c["name"] for c in nonbasic}
    lands = {c["name"].lower() for c in nonbasic if "Land" in _all_types(c)}
    jobs_txt = []
    for j in plan["jobs"]:
        got = sorted(_members(j, facts, nameset, lands))
        jobs_txt.append(f"- {j['key']}: {j.get('description', '')}\n  caught ({len(got)}): "
                        + ("; ".join(proper[n] for n in got) or "none"))
    placed = set().union(*(_members(j, facts, nameset, lands) for j in plan["jobs"])) if plan["jobs"] else set()
    cmdr_low = {c["name"].lower() for c in cmdr_cards}
    unplaced = [proper[n] for n in sorted(nameset - placed - cmdr_low)
                if n not in lands or len((_oracle(next(c for c in nonbasic if c["name"].lower() == n)) or "")) > 60]
    prompt = CHECK_PROMPT.format(cmdrs=", ".join(c["name"] for c in cmdr_cards),
                                 deck="\n".join(f"- {_card_text(c, None)}" for c in nonbasic),
                                 jobs="\n".join(jobs_txt), unplaced="; ".join(unplaced) or "none")
    try:
        got, cost = _ask_check(prompt)
    except Exception as e:  # noqa: BLE001 - the check is a refinement; never lose the plan over it
        log(f"deck plan: job check failed ({str(e)[:120]})")
        return plan, 0.0
    edits = {e["key"]: e for e in got.get("jobs") or [] if isinstance(e, dict)}
    jobs, changed = [], []
    for j in plan["jobs"]:
        e = edits.get(j["key"]) or {}
        rm = [proper[n.lower()] for n in e.get("remove") or [] if n.lower() in proper]
        add = [proper[n.lower()] for n in e.get("add") or [] if n.lower() in proper]
        if rm or add:
            low_rm = {n.lower() for n in rm}
            also = [a for a in j.get("also") or [] if a.lower() not in low_rm] + add
            exc = [x for x in j.get("except") or [] if x.lower() not in {n.lower() for n in add}] + rm
            j = {**j, "also": list(dict.fromkeys(also)), "except": list(dict.fromkeys(exc))}
            changed.append(f"{j['key']} -{len(rm)} +{len(add)}")
        jobs.append(j)
    log("deck plan: job check " + (", ".join(changed) if changed else "- no changes"))
    return {**plan, "jobs": jobs, "checked": time.strftime("%Y-%m-%d %H:%M"),
            "check_edits": {k: {"remove": (edits.get(k) or {}).get("remove") or [],
                                "add": (edits.get(k) or {}).get("add") or []}
                            for k in (j["key"] for j in jobs) if (edits.get(k) or {}).get("remove") or (edits.get(k) or {}).get("add")}}, cost


def _card_text(c, facts):
    faces = c.get("card_faces") or [c]
    tl = c.get("type_line") or " // ".join(f.get("type_line", "") for f in faces)
    text = " // ".join(f.get("oracle_text", "") for f in faces).strip()
    base = f"{c['name']} {c.get('mana_cost') or ''} - {tl}: {text}"
    return base if facts is None else f"{base}\n  FACTS: {cf.short(facts) or 'none'}"


def _hash(names, theme):
    return hashlib.sha1(("|".join(sorted(names)) + "#" + (theme or "")).encode()).hexdigest()[:10]


def _ckey(cmdr_names, bracket):
    return re.sub(r"[^a-z0-9]+", "-", "-".join(sorted(n.lower() for n in cmdr_names))).strip("-") + f"-b{bracket or 0}"


def _reuse_ok(mine, theirs, n_now, n_then):
    """(reusable, why) for a cached plan made from list `theirs` (nonbasic names, n_then cards in all
    when known) on the current list `mine` (n_now cards). Edits reuse by Jaccard; a list that is only
    growing reuses by containment, until it has grown well past the analysed one."""
    j = len(mine & theirs) / max(1, len(mine | theirs))
    if j >= REUSE_JACCARD:
        return True, f"list {j:.0%} similar to an analysed one"
    contain = len(mine & theirs) / max(1, len(theirs))
    if contain < REUSE_CONTAIN:
        return False, f"closest analysed list only {j:.0%} similar / {contain:.0%} contained"
    if len(mine) > REGROW * len(theirs):
        return False, f"list grew {len(theirs)} -> {len(mine)} nonbasic cards since the plan"
    if n_then and n_then < 80 and n_now >= 90:
        return False, f"list went from {n_then} cards to a full {n_now} since the plan"
    return True, f"analysed list {contain:.0%} contained in this one ({len(theirs)} -> {len(mine)} nonbasic cards)"


def _find_plan(cmdr_names, bracket, names, theme):
    """(plan or None, similarity, why) - an exact cached plan for this list, else the closest one for
    the same commanders, bracket and stated gameplan that _reuse_ok accepts."""
    DIR.mkdir(parents=True, exist_ok=True)
    ck = _ckey(cmdr_names, bracket)
    exact = DIR / f"{ck}-{_hash(names, theme)}.json"
    if exact.exists():
        d = json.loads(exact.read_text(encoding="utf-8"))
        if (d.get("v") or 1) >= PLAN_VERSION:
            return d, 1.0, "exact list analysed before"
    mine = set(names) - BASICS
    best, best_key, why = None, None, "no analysed list for these commanders"
    for p in DIR.glob(f"{ck}-*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (d.get("theme") or "") != (theme or "") or (d.get("v") or 1) < PLAN_VERSION:
            continue
        theirs = set(d["deck"]) - BASICS
        j = len(mine & theirs) / max(1, len(mine | theirs))
        ok, reason = _reuse_ok(mine, theirs, len(names), d.get("n_cards"))
        k = (ok, j, len(theirs))  # an acceptable plan first, then the most similar, then the biggest list
        if best_key is None or k > best_key:
            best, best_key, why = d, k, reason
    if best_key and best_key[0]:
        return best, best_key[1], why
    return None, (best_key[1] if best_key else 0.0), why


# --------------------------------------------------------------------------------------------------
# counting (pure code)
# --------------------------------------------------------------------------------------------------
def p_at_least(K, k, n, N=99):
    """Chance of seeing at least k of K cards in n cards drawn from N (hypergeometric)."""
    if k <= 0:
        return 1.0
    if K < k:
        return 0.0
    n = max(0, min(n, N))
    return sum(comb(K, i) * comb(N - K, n - i) for i in range(k, min(K, n) + 1)) / comb(N, n)


LAND_MANA_TAGS = {"mana_rock", "mana_dork", "ramp_land", "fixing"}  # a land making mana is just a land


def _members(job, facts, names, lands=frozenset()):
    out = set()
    for n in names:
        f = facts.get(n)
        for m in job["match"]:
            if n in lands and m["tag"] in LAND_MANA_TAGS:
                continue
            if cf.has(f, m["tag"], m.get("scope"), m.get("speeds") or None,
                      True if m.get("repeatable_only") else None, m.get("free_only")):
                out.add(n)
                break
    out |= {a.lower() for a in job.get("also", []) if a.lower() in names}
    out -= {e.lower() for e in job.get("except", [])}
    return out


def _types(c):
    return (c.get("type_line") or " // ".join(f.get("type_line", "") for f in c.get("card_faces") or [])).split("//")[0]


def _all_types(c):
    return c.get("type_line") or " // ".join(f.get("type_line", "") for f in c.get("card_faces") or [])


LAND_TYPES = ("plains", "island", "swamp", "mountain", "forest")
# A card needs the ENABLER, not another payoff: a need for one of these with few suppliers in the list is
# most likely a mistagged fact (Aetherflux Reservoir "needs cast_payoff" - it just needs spells cast).
PAYOFF_NEEDS = {"cast_payoff", "etb_payoff", "attack_payoff", "landfall_payoff", "lifegain_payoff", "death_payoff",
                "token_payoff", "graveyard_payoff", "artifact_gy_payoff"}
NO_SYNERGY_NEEDS = {"fodder", "card_type_matters"}  # the commander merely being a body / a type is no synergy


def _oracle(c):
    return " // ".join(f.get("oracle_text", "") for f in (c.get("card_faces") or [c])).lower()


def _land_types_wanted(c):
    """Basic land types a card has to sit on or count ('Enchant Forest', 'Forests you control')."""
    text = _oracle(c)
    return {t for t in LAND_TYPES if re.search(rf"\benchant(?:ed)? {t}\b|\b{t}s? you control\b", text)}


def _power(c):
    try:
        return int(c.get("power"))
    except (TypeError, ValueError):
        return None


def _with_fodder_job(jobs, facts, deck_cards):
    """The plan's jobs, plus a cheap-fodder job when the deck sacrifices creatures and the plan named no
    fodder job - otherwise a 1-mana 4/1 sacrifice body reads as 'no job'. When the plan has its own fodder
    job, the cheap high-power bodies join it."""
    if sum(1 for f in facts.values() if cf.has(f, "sac_outlet", "creature")) < 2:
        return jobs
    cheap = sorted({c["name"] for c in deck_cards if "Creature" in _types(c) and "Land" not in _types(c)
                    and (c.get("cmc") or 0) <= 3 and (_power(c) or 0) >= (c.get("cmc") or 0) + 2})
    for i, j in enumerate(jobs):
        if any(m["tag"] in ("fodder", "creature_tokens") and m.get("scope") in ("creature", "any", "permanent", None)
               for m in j["match"]):
            return jobs[:i] + [{**j, "also": list(j.get("also") or []) + cheap}] + jobs[i + 1:]
    m = lambda tag: {"tag": tag, "scope": "creature", "speeds": [], "repeatable_only": False,  # noqa: E731
                     "free_only": False}
    return jobs + [{"key": "cheap_fodder", "target": 8, "also": cheap, "except": [], "added": True,
                    "match": [m("fodder"), m("creature_tokens")],
                    "description": "Disposable bodies for the sacrifice outlets: fodder, token makers, cheap "
                                   "creatures with high power for their cost (added by the analysis)"}]


# The core jobs every plan carries, under fixed keys so the builder can match them to its basic jobs.
# Plans made before the prompt fixed the keys used other names; they're renamed on load.
CORE_JOBS = ["ramp", "card_flow", "spot_interaction", "mass_interaction", "protection", "tutors", "recursion"]
_CORE_ALIASES = {
    "mana_ramp": "ramp", "mana": "ramp", "acceleration": "ramp",
    "card_draw": "card_flow", "draw": "card_flow", "card_advantage": "card_flow",
    "spot_removal": "spot_interaction", "removal": "spot_interaction", "targeted_removal": "spot_interaction",
    "target_interaction": "spot_interaction", "interaction": "spot_interaction",
    "board_wipe": "mass_interaction", "board_wipes": "mass_interaction", "wipes": "mass_interaction",
    "mass_removal": "mass_interaction", "sweepers": "mass_interaction",
    "tutor": "tutors",
}


def core_keys(plan):
    """The plan with old names for the core jobs renamed (jobs and the lines that need them). A rename
    that would collide with a job already using the core key is skipped."""
    have = {j["key"] for j in plan.get("jobs") or []}
    ren = {}
    for k in have:
        new = _CORE_ALIASES.get(k)
        if new and new not in have and new not in ren.values():
            ren[k] = new
    if not ren:
        return plan
    jobs = [{**j, "key": ren.get(j["key"], j["key"])} for j in plan["jobs"]]
    lines = [{**ln, "needs": [{**n, "name": ren.get(n["name"], n["name"])} if n.get("kind") == "job" else n
                              for n in ln.get("needs") or []]} for ln in plan.get("lines") or []]
    return {**plan, "jobs": jobs, "lines": lines}


def compute(plan, cmdr_cards, deck_cards, facts):
    """Coverage, odds and per-card evidence for the current list under a plan. deck_cards may repeat a
    card once per copy (basic lands): copies count toward needs and odds."""
    names = [c["name"].lower() for c in deck_cards]
    by_name = {c["name"].lower(): c for c in deck_cards + cmdr_cards}
    cmdr = {c["name"].lower() for c in cmdr_cards}
    nameset = set(names)
    job_list = _with_fodder_job(list(plan["jobs"]), facts, deck_cards)
    jobs = {j["key"]: j for j in job_list}
    lands = {n for n in nameset if "Land" in _all_types(by_name[n])}
    members = {k: _members(j, facts, nameset, lands) for k, j in jobs.items()}
    cmd_jobs = {k for k, j in jobs.items() if _members(j, facts, cmdr)}
    counts = {k: len(v) for k, v in members.items()}
    draw_engines = sum(1 for n in names if cf.has(facts.get(n), "draw_engine"))
    eng = max(1, int(plan["plan"].get("engine_turn") or 5))
    win = max(eng, int(plan["plan"].get("win_turn") or eng + 2))
    seen_floor, seen_win = 7 + eng, 7 + win + min(15, round(0.4 * draw_engines))

    def tutors_for(card_name):
        c = by_name.get(card_name.lower())
        if not c:
            return []
        tl = _types(c).lower()
        out = []
        for n in names:
            for x in (facts.get(n) or {}).get("facts", []):
                if x["tag"] == "tutor" and (x["scope"] in ("any", "nonland", "permanent") or x["scope"] in tl):
                    out.append(n)
                    break
        return out

    def p_need(need, n_seen, self_name=None):
        if need["kind"] == "job":
            if need["name"] in cmd_jobs:
                return 1.0
            K = counts.get(need["name"], 0) - (1 if self_name in members.get(need["name"], ()) else 0)
            return p_at_least(K, max(1, need.get("count") or 1), n_seen - 1)
        target = need["name"].lower()
        if target in cmdr:
            return 1.0
        if target == self_name:
            return 1.0
        K = (1 if target in nameset else 0) + len(tutors_for(target))
        return p_at_least(K, 1, n_seen - 1)

    lines = []
    for ln in plan.get("lines", []):
        p = 1.0
        for nd in ln["needs"]:
            p *= p_need(nd, seen_win)
        # a line made only of broad jobs (no named card, no job with <= 4 members) is the general plan
        # coming together, not a combo - it is shown apart so its odds don't read as combo odds
        broad = all(nd["kind"] == "job" and counts.get(nd["name"], 0) > 4 for nd in ln["needs"])
        lines.append({"key": ln["key"], "name": ln["name"], "kind": "plan" if broad else "combo",
                      "odds": None if broad else round(p, 2), "p_all_drawn": round(p, 2),
                      "needs": [nd["name"] + (f" x{nd['count']}" if (nd.get("count") or 1) > 1 else "")
                                for nd in ln["needs"]]})

    def _supplies(m, nd, want_lands=()):
        """Does card m meet one unit of a card's need? Fodder also comes from token makers, a need for a
        card type ('needs artifacts') is met by any card of that type, a need for creature / artifact
        tokens by any creature / artifact, and a land-scope mana need by the lands themselves (basics
        included) - of the basic type the card names when it names one (Utopia Sprawl: a Forest)."""
        f_m, tag, scope = facts.get(m), nd["tag"], nd["scope"]
        c_m = by_name.get(m, {})
        if tag == "card_type_matters":
            return scope in ("any", "permanent", "nonland") or scope in _types(c_m).lower()
        if scope == "land" and tag in LAND_MANA_TAGS:
            tl = _all_types(c_m)
            if "Land" in tl:
                return not want_lands or any(t.title() in tl for t in want_lands)
            return not want_lands and cf.has(f_m, tag, scope, overlap=True)
        if cf.has(f_m, tag, scope, overlap=True):
            return True
        if tag in ("creature_tokens", "artifact_tokens"):
            typ = "creature" if tag == "creature_tokens" else "artifact"
            return typ in _types(c_m).lower() or (typ == "artifact" and cf.has(f_m, "treasure_maker"))
        if tag == "fodder":
            # anything of the right type can be sacrificed; token makers bring their own bodies
            makers = {"creature": ["creature_tokens"], "artifact": ["artifact_tokens", "treasure_maker"]}
            alts = makers.get(scope) or ["creature_tokens", "artifact_tokens", "treasure_maker"]
            tl = _types(by_name.get(m, {})).lower()
            typed = (scope in tl) if scope in ("creature", "artifact", "enchantment") else \
                any(t in tl for t in ("creature", "artifact"))
            return typed or any(cf.has(f_m, t) for t in alts)
        return False

    plan_syn = {str(s.get("card", "")).lower(): s.get("why", "") for s in plan.get("commander_synergies") or []}
    cards, done = [], set()
    for c in deck_cards:
        n = c["name"].lower()
        if n in BASICS or n in done:
            continue
        done.add(n)
        f = facts.get(n) or {}
        my_jobs = sorted(k for k, v in members.items() if n in v)
        want = _land_types_wanted(c)
        p = 1.0
        need_txt, unclear, synergy = [], [], []
        if plan_syn.get(n) is not None:
            synergy.append(plan_syn[n] or "the plan names it a commander synergy")
        for nd in f.get("needs", []):
            K = sum(1 for m in names if m != n and _supplies(m, nd, want))
            # the commander supplies this need by what it DOES (not just by being a creature): a synergy
            cz_by_fact = [by_name[x]["name"] for x in sorted(cmdr) if nd["tag"] not in NO_SYNERGY_NEEDS
                          and cf.has(facts.get(x), nd["tag"], nd["scope"], overlap=True)]
            from_cz = bool(cz_by_fact) or any(_supplies(m, nd, want) for m in cmdr)
            label = f"{nd['tag']}/{nd['scope']} ({K} in list{' + the command zone' if from_cz else ''})"
            if cz_by_fact:
                synergy.append(f"needs {nd['tag']}/{nd['scope']} - {' and '.join(cz_by_fact)} supplies it")
            elif K <= 4 and (nd["tag"] in PAYOFF_NEEDS or (K <= 2 and cf.has(f, nd["tag"], nd["scope"]))):
                # a payoff 'needing' another payoff, or a card needing what it is itself: most likely a
                # mistagged fact - flag the need, don't call the card starved
                unclear.append(nd["tag"])
                need_txt.append(f"{label} - need unclear, judge from the text")
                continue
            q = 1.0 if from_cz else p_at_least(min(K, 99), max(1, nd.get("count") or 1), seen_floor - 1)
            p *= q
            need_txt.append(label)
        in_lines = [ln["name"] for ln in plan.get("lines", [])
                    if any((nd["kind"] == "card" and nd["name"].lower() == n) or
                           (nd["kind"] == "job" and n in members.get(nd["name"], ())
                            and counts.get(nd["name"], 0) <= 4) for nd in ln["needs"])]
        thin_jobs = [k for k in my_jobs if counts[k] < 0.6 * (jobs[k].get("target") or 0)]
        sole = [k for k in my_jobs if counts[k] <= 2]
        surplus = bool(my_jobs) and all(counts[k] > 1.5 * (jobs[k].get("target") or 0) for k in my_jobs)
        competes = []
        if my_jobs:
            k = min(my_jobs, key=lambda x: counts[x])
            competes = sorted(m for m in members[k] if m != n)[:5]
        all_types = c.get("type_line") or " // ".join(x.get("type_line", "") for x in c.get("card_faces") or [])
        cards.append({"name": c["name"], "mv": c.get("cmc", 0), "is_land": "Land" in all_types,
                      "summary": f.get("summary", ""), "facts": cf.short(f), "jobs": my_jobs,
                      "lines": in_lines, "thin_jobs": thin_jobs, "sole_jobs": sole, "surplus": surplus,
                      "needs": need_txt, "p_works": round(p, 2), "competes_with": competes,
                      "needs_unclear": unclear, "cmdr_synergy": list(dict.fromkeys(synergy))})
    return {"counts": counts, "members": {k: sorted(v) for k, v in members.items()}, "cmd_jobs": sorted(cmd_jobs),
            "lines": lines, "seen": [seen_floor, seen_win], "cards": cards, "jobs": job_list}


def apply_overrides(a: dict, overrides: dict) -> dict:
    """The analysis with the player's job overrides applied: {lower card name: [job keys]} ([] = no
    job) replaces the plan's jobs for those cards, in the job counts and each card's row, so the advisor
    counts what the player's deck panel shows. Line odds are left as computed (a few cards barely move
    them). Returns a new dict; the cached analysis is untouched."""
    if not overrides or not a or a.get("skipped") or not a.get("jobs"):
        return a
    keys = {j["key"] for j in a["jobs"]}
    ov = {n.lower(): [k for k in ks if k in keys] for n, ks in overrides.items()}
    in_deck = {c["name"].lower(): c["name"] for c in a.get("cards") or []}
    ov = {n: ks for n, ks in ov.items() if n in in_deck}
    if not ov:
        return a
    members = {j["key"]: [m for m in j.get("members") or [] if m.lower() not in ov] for j in a["jobs"]}
    for n, ks in ov.items():
        for k in ks:
            members[k].append(n)
    counts = {k: len(v) for k, v in members.items()}
    jobs = [{**j, "members": sorted(members[j["key"]]), "count": counts[j["key"]]} for j in a["jobs"]]
    target = {j["key"]: j.get("target") or 0 for j in a["jobs"]}
    cards = []
    for c in a.get("cards") or []:
        n = c["name"].lower()
        mine = sorted(ov[n] if n in ov else (k for k in keys if n in {m.lower() for m in members[k]}))
        competes = sorted(m for m in members[min(mine, key=lambda x: counts[x])] if m.lower() != n)[:5] if mine else []
        cards.append({**c, "jobs": mine, "thin_jobs": [k for k in mine if counts[k] < 0.6 * target[k]],
                      "sole_jobs": [k for k in mine if counts[k] <= 2],
                      "surplus": bool(mine) and all(counts[k] > 1.5 * target[k] for k in mine),
                      "competes_with": competes, "player_jobs": n in ov})
    return {**a, "jobs": jobs, "cards": cards, "overrides_applied": len(ov)}


def _weight(c):
    """Rough load the card carries in the plan - for ordering the strongest and weakest lists only.
    A commander synergy ranks with the load-bearing cards: the commander feeds it every game."""
    return (2 * len(c["lines"]) + len(c["jobs"]) + len(c["sole_jobs"]) + len(c["thin_jobs"])
            - (1 if c["surplus"] else 0) + (2 if c.get("cmdr_synergy") else 0)) * c["p_works"]


# --------------------------------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------------------------------
def analyze(cmdr_cards, deck_cards, bracket=None, theme=None, log=print, refresh=False, combos=None, use_model=True):
    """The deck's analysis (dict). Calls the model only for cards it hasn't seen and for a plan when no
    close-enough list has one; everything else is counted. use_model=False never calls a model: it
    returns None unless a reusable plan is cached and nearly every card's facts are too."""
    t0 = time.time()
    cost0 = cf.cost[0]
    deck_cards = [c for c in deck_cards if c["name"].lower() not in {x["name"].lower() for x in cmdr_cards}]
    cmdr_names = [c["name"] for c in cmdr_cards]
    if len(deck_cards) < MIN_CARDS:
        log(f"deck plan: skipped - {len(deck_cards)} cards besides the commander (analysis starts at {MIN_CARDS})")
        # same shape as a full analysis (the deck panel reads it), with nothing counted
        return {"kind": "insight", "skipped": True, "commanders": cmdr_names, "bracket": bracket,
                "role": None, "engine": "", "traps": [], "jobs": [], "cmd_jobs": [], "lines": [], "cards": [],
                "seen": [0, 0], "drift": {"added": [], "removed": []},
                "plan": {"name": "No plan yet", "win": f"the analysis starts once the list has {MIN_CARDS} cards "
                                                        f"besides the commander ({len(deck_cards)} now)."},
                "n_cards": len(deck_cards), "plan_note": f"skipped: {len(deck_cards)} < {MIN_CARDS} cards",
                "plan_reused": False, "cost": 0.0, "secs": round(time.time() - t0, 1)}
    nonbasic = list({c["name"].lower(): c for c in deck_cards if c["name"].lower() not in BASICS}.values())
    if not use_model:
        by_key = cf.cached(cmdr_cards + nonbasic)
        if sum(1 for v in by_key.values() if v is None) > max(2, len(by_key) // 10):
            return None  # too many cards nobody has judged yet - counting would be wrong
    else:
        by_key = cf.get(cmdr_cards + nonbasic, log=log)  # keyed by front-face name
    facts = {c["name"].lower(): by_key.get(cf.key(c["name"])) for c in cmdr_cards + nonbasic}
    facts = {k: v for k, v in facts.items() if v}
    names = [c["name"].lower() for c in deck_cards]  # one per copy
    uniq = sorted(set(names))
    plan, sim, why = (None, 0.0, "refresh asked") if refresh else _find_plan(cmdr_names, bracket, uniq, theme)
    plan_cost = 0.0
    if plan is None and not use_model:
        return None
    if plan is None:
        log(f"deck plan: new plan ({why})")
        deck_txt = "\n".join(f"- {_card_text(c, facts.get(c['name'].lower()))}" for c in nonbasic)
        basics = sum(1 for n in names if n in BASICS)
        if basics:
            deck_txt += f"\n- {basics} basic lands"
        prompt = PROMPT.format(
            cmdrs="\n".join(_card_text(c, None) + f"\n  FACTS: {cf.short(facts.get(c['name'].lower()))}"
                            for c in cmdr_cards),
            identity=_identity(cmdr_cards),
            bracket=BRACKETS.get(bracket, "bracket not set - assume Bracket 3"),
            theme=f"\n\nTHE PLAYER'S STATED GAMEPLAN (outranks the commander and the list): {theme}" if theme else "",
            n=len(deck_cards), deck=deck_txt,
            combos=("\n\nCOMBOS COMMANDER SPELLBOOK FOUND IN THIS LIST (authoritative - each complete one is a "
                    "winning-line candidate; 'almost' combos are missing a piece):\n" + combos.strip()[:6000])
            if combos else "")
        got, plan_cost = _ask(prompt)
        plan = {**got, "v": PLAN_VERSION, "commanders": cmdr_names, "bracket": bracket, "theme": theme or "", "deck": uniq,
                "n_cards": len(names), "made": time.strftime("%Y-%m-%d %H:%M")}
        DIR.mkdir(parents=True, exist_ok=True)
        (DIR / f"{_ckey(cmdr_names, bracket)}-{_hash(uniq, theme)}.json").write_text(
            json.dumps(plan, indent=1), encoding="utf-8")
        reused, note = False, f"new plan ({why})"
    else:
        reused, note = sim < 1.0, f"plan reused from {plan.get('made', '?')}: {why}"
        log(f"deck plan: {note}")
    if use_model and not plan.get("checked"):  # once per plan: check its jobs' cards against their text
        plan, check_cost = check_jobs(plan, cmdr_cards, deck_cards, facts, log)
        plan_cost += check_cost
        if plan.get("checked"):
            (DIR / f"{_ckey(plan['commanders'], plan['bracket'])}-{_hash(plan['deck'], plan.get('theme'))}.json").write_text(
                json.dumps(plan, indent=1), encoding="utf-8")
            note += " - jobs checked"
    plan = core_keys(plan)
    out = compute(plan, cmdr_cards, deck_cards, facts)
    if use_model:  # raw power for cards the seed didn't grade (Sonnet, once per card, cached)
        try:
            cpw.grade_missing(nonbasic, log=log)
        except Exception as e:  # noqa: BLE001 - power is a refinement; never lose the analysis over it
            log(f"card power: {str(e)[:120]}")
    graded = cpw.lookup(c["name"] for c in out["cards"])
    for c in out["cards"]:
        e = graded.get(cpw.key(c["name"]))
        c["power"] = cpw.label(e)
        c["power_here"] = cpw.here_grade(e["grade"], c) if e else ""
    drift = sorted((set(names) - set(plan["deck"])) - BASICS), sorted((set(plan["deck"]) - set(names)) - BASICS)
    return {"kind": "insight", "commanders": cmdr_names, "bracket": bracket, "role": plan["role"],
            "engine": plan["engine"], "traps": plan["traps"], "plan": plan["plan"],
            "jobs": [{**j, "count": out["counts"][j["key"]], "members": out["members"][j["key"]]} for j in out["jobs"]],
            "cmd_jobs": out["cmd_jobs"], "lines": out["lines"], "seen": out["seen"], "cards": out["cards"],
            "plan_reused": reused,
            "plan_note": note, "n_cards": len(names), "drift": {"added": drift[0], "removed": drift[1]},
            "cost": round(cf.cost[0] - cost0 + plan_cost, 4), "secs": round(time.time() - t0, 1)}


COLOR_WORDS = {"W": "white", "U": "blue", "B": "black", "R": "red", "G": "green"}


def _identity(cmdr_cards):
    ci = {x for c in cmdr_cards for x in (c.get("color_identity") or [])}
    if not ci:
        return "colorless (only colorless cards)"
    order = [x for x in "WUBRG" if x in ci]
    return f"{''.join(order)} ({', '.join(COLOR_WORDS[x] for x in order)} only)"


def _pct(p):
    return "-" if p is None else f"{p:.0%}"


def _short(text, n):
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "..."


def context_lines(a: dict, max_core=8, max_weak=10) -> list[str]:
    """The DECK ANALYSIS evidence block for the advisor's deck context."""
    if not a:
        return []
    if a.get("skipped"):
        return ["", f"# DECK ANALYSIS - not computed yet: the list has {a.get('n_cards', 0)} cards besides the "
                    f"commander, and the plan / coverage analysis starts at {MIN_CARDS}. Reason from the commander, "
                    "the player's stated plan and the card text; don't propose cuts from a list this incomplete."]
    out = ["", "# DECK ANALYSIS (computed for this list - cite it as evidence, see JUSTIFYING RECOMMENDATIONS)"]
    r = a["role"]
    out.append(f"Commander role: {r['role'].replace('_', ' ')} - {r['evidence']}")
    if r.get("covers"):
        out.append("What the command zone covers: " + "; ".join(r["covers"][:5]))
    out.append(f"Core engine: {a['engine']}")
    p = a["plan"]
    out.append(f"Plan: {p['name']} - {p['win']} Engine online ~turn {p['engine_turn']}, threatening a win ~turn "
               f"{p['win_turn']}.")
    if a.get("traps"):
        out.append("Traps (what the engine does NOT affect): " + "; ".join(a["traps"][:6]))
    combos = [ln for ln in a.get("lines") or [] if ln.get("kind", "combo") == "combo"]
    broad = [ln for ln in a.get("lines") or [] if ln.get("kind") == "plan"]
    if combos:
        out.append(f"Winning lines - rough odds all pieces are drawn by the win turn (~{a['seen'][1]} cards seen; a "
                   "simple draw model that only counts the tutors that can find a named piece, so treat it as 'how "
                   "often it comes together naturally', not exact): "
                   + "; ".join(f"{ln['name']} [{', '.join(ln['needs'])}] {_pct(ln['odds'])}" for ln in combos))
    if broad:
        out.append("Plan lines (the general game plan, made only of broad jobs - NOT combos and no combo odds; "
                   "their coverage is in the job counts below): "
                   + "; ".join(f"{ln['name']} [{', '.join(ln['needs'])}]" for ln in broad))
    out.append("COVERAGE - the jobs this plan depends on (count in this list / what a well-built version runs: "
               "members). Counted from each card's text-derived facts, so speed and scope limits are applied:")
    cmd = set(a.get("cmd_jobs") or [])
    for j in a["jobs"]:
        t = j.get("target") or 0
        flag = " THIN" if t and j["count"] < 0.6 * t else (" OVER" if t and j["count"] > 1.5 * t else "")
        cz = " (+ the command zone)" if j["key"] in cmd else ""
        m = j["members"]
        out.append(f"- {j['key']} {j['count']}/{t}{flag}{cz} ({_short(j['description'], 110)}): "
                   + (", ".join(m[:10]) + (f" +{len(m) - 10} more" if len(m) > 10 else "") if m else "none"))

    def row(c):
        pw = ""
        if c.get("power"):
            pw = f" power {c['power']}" + (f", {c['power_here']} here" if c.get("power_here") and c["power_here"] != c["power"][0] else "")
        bits = [f"{c['name']} (MV {c['mv']:g}{pw}): {_short(c['summary'], 110)}",
                "jobs: " + (", ".join(c["jobs"]) if c["jobs"] else "none the plan counts")]
        if c.get("cmdr_synergy"):
            bits.insert(1, "COMMANDER SYNERGY: " + "; ".join(c["cmdr_synergy"]))
        if c["lines"]:
            bits.append("piece of: " + ", ".join(c["lines"]))
        if c["sole_jobs"]:
            bits.append("one of <=2 doing: " + ", ".join(c["sole_jobs"]))
        if c["needs"]:
            bits.append(f"needs {'; '.join(c['needs'])} - works ~{_pct(c['p_works'])} by the engine turn")
        if c["competes_with"]:
            bits.append("competes with: " + ", ".join(c["competes_with"]))
        if c["surplus"]:
            bits.append("all its jobs are over target")
        return "- " + " | ".join(bits)

    spells = [c for c in a["cards"] if not c["is_land"]]
    ranked = sorted(spells, key=_weight, reverse=True)
    syn = [c for c in ranked if c.get("cmdr_synergy")]
    core = ranked[:max_core] + [c for c in syn if c not in ranked[:max_core]]
    if any(c.get("power") for c in spells):
        out.append("POWER: each card's raw grade S-D (the card on its own, in a deck built to use it, graded against "
                   "the player's own rubric and anchor cards - '(your grade)' is the player's call and outranks the "
                   "rest), then its grade HERE (up a step for line pieces, commander synergies, sole members of a "
                   "job, 3+ jobs; down for doing no counted job or only over-covered ones). Two axes: a C doing a core "
                   "job here can stay; a strong card off-plan is still off-plan; a low-power card the player adds "
                   "needs a reason.")
    out.append("LOAD-BEARING CARDS (most jobs / line pieces / few backups / COMMANDER SYNERGIES - protect these "
               "unless a better card does the same jobs):")
    out += [row(c) for c in core]
    if syn:
        out.append("COMMANDER SYNERGIES - never cut these as 'needs another card' or 'does nothing alone': the other "
                   "card is the commander, which is always available: "
                   + "; ".join(f"{c['name']} ({c['cmdr_synergy'][0]})" for c in syn))
    # cut leads, in order: does no counted job; rarely gets what it needs; or only does over-covered jobs
    # (pricier first - the cheap version of a crowded job is usually the one to keep). Commander synergies
    # are never leads.
    spells = [c for c in spells if not c.get("cmdr_synergy")]
    idle = [c for c in spells if not c["jobs"] and not c["lines"]]
    starved = sorted((c for c in spells if c not in idle and not c["lines"] and c["p_works"] < 0.5),
                     key=lambda c: c["p_works"])
    crowded = sorted((c for c in spells if c["surplus"] and not c["lines"] and not c["sole_jobs"]
                      and c not in idle and c not in starved), key=lambda c: (-c["mv"], len(c["jobs"])))
    weak = starved + crowded
    order = {g: i for i, g in enumerate(cpw.GRADES)}
    weak.sort(key=lambda c: -order.get(c.get("power_here") or "B", 2))  # weakest here first; stable otherwise
    if idle:
        # A card the plan couldn't place is a gap in the ANALYSIS as often as in the deck (a route or an
        # interaction it didn't name), so it's a question, never a cut lead by itself.
        out.append("UNPLACED CARDS (the plan names no job for these - that's a QUESTION, not a cut lead: work out "
                   "from the text what they do in this list - a route, an interaction or a protection plan the "
                   "analysis missed - or ask the player what they're for. Never argue a cut because a card "
                   "\"counts toward no job\"): " + ", ".join(c["name"] for c in idle[:12]))
    out.append("LIGHTEST CARDS (cut leads, in order: rarely gets what it needs; or only does over-covered jobs, "
               "pricier first - a lead, not a verdict: check the player's pets, must-keeps and stated finisher, "
               "and judge unusual cards from their text):")
    out += [row(c) for c in weak[:max_weak]]
    lands = [c for c in a["cards"] if c["is_land"] and c["jobs"]]
    if lands:
        out.append("Lands doing a counted job: " + "; ".join(f"{c['name']} ({', '.join(c['jobs'])})" for c in lands[:10]))
    out.append("(Facts and counts are computed, not judged: the best / usual / worst case, the comparison against "
               "competitors and the swap are yours to argue from this evidence and the card text.)")
    return out
