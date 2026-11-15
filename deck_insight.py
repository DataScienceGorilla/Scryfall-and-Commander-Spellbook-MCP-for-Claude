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

ROOT = Path(__file__).parent
DIR = ROOT / "lab_cache" / "insight"
MODEL = "claude-sonnet-5-5"
REUSE_JACCARD = 0.8  # a list this similar to an analysed one reuses its plan (counts are recomputed)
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
})

SYSTEM = """You are an expert Commander (EDH) deck designer who reasons from first principles: what the
cards actually say and what four-player Commander actually rewards, never an archetype template. Rules
precision matters: a doubled trigger only helps effects that stack; a combat-damage trigger is not an
attack trigger; an outlet that only fires on a trigger can't answer a spell on the stack. Every field
holds settled conclusions only - no thinking aloud."""

PROMPT = """COMMANDER(S):
{cmdrs}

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
   If the player stated a gameplan, that is the plan, whatever the commander does.
2. engine: the core engine of the plan in plain terms - what feeds what, and what it produces.
   traps: what the engine does NOT affect (the mistakes a careless builder makes) - 2-6 items.
3. plan: a short name; how it wins; the turn the engine is usually online and the turn it usually
   threatens to win, for this list at this bracket.
4. jobs: the 6-14 functional JOBS this deck's plan depends on - groups where any member does the job,
   so having one can be counted. Always include ramp, card flow, spot interaction, and - when the list
   runs them - mass interaction and protection, plus the jobs specific to its engine and its combos
   (cost reducers, untappers, recursion pieces a loop needs). Every nonland card that does something
   the plan uses should land in at least one job; a card in no job is read as a cut candidate. Define each as filters over the FACT tags (match: a card qualifies
   if any filter matches - tag plus optional scope / speeds / repeatable_only / free_only; leave speeds
   empty for any speed). SPLIT a job wherever speed or scope decides whether a card can do it: an
   attack-triggered outlet can't answer a tutor on the stack; a creature-only outlet can't sacrifice an
   artifact. Use also / except (exact card names from the list) only for deck-specific membership the
   tags can't express, e.g. which creatures are the plan's real threats. target = how many a
   well-built version of this deck runs. snake_case keys, a one-line description each.
5. lines: the deck's 1-4 real WINNING LINES - the pieces that must be on the battlefield together.
   Each need is a job key (any member works - prefer this) or a specific card (only when that exact
   card is required). count = members needed at once. Look for the combos and loops the text makes
   possible, not just the commander's own trigger - when the list runs its own engine, the commander
   is usually an amplifier."""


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


def _find_plan(cmdr_names, bracket, names, theme):
    """An exact cached plan for this list, else the closest one for the same commanders, bracket and
    stated gameplan when the lists overlap enough."""
    DIR.mkdir(parents=True, exist_ok=True)
    ck = _ckey(cmdr_names, bracket)
    exact = DIR / f"{ck}-{_hash(names, theme)}.json"
    if exact.exists():
        return json.loads(exact.read_text(encoding="utf-8")), 1.0
    best, best_j = None, 0.0
    mine = set(names) - BASICS
    for p in DIR.glob(f"{ck}-*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (d.get("theme") or "") != (theme or ""):
            continue
        theirs = set(d["deck"]) - BASICS
        j = len(mine & theirs) / max(1, len(mine | theirs))
        if j > best_j:
            best, best_j = d, j
    return (best, best_j) if best_j >= REUSE_JACCARD else (None, best_j)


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


def compute(plan, cmdr_cards, deck_cards, facts):
    """Coverage, odds and per-card evidence for the current list under a plan."""
    names = [c["name"].lower() for c in deck_cards]
    by_name = {c["name"].lower(): c for c in deck_cards + cmdr_cards}
    cmdr = {c["name"].lower() for c in cmdr_cards}
    nameset = set(names)
    jobs = {j["key"]: j for j in plan["jobs"]}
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
        lines.append({"key": ln["key"], "name": ln["name"], "odds": round(p, 2),
                      "needs": [nd["name"] + (f" x{nd['count']}" if (nd.get("count") or 1) > 1 else "")
                                for nd in ln["needs"]]})

    def _supplies(m, nd):
        """Does card m meet one unit of a card's need? Fodder also comes from token makers, and a need
        for a card type ('needs artifacts') is met by any card of that type."""
        f_m, tag, scope = facts.get(m), nd["tag"], nd["scope"]
        if tag == "card_type_matters":
            return scope in ("any", "permanent", "nonland") or scope in _types(by_name.get(m, {})).lower()
        if cf.has(f_m, tag, scope, overlap=True):
            return True
        if tag == "fodder":
            # anything of the right type can be sacrificed; token makers bring their own bodies
            makers = {"creature": ["creature_tokens"], "artifact": ["artifact_tokens", "treasure_maker"]}
            alts = makers.get(scope) or ["creature_tokens", "artifact_tokens", "treasure_maker"]
            tl = _types(by_name.get(m, {})).lower()
            typed = (scope in tl) if scope in ("creature", "artifact", "enchantment") else \
                any(t in tl for t in ("creature", "artifact"))
            return typed or any(cf.has(f_m, t) for t in alts)
        return False

    cards = []
    for c in deck_cards:
        n = c["name"].lower()
        if n in BASICS:
            continue
        f = facts.get(n) or {}
        my_jobs = sorted(k for k, v in members.items() if n in v)
        p = 1.0
        need_txt = []
        for nd in f.get("needs", []):
            K = sum(1 for m in names if m != n and _supplies(m, nd))
            from_cz = any(_supplies(m, nd) for m in cmdr)
            q = 1.0 if from_cz else p_at_least(K, max(1, nd.get("count") or 1), seen_floor - 1)
            p *= q
            need_txt.append(f"{nd['tag']}/{nd['scope']} ({K} in list{' + the command zone' if from_cz else ''})")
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
                      "needs": need_txt, "p_works": round(p, 2), "competes_with": competes})
    return {"counts": counts, "members": {k: sorted(v) for k, v in members.items()}, "cmd_jobs": sorted(cmd_jobs),
            "lines": lines, "seen": [seen_floor, seen_win], "cards": cards}


def _weight(c):
    """Rough load the card carries in the plan - for ordering the strongest and weakest lists only."""
    return (2 * len(c["lines"]) + len(c["jobs"]) + len(c["sole_jobs"]) + len(c["thin_jobs"])
            - (1 if c["surplus"] else 0)) * c["p_works"]


# --------------------------------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------------------------------
def analyze(cmdr_cards, deck_cards, bracket=None, theme=None, log=print, refresh=False, combos=None):
    """The deck's analysis (dict). Calls the model only for cards it hasn't seen and for a plan when no
    close-enough list has one; everything else is counted."""
    t0 = time.time()
    cost0 = cf.cost[0]
    deck_cards = [c for c in deck_cards if c["name"].lower() not in {x["name"].lower() for x in cmdr_cards}]
    nonbasic = [c for c in deck_cards if c["name"].lower() not in BASICS]
    by_key = cf.get(cmdr_cards + nonbasic, log=log)  # keyed by front-face name
    facts = {c["name"].lower(): by_key.get(cf.key(c["name"])) for c in cmdr_cards + nonbasic}
    facts = {k: v for k, v in facts.items() if v}
    names = [c["name"].lower() for c in deck_cards]
    cmdr_names = [c["name"] for c in cmdr_cards]
    plan, sim = (None, 0.0) if refresh else _find_plan(cmdr_names, bracket, names, theme)
    plan_cost = 0.0
    if plan is None:
        deck_txt = "\n".join(f"- {_card_text(c, facts.get(c['name'].lower()))}" for c in nonbasic)
        basics = len(deck_cards) - len(nonbasic)
        if basics:
            deck_txt += f"\n- {basics} basic lands"
        prompt = PROMPT.format(
            cmdrs="\n".join(_card_text(c, None) + f"\n  FACTS: {cf.short(facts.get(c['name'].lower()))}"
                            for c in cmdr_cards),
            bracket=BRACKETS.get(bracket, "bracket not set - assume Bracket 3"),
            theme=f"\n\nTHE PLAYER'S STATED GAMEPLAN (outranks the commander and the list): {theme}" if theme else "",
            n=len(deck_cards), deck=deck_txt,
            combos=("\n\nCOMBOS COMMANDER SPELLBOOK FOUND IN THIS LIST (authoritative - each complete one is a "
                    "winning-line candidate; 'almost' combos are missing a piece):\n" + combos.strip()[:6000])
            if combos else "")
        log("deck plan: one model call")
        got, plan_cost = _ask(prompt)
        plan = {**got, "commanders": cmdr_names, "bracket": bracket, "theme": theme or "", "deck": sorted(names),
                "made": time.strftime("%Y-%m-%d %H:%M")}
        DIR.mkdir(parents=True, exist_ok=True)
        (DIR / f"{_ckey(cmdr_names, bracket)}-{_hash(names, theme)}.json").write_text(
            json.dumps(plan, indent=1), encoding="utf-8")
        sim = 1.0
    out = compute(plan, cmdr_cards, deck_cards, facts)
    drift = sorted((set(names) - set(plan["deck"])) - BASICS), sorted((set(plan["deck"]) - set(names)) - BASICS)
    return {"kind": "insight", "commanders": cmdr_names, "bracket": bracket, "role": plan["role"],
            "engine": plan["engine"], "traps": plan["traps"], "plan": plan["plan"],
            "jobs": [{**j, "count": out["counts"][j["key"]], "members": out["members"][j["key"]]} for j in plan["jobs"]],
            "cmd_jobs": out["cmd_jobs"], "lines": out["lines"], "seen": out["seen"], "cards": out["cards"],
            "plan_reused": sim < 1.0, "drift": {"added": drift[0], "removed": drift[1]},
            "cost": round(cf.cost[0] - cost0 + plan_cost, 4), "secs": round(time.time() - t0, 1)}


def _pct(p):
    return "-" if p is None else f"{p:.0%}"


def _short(text, n):
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "..."


def context_lines(a: dict, max_core=8, max_weak=10) -> list[str]:
    """The DECK ANALYSIS evidence block for the advisor's deck context."""
    if not a:
        return []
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
    if a.get("lines"):
        out.append(f"Winning lines - rough odds all pieces are drawn by the win turn (~{a['seen'][1]} cards seen; a "
                   "simple draw model that only counts the tutors that can find a named piece, so treat it as 'how "
                   "often it comes together naturally', not exact): "
                   + "; ".join(f"{ln['name']} [{', '.join(ln['needs'])}] {_pct(ln['odds'])}" for ln in a["lines"]))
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
        bits = [f"{c['name']} (MV {c['mv']:g}): {_short(c['summary'], 110)}",
                "jobs: " + (", ".join(c["jobs"]) if c["jobs"] else "none the plan counts")]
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
    out.append("LOAD-BEARING CARDS (most jobs / line pieces / few backups - protect these unless a better card does "
               "the same jobs):")
    out += [row(c) for c in ranked[:max_core]]
    # cut leads, in order: does no counted job; rarely gets what it needs; or only does over-covered jobs
    # (pricier first - the cheap version of a crowded job is usually the one to keep)
    idle = [c for c in spells if not c["jobs"] and not c["lines"]]
    starved = sorted((c for c in spells if c not in idle and not c["lines"] and c["p_works"] < 0.5),
                     key=lambda c: c["p_works"])
    crowded = sorted((c for c in spells if c["surplus"] and not c["lines"] and not c["sole_jobs"]
                      and c not in idle and c not in starved), key=lambda c: (-c["mv"], len(c["jobs"])))
    weak = idle + starved + crowded
    out.append("LIGHTEST CARDS (cut leads, in order: no counted job; rarely gets what it needs; or only does "
               "over-covered jobs, pricier first - a lead, not a verdict: check the player's pets, must-keeps and "
               "stated finisher, and judge unusual cards from their text, since a job the plan doesn't name may "
               "still matter):")
    out += [row(c) for c in weak[:max_weak]]
    lands = [c for c in a["cards"] if c["is_land"] and c["jobs"]]
    if lands:
        out.append("Lands doing a counted job: " + "; ".join(f"{c['name']} ({', '.join(c['jobs'])})" for c in lands[:10]))
    out.append("(Facts and counts are computed, not judged: the best / usual / worst case, the comparison against "
               "competitors and the swap are yours to argue from this evidence and the card text.)")
    return out
