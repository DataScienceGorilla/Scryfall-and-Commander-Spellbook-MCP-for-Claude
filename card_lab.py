"""
Card lab - first-principles deck design and card evaluation, outside the app.

    1. DECOMPOSE  - what the commander actually does (the effect it multiplies, converts or enables),
                    what it supplies / demands / rewards, what it does NOT touch; then 2-4 distinct
                    THESES (ways to win) that follow from it. Each thesis names Scryfall queries for
                    its card pool, and the pool's real depth in the deck's colors is measured.
    2. PEAK       - for one thesis: what the deck does at its best WITHIN the bracket (engine turn,
                    threatening turn, the lines that win) and the jobs it needs covered to get there,
                    as capabilities ("refill after a wipe"), not slot quotas.
    3. CANDIDATES - the pool, pulled from Scryfall (legal, in identity, Game Changers within the
                    bracket's allowance), most played first, plus any deck list you pass in.
    4. SCORE      - every candidate against the peak plan with the player's card questions: jobs it
                    does in this deck, cost fit, intangibles, best / most common / worst case, a rough
                    expected value, instant speed (computed, not guessed), attention, marginal value.

Usage:
    python card_lab.py "Isshin, Two Heavens as One" --bracket 3
    python card_lab.py "Isshin, Two Heavens as One" --bracket 3 --thesis 2
    python card_lab.py "Gut, True-Soul Zealot" "Agent of the Iron Throne" --bracket 3 --deck gut.txt

Writes lab_reports/<commander>-b<bracket>[-t<thesis>].md (+ .json). Not wired into the advisor.
"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic
import httpx
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "lab_reports"
MODEL = "claude-opus-5-5"
SCRY = "https://api.scryfall.com"
_HEADERS = {"User-Agent": "MTGAdvisor/1.0", "Accept": "application/json"}

BRACKETS = {
    2: "Bracket 2 (Core): precon-level. No Game Changers, no mass land destruction, no chained extra "
       "turns, no two-card infinite combos. Games usually run to turn 9+; decks win through board "
       "development and a few strong turns, and are fair to interact with.",
    3: "Bracket 3 (Upgraded): tuned, synergistic decks. Up to 3 Game Changers, no mass land "
       "destruction, no chained extra turns, no EARLY two-card infinite combos (a late-game, "
       "multi-piece combo is fine). Typical games end turn 7-9; a strong deck threatens a win "
       "around turn 6-8 and can recover from one board wipe.",
    4: "Bracket 4 (Optimized): high power, anything legal. Unlimited Game Changers, fast mana, "
       "efficient combos and tutors. Decks threaten wins turn 5-7 and must interact efficiently.",
}

_client = None


def client():
    global _client
    if _client is None:
        # a stuck stream fails after 5 minutes and is retried twice, so one call can't hang a run for long
        _client = anthropic.Anthropic(timeout=300, max_retries=2)
    return _client


HEARTBEAT = ROOT / "lab_reports" / "heartbeat.log"


def hb(msg):
    """Timestamped progress line, to stdout and lab_reports/heartbeat.log - a watchdog treats a quiet
    log as a stalled run."""
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    try:
        HEARTBEAT.parent.mkdir(exist_ok=True)
        with open(HEARTBEAT, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


# --------------------------------------------------------------------------------------------------
# Scryfall (raw card JSON; polite pacing)
# --------------------------------------------------------------------------------------------------
_http = httpx.Client(headers=_HEADERS, timeout=30)
_last = [0.0]
CARDS: dict[str, dict] = {}


def _get(path, params=None, body=None):
    # Scryfall: ~2 requests/second on /cards/search, /cards/named and /cards/collection
    for attempt in range(6):
        wait = 0.55 - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        r = _http.post(SCRY + path, json=body) if body is not None else _http.get(SCRY + path, params=params)
        if r.status_code == 429:
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Scryfall kept rate-limiting {path}")


def card(name):
    key = name.lower()
    if key not in CARDS:
        c = _get("/cards/named", {"exact": name}) or _get("/cards/named", {"fuzzy": name})
        if not c:
            raise SystemExit(f"card not found on Scryfall: {name}")
        CARDS[key] = CARDS[c["name"].lower()] = c
    return CARDS[key]


def cards_bulk(names):
    """Look up many names in batches of 75 (one request each); returns {asked name: card or None}."""
    out, todo = {}, []
    for n in dict.fromkeys(names):
        if n.lower() in CARDS:
            out[n] = CARDS[n.lower()]
        else:
            todo.append(n)
    for i in range(0, len(todo), 75):
        chunk = todo[i:i + 75]
        got = _get("/cards/collection", body={"identifiers": [{"name": n} for n in chunk]}) or {}
        for c in got.get("data") or []:
            CARDS[c["name"].lower()] = c
            for face in c.get("card_faces") or []:
                CARDS.setdefault(face.get("name", "").lower(), c)
        for n in chunk:
            out[n] = CARDS.get(n.lower())
            if out[n] is None:  # spelling variants (e.g. "True-Soul" vs "True Soul") - one fuzzy lookup
                try:
                    out[n] = card(n)
                except SystemExit:
                    pass
    return out


def search(q, limit=40):
    """(total matches, first `limit` cards) for a Scryfall query, most played first."""
    got = _get("/cards/search", {"q": q, "order": "edhrec", "unique": "cards"})
    if not got:
        return 0, []
    data = got.get("data") or []
    for c in data:
        CARDS.setdefault(c["name"].lower(), c)
    return got.get("total_cards", len(data)), data[:limit]


def oracle(c):
    faces = c.get("card_faces") or [c]
    return " // ".join(f.get("oracle_text", "") for f in faces).strip()


def type_line(c):
    return c.get("type_line") or " // ".join(f.get("type_line", "") for f in c.get("card_faces") or [])


def is_instant_speed(c):
    tl, text = type_line(c), oracle(c)
    return "Instant" in tl.split("//")[0] or bool(re.search(r"\bFlash\b", text))


def card_line(c, roles=None):
    pt = f" [{c['power']}/{c['toughness']}]" if c.get("power") is not None else ""
    gc = " [GAME CHANGER]" if c.get("game_changer") else ""
    rl = f" (tagged: {', '.join(roles)})" if roles else ""
    return (f"{c['name']} {c.get('mana_cost') or ''} (MV {c.get('cmc', 0):g}) - {type_line(c)}{pt}{gc}"
            f"{rl}{' [instant speed]' if is_instant_speed(c) else ''}: {oracle(c)}")


def roles_for(name):
    try:
        import role_index
        return role_index.roles_for(name)
    except Exception:
        return []


# --------------------------------------------------------------------------------------------------
# Claude calls - structured JSON out, adaptive thinking, refusal fallback
# --------------------------------------------------------------------------------------------------
def obj(props, required=None):
    return {"type": "object", "properties": props, "required": required or list(props),
            "additionalProperties": False}


S, I, B = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}


def arr(item):
    return {"type": "array", "items": item}


# $/million tokens (input, output)
PRICES = {"claude-opus-5-5": (4, 20), "claude-sonnet-5-5": (2, 10), "claude-haiku-5-5": (0.10, 0.50)}
# Server-side refusal fallback exists for Opus 5.5 / Sonnet 5.5, not Haiku 5.5
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}


def ask(system, prompt, schema, effort="high", max_tokens=32000, model=None):
    model = model or MODEL
    extra = {"thinking": {"type": "adaptive"},
             "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema}}}
    kw = {}
    if model in FALLBACK_MODELS:
        extra["fallbacks"] = "default"
        kw["betas"] = ["server-side-fallback-2026-07-01"]
    tag = model.replace("claude-", "")
    for attempt in range(3):
        t0 = time.time()
        hb(f"call {tag} start (attempt {attempt + 1}, {len(prompt) // 1000}k chars)")
        try:
            with client().beta.messages.stream(
                model=model, max_tokens=max_tokens, system=system,
                messages=[{"role": "user", "content": prompt}], extra_body=extra, **kw,
            ) as stream:
                msg = stream.get_final_message()
        except (anthropic.APIError, json.JSONDecodeError) as e:
            hb(f"call {tag} FAILED after {time.time() - t0:.0f}s: {str(e)[:120]}")
            if attempt == 2:
                raise
            time.sleep(10 * (attempt + 1))
            continue
        hb(f"call {tag} done in {time.time() - t0:.0f}s ({msg.stop_reason})")
        if msg.stop_reason == "refusal":
            raise RuntimeError(f"model declined: {getattr(msg, 'stop_details', None)}")
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        if msg.stop_reason == "max_tokens":
            print(f"  hit max_tokens ({max_tokens}); retrying with more room", flush=True)
            max_tokens = min(max_tokens * 2, 64000)
            continue
        u = msg.usage
        pin, pout = PRICES.get(model, (4, 20))
        ask.cost += (u.input_tokens * pin + u.output_tokens * pout) / 1e6
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            hb(f"call {tag} returned unparseable JSON ({str(e)[:80]}); retrying")
            continue
    raise RuntimeError("no complete answer")


ask.cost = 0.0

SYSTEM = """You are an expert Commander (EDH) deck designer who reasons from first principles. You
never start from an archetype template or the most-played list; you start from what the cards
actually say and what a game of four-player Commander actually rewards. You judge a card by the
jobs it does in THIS deck and how often its good outcomes actually happen. Rules precision
matters: a doubled trigger only adds value if its effect stacks (tokens, damage, counters, cards -
not "becomes X/X" or a keyword it already has); trigger doublers never touch activated or static
abilities; a plain copy of a legend dies to the legend rule; combat-damage triggers are not attack
triggers. Read every card's Oracle text before you use it. Every field you return holds settled
conclusions only - no thinking aloud, no "X? no" asides, no struck-through options; if you reject a
card or idea, leave it out.""" 


# --------------------------------------------------------------------------------------------------
# Stage 1 - decompose the commander into theses
# --------------------------------------------------------------------------------------------------
ROLES = ["engine", "amplifier", "support", "color_identity"]
THESIS_SCHEMA = obj({
    "commander_role": obj({
        "role": {"type": "string", "enum": ROLES},
        "evidence": S,
        "deck_cards_using_it": arr(S),
        "swap_candidates": arr(obj({"commanders": arr(S), "deck_changes": S})),
        "swap_test": S,
        "what_it_covers": arr(S),
    }),
    "plan_source": {"type": "string", "enum": ["commander", "deck", "player_theme"]},
    "primitive": obj({
        "what_it_does": S,
        "supplies": arr(S), "demands": arr(S), "rewards": arr(S),
        "does_not_affect": arr(S),
    }),
    "theses": arr(obj({
        "name": S,
        "win_condition": S,
        "how_the_commander_converts": S,
        "game_plan": S,
        "systems_emphasis": S,
        "strengths": arr(S),
        "weaknesses": arr(S),
        "pool_queries": arr(S),
        "signature_cards": arr(S),
    })),
    "which_thesis": obj({"index": I, "why": S}),
})


def decompose(cmdrs, identity, bracket, deck, theme=None):
    lines = "\n".join(card_line(c) for c in cmdrs)
    deck_txt = ("\n\nTHE PLAYER'S CURRENT LIST (Oracle text - read it to find the deck's own engine):\n"
                + "\n".join(f"- {card_line(c)}" for c in deck)) if deck else ""
    theme_txt = (f"\n\nTHE PLAYER'S STATED GAMEPLAN (this outranks both the commander and the list): {theme}"
                 if theme else "")
    prompt = f"""COMMANDER(S):
{lines}

Color identity: {identity or 'colorless'}. Target: {BRACKETS[bracket]}{deck_txt}{theme_txt}

0. COMMANDER ROLE - decide this FIRST, because many decks aren't built around their commander:
   - engine: the deck is built on its effect (most of the plan stops working without it);
   - amplifier: the plan stands on its own and the commander makes it better;
   - support: it fills a gap the theme leaves (card draw, a life buffer, protection, a counterweight);
   - color_identity: it's mainly there for its colors.
   With a list, MEASURE it: deck_cards_using_it = the cards whose text actually interacts with the
   commander's (its trigger, its card types, its resource). swap_candidates: 2-3 replacements that
   could run nearly the same 99. A replacement must keep the deck legal: ONE legal commander, or ONE
   legal pair (both have Partner; "Partner with" each other; Friends forever; or a "Choose a
   Background" creature + a Background), whose combined color identity covers EVERY color the deck
   uses. A pair is replaced as a pair - you can't swap one half for a card that doesn't pair with
   the other half, and a mono-colored legend can't lead a two-color deck. For each, list the
   commander name(s) and how much of the 99 changes. swap_test: the conclusion. A few interacting
   cards and an easy swap mean it is NOT the engine, whatever its text suggests.
   what_it_covers: the jobs it does that the 99 would otherwise need slots for.
   plan_source: player_theme if a gameplan was stated; otherwise commander when the role is engine,
   else deck (the plan comes from the 99's own engine).
1. PRIMITIVE: the core engine of the PLAN SOURCE, in plain terms - the commander's effect when it is
   the engine, otherwise the engine the 99 (or the stated gameplan) forms. What does it SUPPLY,
   DEMAND (mana, bodies, protection, a card type density), REWARD? What does it NOT affect (the traps
   a careless builder falls into)?
2. THESES: 2-4 genuinely different ways to win that follow from the primitive - different shapes of
   deck, not reskins. For each: the win condition; exactly how the commander converts into it; the
   game plan by phase (how_the_commander_converts = what the commander contributes to THIS thesis,
   which can be minor when it isn't the engine); which systems (ramp, draw, engines, curve, interaction, color/fixing, unique
   effects, protection) it leans on and which it can skimp on; strengths and weaknesses at a real
   table; 2-4 Scryfall search queries that find its card pool (Scryfall syntax, e.g.
   o:"whenever a creature you control attacks" t:creature; do NOT add color or legality filters,
   those are added for you); and 3-6 signature cards that are real, legal in these colors.
   If a gameplan was stated, thesis 0 IS that gameplan and the others are real variations of it.
3. WHICH THESIS: the stated gameplan if there is one (0); else, if a list was given, the one it is
   already pursuing; otherwise the one with the best expected results at this bracket. 0-based."""
    return ask(SYSTEM, prompt, THESIS_SCHEMA, effort="high")


def _pairs(a, b):
    """Is (a, b) a legal two-commander pairing?"""
    ka, kb = set(a.get("keywords") or []), set(b.get("keywords") or [])
    ta, tb = type_line(a), type_line(b)
    oa, ob = oracle(a), oracle(b)
    if "Partner" in ka and "Partner" in kb and "Partner with" not in oa and "Partner with" not in ob:
        return True
    if f"Partner with {b['name']}" in oa and f"Partner with {a['name']}" in ob:
        return True
    if "Friends forever" in ka and "Friends forever" in kb:
        return True
    if ("Choose a background" in {k.capitalize() for k in ka} and "Background" in tb) or \
       ("Choose a background" in {k.capitalize() for k in kb} and "Background" in ta):
        return True
    if "Doctor's companion" in ka and "Time Lord Doctor" in tb or "Doctor's companion" in kb and "Time Lord Doctor" in ta:
        return True
    return False


def _can_lead(c):
    tl = type_line(c).split("//")[0]
    return ("Legendary" in tl and "Creature" in tl) or "can be your commander" in oracle(c)


def check_swaps(role, identity):
    """Drop swap candidates that couldn't legally lead this deck (missing colors, bad pairing,
    not a commander); returns the list of problems found."""
    problems, kept = [], []
    need = set(identity)
    for cand in role.get("swap_candidates", []):
        names = cand["commanders"][:2]
        found = cards_bulk(names)
        cs = [found.get(n) for n in names]
        label = " + ".join(names)
        if any(c is None for c in cs):
            problems.append(f"{label}: not found on Scryfall")
            continue
        why = []
        if any(c.get("legalities", {}).get("commander") != "legal" for c in cs):
            why.append("not legal in Commander")
        if len(cs) == 1 and not _can_lead(cs[0]):
            why.append("can't be a commander on its own")
        if len(cs) == 2 and not _pairs(cs[0], cs[1]):
            why.append("not a legal pairing")
        have = set().union(*(set(c.get("color_identity") or []) for c in cs))
        if need - have:
            why.append(f"color identity {''.join(sorted(have)) or 'C'} doesn't cover the deck's "
                       f"{''.join(sorted(need))} (missing {''.join(sorted(need - have))})")
        if why:
            problems.append(f"{label}: {'; '.join(why)}")
        else:
            kept.append(cand)
    role["swap_candidates"] = kept
    role["swap_problems"] = problems
    if problems:
        role["swap_test"] = (role["swap_test"] + " [Checked against color identity and pairing rules: "
                             + "; ".join(problems) + ". "
                             + ("Valid swaps: " + ", ".join(" + ".join(c["commanders"]) for c in kept)
                                if kept else "No proposed swap is legal for this deck.") + "]")
    return problems


def measure_pools(theses, identity):
    base = f" id<={identity or 'C'} legal:commander game:paper"
    for t in theses:
        t["pool"] = []
        for q in t["pool_queries"]:
            try:
                n, _ = search(f"({q}){base}", limit=0)
            except Exception as e:  # a malformed query from the model
                n = f"error: {e}"
            t["pool"].append({"query": q, "matches": n})


# --------------------------------------------------------------------------------------------------
# Stage 2 - the peak plan within the bracket
# --------------------------------------------------------------------------------------------------
PEAK_SCHEMA = obj({
    "peak_summary": S,
    "engine_online_turn": I,
    "threaten_win_turn": I,
    "winning_lines": arr(obj({"line": S, "pieces_needed": S, "how_often": S})),
    "requirements": arr(obj({
        "system": S, "capability": S, "why": S, "covered_by_commander_or_engine": S,
        "rough_count": S})),
    "curve_shape": S,
    "bracket_guardrails": arr(S),
    "candidate_queries": arr(obj({"purpose": S, "query": S})),
    "cards_mentioned": arr(S),
})


def role_note(d):
    r = d["commander_role"]
    if r["role"] == "engine":
        return ""
    return (f"\nCOMMANDER ROLE: {r['role']} - {r['evidence']} It covers: {'; '.join(r['what_it_covers'])}. "
            "The plan comes from the 99, so do NOT mark cards down for lacking commander synergy, and "
            "commander protection is a lower priority than protecting the deck's own engine.")


def peak(cmdrs, identity, bracket, thesis, deck, d=None):
    deck_txt = ("\n\nCURRENT LIST:\n" + "\n".join(f"- {c['name']}" for c in deck)) if deck else ""
    prompt = f"""COMMANDER(S):
{chr(10).join(card_line(c) for c in cmdrs)}
Color identity: {identity or 'colorless'}. Target: {BRACKETS[bracket]}

THESIS: {json.dumps({k: thesis[k] for k in ('name', 'win_condition', 'how_the_commander_converts', 'game_plan', 'systems_emphasis', 'strengths', 'weaknesses')}, indent=1)}{role_note(d) if d else ''}{deck_txt}

Define this deck at its PEAK - the strongest version that still honestly fits the bracket (don't
sandbag it, don't sneak above it). Then work backwards to what it needs:
- peak_summary: what a great game looks like, in a few sentences.
- engine_online_turn / threaten_win_turn: realistic targets for a strong draw at this bracket.
- winning_lines: the 1-3 lines that actually end games, what they need, and how often a typical
  game assembles them.
- requirements: the jobs the deck must do to hit those targets, as CAPABILITIES ("cast the commander
  on turn 3 with a creature to protect", "refill after a board wipe", "answer a combo piece at
  instant speed"), each tied to a system, with what the commander or engine already covers and a
  rough count range. Count a card toward every job it does - do not copy the generic 10/10/10.
- curve_shape: where the deck's spells should sit by mana value and why.
- bracket_guardrails: what the deck must NOT include to stay in this bracket.
- candidate_queries: 6-12 Scryfall queries (no color/legality filters - those are added) that
  find cards for the thesis AND the requirements; prefer queries that surface cards doing two jobs
  for this deck (e.g. removal that is also an enchantment for an enchantress deck).
- cards_mentioned: every card name you used anywhere above, exactly as printed."""
    return ask(SYSTEM, prompt, PEAK_SCHEMA, effort="high")


# --------------------------------------------------------------------------------------------------
# Stage 2b - check the plan: card names against Scryfall, claims against Oracle text
# --------------------------------------------------------------------------------------------------
CHECK_SCHEMA = obj({"issues": arr(obj({"where": S, "claim": S, "problem": S, "fix": S}))})


def check_plan(cmdrs, identity, d, thesis, plan):
    """Names that don't exist, are off-identity or not Commander-legal are flagged without a model call;
    then one call reads the plan against the Oracle text of every card it names and lists claims
    that contradict the rules, the cards, or the plan's own 'does not affect' list."""
    flags, real = [], []
    for name, c in cards_bulk(plan.get("cards_mentioned", [])).items():
        if c is None:
            flags.append({"where": "cards", "claim": name, "problem": "no such card on Scryfall", "fix": "drop it"})
            continue
        off = set(c.get("color_identity") or []) - set(identity)
        if off:
            flags.append({"where": "cards", "claim": c["name"], "fix": "drop it",
                          "problem": f"outside the deck's color identity ({''.join(sorted(off))})"})
        elif c.get("legalities", {}).get("commander") != "legal":
            flags.append({"where": "cards", "claim": c["name"], "problem": "not legal in Commander", "fix": "drop it"})
        else:
            real.append(c)
    prompt = f"""COMMANDER(S):
{chr(10).join(card_line(c) for c in cmdrs)}

WHAT IT DOES NOT AFFECT (from the analysis): {'; '.join(d['primitive']['does_not_affect'])}

THESIS: {json.dumps({k: thesis[k] for k in ('name', 'win_condition', 'how_the_commander_converts', 'game_plan')}, indent=1)}
PEAK PLAN: {json.dumps({k: plan[k] for k in ('peak_summary', 'winning_lines', 'requirements', 'curve_shape')}, indent=1)}

ORACLE TEXT OF THE CARDS IT NAMES:
{chr(10).join('- ' + card_line(c) for c in real[:80])}

Check the plan like a rules-savvy editor. List every claim that is WRONG: a card that doesn't do
what the plan says (read its Oracle text), an interaction the rules don't allow, a card listed as
benefiting from the commander when the 'does not affect' list or the card's wording says it
doesn't (e.g. a beginning-of-combat trigger counted as an attack trigger), or two parts of the plan
that contradict each other. For each: where it is, the claim, the problem, and the fix. Return an
empty list if nothing is wrong - don't pad it with style notes."""
    got = ask(SYSTEM, prompt, CHECK_SCHEMA, effort="high")
    return flags + got["issues"]


# --------------------------------------------------------------------------------------------------
# Stage 3 - candidates
# --------------------------------------------------------------------------------------------------
def gather(plan, thesis, identity, bracket, deck, cmdr_names, per_query=12, cap=72):
    base = f" id<={identity or 'C'} legal:commander game:paper -t:basic"
    if bracket <= 2:
        base += " -is:gamechanger"
    seen = {n.lower() for n in cmdr_names}
    picks = []
    for c in deck:  # the player's own cards are always scored
        if c["name"].lower() not in seen:
            seen.add(c["name"].lower())
            picks.append(c)
    for c in cards_bulk(thesis.get("signature_cards", [])).values():
        if c and c["name"].lower() not in seen and c.get("legalities", {}).get("commander") == "legal":
            seen.add(c["name"].lower())
            picks.append(c)
    queries = [q["query"] for q in plan["candidate_queries"]] + thesis["pool_queries"]
    for q in queries:
        try:
            _, got = search(f"({q}){base}", limit=per_query)
        except Exception:
            continue
        for c in got:
            if len(picks) >= cap:
                break
            if c["name"].lower() not in seen and "Land" not in type_line(c).split("//")[0]:
                seen.add(c["name"].lower())
                picks.append(c)
    return picks


# --------------------------------------------------------------------------------------------------
# Stage 4 - score with the player's card questions
# --------------------------------------------------------------------------------------------------
SCORE_SCHEMA = obj({"cards": arr(obj({
    "name": S,
    "jobs": arr(S),
    "solves_or_advances": S,
    "cost_fit": S,
    "intangibles": S,
    "best_case": S,
    "most_common_case": S,
    "worst_case": S,
    "needs": arr(obj({
        "kind": {"type": "string", "enum": ["class", "card", "line"]},
        "name": S,
        "count": I,
        "for": {"type": "string", "enum": ["floor", "ceiling"]},
        "found_by": arr(S),
    })),
    "value_ceiling": I,
    "value_floor": I,
    "value_dead": I,
    "expected_value": I,
    "attention": S,
    "marginal_value": S,
    "verdict": {"type": "string", "enum": ["core", "strong", "playable", "fringe", "cut"]},
    "reasoning": S,
}))})

CARD_QUESTIONS = """Judge each card with the player's own questions - a soft score, not a checklist:
 1. Does it solve a problem (ramp, draw, protection, removal) or advance the plan (engine piece,
    token maker, redundancy for a key job, synergy)?   -> solves_or_advances
 2. Does it do MORE than one of those in THIS deck?    -> jobs (every job it actually does here)
 3. Costed right / castable when the deck needs it?    -> cost_fit (against the curve and the targets)
 4. Intangibles? (a face-up "rattlesnake" that makes the table play around you, politics, flexibility)
 5. RANGE OF OUTCOMES: best case (everything it can do at once), most common case (how it actually
    plays in this deck most games), worst case (the real floor - usually stuck in hand with no window
    to cast it; a value it only gives once cast is NOT its worst case), and expected_value 1-10 that
    weighs the best case by how often THIS deck reaches it.
 6. Instant speed is marked on the card line - use it, don't guess.
 7. Does it draw unwanted attention, and can it survive it?   -> attention
 8. Leave it out - does the deck feel weaker? What would take its slot?   -> marginal_value
NEEDS - what the card must have alongside it, so the odds can be COMPUTED (do not guess them):
 - Prefer a CLASS whenever any member of it does the job: Krark-Clan Ironworks needs
   "expendable_artifacts" (count 1+), not Scrap Trawler. Use only the class keys listed above.
 - Use kind "card" only for a specific named piece a line truly requires, and list in found_by the
   cards in THIS list that can fetch it (tutors that can actually find it - check their text).
 - Use kind "line" (name = a line key listed above) when the card's best case is a GAME STATE - e.g.
   a free outlet that closes the game once an engine is running but out of fuel, or a payoff that
   only matters once a winning line is assembled. Prefer this over naming one piece of that line.
 - for: "floor" = what the card needs to do its everyday job; "ceiling" = what its best case
   needs on top of that. A card that's fine alone has no floor needs.
 - value_ceiling: 1-10 when floor AND ceiling needs are met. value_floor: 1-10 when only the floor
   needs are met. value_dead: 1-10 when even the floor needs aren't met (in play doing nothing, or
   stuck in hand). The code weighs these by the computed odds; expected_value is your own overall
   estimate, kept only for comparison.
Verdict: core (the deck is worse without it), strong, playable, fringe, cut - your own call, kept for
comparison; the report's verdict comes from the computed expected value. Reasoning: one or two
sentences on the deciding factor, citing the mechanism in this deck - never just a category name."""


def score(cards, cmdrs, identity, bracket, thesis, plan, batch=10, d=None, model=None, classes=None, counts=None,
          lines=None, needs=None):
    cls_txt = ""
    if classes:
        cls_txt = "\nRESOURCE CLASSES (count in this list):\n" + "\n".join(
            f"- {c['key']} ({(counts or {}).get(c['key'], c['target_count'])}): {c['description']}" for c in classes)
    if lines:
        cls_txt += "\nWINNING LINES (reference by key):\n" + "\n".join(
            f"- {ln['key']}: {ln['name']} - needs " + ", ".join(n['name'] for n in ln['needs']) for ln in lines)
    context = f"""COMMANDER(S):
{chr(10).join(card_line(c) for c in cmdrs)}
Color identity: {identity or 'colorless'}. Target: {BRACKETS[bracket]}

THESIS: {thesis['name']} - {thesis['win_condition']}{role_note(d) if d else ''}
How the commander converts: {thesis['how_the_commander_converts']}
PEAK PLAN: {plan['peak_summary']}
Targets: engine online turn {plan['engine_online_turn']}, threatening a win turn {plan['threaten_win_turn']}.
Requirements:
{chr(10).join(f"- [{r['system']}] {r['capability']} (covered already: {r['covered_by_commander_or_engine']}; ~{r['rough_count']})" for r in plan['requirements'])}
Curve: {plan['curve_shape']}{cls_txt}
{("Corrections to the plan (these override it):" + chr(10) + chr(10).join(f"- {i['claim']}: {i['problem']}" for i in plan.get('issues', []))) if plan.get('issues') else ''}

{CARD_QUESTIONS}"""
    chunks = [cards[i:i + batch] for i in range(0, len(cards), batch)]

    schema = SCORE_SCHEMA
    if needs is not None:  # needs are fixed (cached) - ask only for the judgments
        item = json.loads(json.dumps(SCORE_SCHEMA["properties"]["cards"]["items"]))
        item["properties"].pop("needs")
        item["required"] = [k for k in item["required"] if k != "needs"]
        schema = obj({"cards": arr(item)})

    def fixed(c):
        n = (needs or {}).get(c["name"].lower())
        if not n:
            return ""
        parts = "; ".join(f"{x['name']}{' x' + str(x['count']) if x['count'] > 1 else ''} ({x['for']})" for x in n["needs"])
        return f"\n    NEEDS (fixed): {parts or 'none - fine on its own'}. {n.get('why', '')}"

    def one(chunk):
        body = "\n".join(f"- {card_line(c, roles_for(c['name']))}{fixed(c)}" for c in chunk)
        note = (" Each card's NEEDS are fixed and given - judge value_ceiling, value_floor and value_dead "
                "against exactly those needs." if needs is not None else "")
        got = ask(SYSTEM, context + f"\n\nCARDS TO JUDGE ({len(chunk)}) - return one entry per card, same names.{note}\n{body}",
                  schema, effort="medium", model=model)
        return got["cards"]

    hb(f"score: {len(cards)} cards in {len(chunks)} batches ({(model or MODEL).replace('claude-', '')})")
    out = run_batches(chunks, one, lambda c: c["name"])
    if needs is not None:
        for s in out:
            s["needs"] = (needs.get(s["name"].lower()) or {}).get("needs", [])
    by = {c["name"].lower(): c for c in cards}
    for s in out:
        c = by.get(s["name"].lower())
        if c:
            s["mana_cost"], s["mv"] = c.get("mana_cost") or "", c.get("cmc", 0)
            s["instant_speed"] = is_instant_speed(c)
            s["game_changer"] = bool(c.get("game_changer"))
            s["is_land"] = "Land" in type_line(c).split("//")[0]
    order = {"core": 0, "strong": 1, "playable": 2, "fringe": 3, "cut": 4}
    return sorted(out, key=lambda s: (order[s["verdict"]], -s["expected_value"]))


# --------------------------------------------------------------------------------------------------
# Stage 4b - resource classes, tagging and computed odds
# --------------------------------------------------------------------------------------------------
CLASSES_SCHEMA = obj({
    "classes": arr(obj({"key": S, "description": S, "target_count": I})),
    "lines": arr(obj({"key": S, "name": S, "needs": arr(obj({
        "kind": {"type": "string", "enum": ["class", "card"]},
        "name": S,
        "count": I,
        "found_by": arr(S),
    }))})),
})
TAG_SCHEMA = obj({"cards": arr(obj({"name": S, "classes": arr(S)}))})


def derive_classes(cmdrs, thesis, plan, d):
    prompt = f"""COMMANDER(S):
{chr(10).join(card_line(c) for c in cmdrs)}
THESIS: {thesis['name']} - {thesis['win_condition']}
ENGINE: {d['primitive']['what_it_does']}
REQUIREMENTS: {json.dumps([r['capability'] for r in plan['requirements']])}

List the 6-14 RESOURCE CLASSES this deck's cards consume or supply - functional groups where any
member does the job, so the odds of having one can be counted. SPLIT a class whenever an attribute
decides whether a card can use it: SPEED (instant speed / at will, vs sorcery speed, vs only on a
trigger such as an attack) and WHAT IT ACCEPTS (artifacts, creatures, either). A sacrifice outlet
that only works on an attack trigger cannot answer a spell or ability on the stack; a creature-only
outlet cannot sacrifice an artifact. Name and describe classes so those limits are explicit. Examples: expendable_artifacts
(cheap artifacts or artifact tokens you don't mind sacrificing), creature_fodder (creatures or
creature-token makers you don't mind losing), instant_artifact_sac_outlets (free, at instant speed,
can sacrifice artifacts), instant_creature_sac_outlets, triggered_sac_outlets (only on a trigger),
graveyard_recursion, drain_payoffs, card_draw_engines, tutors, ramp. Use snake_case keys, a one-line
description of what qualifies, and target_count = how many cards of that class a well-built version of
this deck runs. Include a card_draw_engines class (repeatable or burst card draw) - the odds use it.

Then structure the plan's WINNING LINES so their odds can be computed:
{json.dumps(plan['winning_lines'], indent=1)}
For each line: key line_0, line_1, ...; a short name; and its needs - the pieces that must be on the
battlefield together, as classes (any member works: prefer this) or specific named cards (only when
that exact card is required), with found_by = tutors in the list that can fetch it."""
    got = ask(SYSTEM, prompt, CLASSES_SCHEMA, effort="medium")
    return got["classes"], got["lines"]


def tag_cards(cards, classes, model="claude-haiku-5-5", batch=30):
    """Which classes each card belongs to - a cheap classification pass."""
    keys = {c["key"] for c in classes}
    legend = "\n".join(f"- {c['key']}: {c['description']}" for c in classes)
    chunks = [cards[i:i + batch] for i in range(0, len(cards), batch)]

    def one(chunk):
        body = "\n".join(f"- {card_line(c)}" for c in chunk)
        got = ask(SYSTEM, f"CLASSES:\n{legend}\n\nFor each card below, list every class it belongs to IN THIS "
                          f"DECK (a card can be in several, or none). Use only the keys above, and respect each "
                          f"description's limits exactly: a creature-only outlet is not an artifact outlet, an "
                          f"attack-triggered sacrifice is not instant speed, a one-shot spell is not repeatable."
                          f"\n\n{body}",
                  TAG_SCHEMA, effort="low", model=model)
        return got["cards"]

    tags = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(one, chunks):
            for r in res:
                tags[r["name"].lower()] = [k for k in r["classes"] if k in keys]
    return tags


def tag_all(cmdrs, cards, classes):
    """Command-zone cards matter most (always available), so a stronger model tags them; Haiku tags the rest."""
    tags = tag_cards(cards, classes)
    tags.update(tag_cards(cmdrs, classes, model="claude-opus-5-5"))
    return tags


CACHE_DIR = ROOT / "lab_cache"


def deck_classes(cmdrs, thesis, plan, d, cards, key, refresh=False):
    """Classes, winning lines and per-card tags, built ONCE per deck and thesis and cached, so every
    later scoring run uses the same counts. Cards added since get tagged and appended; nothing already
    tagged is re-tagged unless refresh=True. The cache file is plain JSON - review or edit it."""
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"{key}.json"
    if path.exists() and not refresh:
        cached = json.loads(path.read_text(encoding="utf-8"))
        classes, lines, tags = cached["classes"], cached["lines"], cached["tags"]
        new = [c for c in cards if c["name"].lower() not in tags]
        if new:
            tags.update(tag_cards(new, classes))
            path.write_text(json.dumps({**cached, "tags": tags}, indent=1), encoding="utf-8")
        return classes, lines, tags
    classes, lines = derive_classes(cmdrs, thesis, plan, d)
    tags = tag_all(cmdrs, cards, classes)
    path.write_text(json.dumps({"thesis": thesis["name"], "classes": classes, "lines": lines, "tags": tags},
                               indent=1), encoding="utf-8")
    return classes, lines, tags


NEED_ITEM = obj({
    "kind": {"type": "string", "enum": ["class", "card", "line"]},
    "name": S,
    "count": I,
    "for": {"type": "string", "enum": ["floor", "ceiling"]},
    "found_by": arr(S),
})
NEEDS_SCHEMA = obj({"cards": arr(obj({"name": S, "needs": arr(NEED_ITEM), "why": S}))})


def derive_needs(cards, cmdrs, thesis, classes, lines, counts, key, deck_names=(), refresh=False, batch=12):
    """What each card needs alongside it to do its job in THIS deck - a mechanical fact about the card
    and the list, so it's decided once and cached with the deck's classes (lab_cache/<key>.json,
    under "needs"); scoring runs then only judge values. Cards missing from the cache are added."""
    path = CACHE_DIR / f"{key}.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    have = {} if refresh else cache.get("needs", {})
    todo = [c for c in cards if c["name"].lower() not in have]
    if todo:
        cls_txt = "\n".join(f"- {c['key']} ({(counts or {}).get(c['key'], c['target_count'])}): {c['description']}"
                            for c in classes)
        line_txt = "\n".join(f"- {ln['key']}: {ln['name']} - needs " + ", ".join(n['name'] for n in ln['needs'])
                             for ln in lines)
        lst = ", ".join(sorted(deck_names)) if deck_names else "(no list - assume a well-built version)"
        ctx = f"""COMMANDER(S):
{chr(10).join(card_line(c) for c in cmdrs)}
THESIS: {thesis['name']} - {thesis['win_condition']}
RESOURCE CLASSES (count in this list):
{cls_txt}
WINNING LINES:
{line_txt}
THE LIST: {lst}

For each card below, list what it NEEDS alongside it to do its job in this deck. This is a mechanical
question about the card's text and the list - not a judgment of how good it is.
 - Prefer a CLASS whenever any member of it does the job (Krark-Clan Ironworks needs
   expendable_artifacts, not Scrap Trawler). Use only the class keys above. count = how many members
   it needs at once.
 - kind "card" only for a specific named piece that is truly required, with found_by = the cards in
   THE LIST that can fetch it (check that each tutor can actually find it).
 - kind "line" (name = a line key) when the card's best case is a game state - a winning line being
   assembled, or an engine running but out of fuel.
 - for: "floor" = needed for its everyday job; "ceiling" = needed for its best case on top of that.
   A card that is fine on its own has no floor needs. Respect timing and type limits: an outlet that
   only fires on an attack can't answer a spell on the stack; a creature-only outlet can't sacrifice an
   artifact.
 - why: one line on the floor and the ceiling.
Return one entry per card, using the card's exact name."""
        chunks = [todo[i:i + batch] for i in range(0, len(todo), batch)]

        def one(chunk):
            body = "\n".join(f"- {card_line(c)}" for c in chunk)
            return ask(SYSTEM, ctx + f"\n\nCARDS ({len(chunk)}):\n{body}", NEEDS_SCHEMA, effort="medium")["cards"]

        hb(f"needs: {len(todo)} cards in {len(chunks)} batches")
        for res in run_batches(chunks, one, lambda c: c["name"]):
            have[res["name"].lower()] = res
        CACHE_DIR.mkdir(exist_ok=True)
        path.write_text(json.dumps({**cache, "needs": have}, indent=1), encoding="utf-8")
    return have


def _norm(name):
    return name.lower().split(" // ")[0].strip()


def run_batches(chunks, fn, name_of, retries=2, workers=4):
    """Run fn over chunks in parallel and make sure every card comes back: names the model dropped
    (or renamed) are retried in a smaller batch, up to `retries` times."""
    out = []
    pending = chunks
    for attempt in range(retries + 1):
        missing = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for chunk, res in zip(pending, ex.map(fn, pending)):
                got = {_norm(r["name"]): r for r in res}
                for c in chunk:
                    r = got.get(_norm(name_of(c)))
                    if r is None:
                        missing.append(c)
                    else:
                        r["name"] = name_of(c)
                        out.append(r)
        if not missing:
            break
        hb(f"  {len(missing)} card(s) missing from batch results; retrying ({attempt + 1}/{retries})")
        pending = [missing[i:i + 5] for i in range(0, len(missing), 5)]
    else:
        hb(f"  gave up on {len(missing)} card(s): {', '.join(name_of(c) for c in missing)}")
    return out


def p_at_least(K, k, n, N=99):
    """Chance of seeing at least k of K copies in n cards drawn from N (hypergeometric)."""
    from math import comb
    if k <= 0:
        return 1.0
    if K < k:
        return 0.0
    n = max(0, min(n, N))
    return sum(comb(K, i) * comb(N - K, n - i) for i in range(k, min(K, n) + 1)) / comb(N, n)


def line_odds(lines, classes, tags, deck_names, cmdr_names, seen):
    """Odds that each winning line has all its pieces by the win turn - computed with the same need
    logic the card scores use (a stand-in card whose only need is the line)."""
    out = {}
    for ln in lines:
        probe = [{"name": f"__{ln['key']}__", "verdict": "playable", "value_ceiling": 1, "value_floor": 0,
                  "value_dead": 0, "needs": [{"kind": "line", "name": ln["key"], "count": 1, "for": "ceiling",
                                              "found_by": []}]}]
        apply_odds(probe, classes, tags, deck_names, cmdr_names, seen, lines)
        out[ln["key"]] = probe[0]["p_ceiling"]
    return out


VERDICT_BY_EV = [(7.5, "core"), (6.5, "strong"), (5.0, "playable"), (3.5, "fringe"), (-1, "cut")]


def horizons(plan, counts, classes):
    """Cards seen by the engine turn (floor needs: the card has to work in the normal flow of a game),
    and by the win turn plus extra cards from draw engines (ceiling needs: finishing lines happen late,
    in decks that dig). Heuristic: each draw engine in the list adds ~0.4 cards seen over a game."""
    eng = max(1, int(plan.get("engine_online_turn") or 5))
    win = max(eng, int(plan.get("threaten_win_turn") or eng + 2))
    draw_key = next((c["key"] for c in classes if "draw" in c["key"]), None)
    extra = min(15, round(0.4 * (counts.get(draw_key, 0) if draw_key else 0)))
    return 7 + eng, 7 + win + extra


def apply_odds(scored, classes, tags, deck_names, cmdr_names, seen, lines=None):
    """Turn each card's needs into probabilities from the deck's real class counts, then weigh its
    ceiling / floor / dead values into a computed expected value and verdict. `seen` is
    (cards seen for floor needs, cards seen for ceiling needs)."""
    seen_floor, seen_ceil = seen if isinstance(seen, tuple) else (seen, seen)
    cmd = {n.lower() for n in cmdr_names}
    in_list = set(deck_names) | cmd
    counts = {c["key"]: 0 for c in classes}
    cmd_classes = set()
    if deck_names:
        for n in deck_names:
            for k in tags.get(n, []):
                counts[k] += 1
    else:  # no list: assume a well-built version of the deck
        counts = {c["key"]: c["target_count"] for c in classes}
    for n in cmd:
        cmd_classes |= set(tags.get(n, []))

    line_by = {ln["key"]: ln for ln in (lines or [])}

    def p_need(s, need, n_seen):
        if need["kind"] == "line":
            ln = line_by.get(need["name"])
            if not ln:
                return 0.5  # unknown line key - stay neutral rather than reward or punish
            p = 1.0
            for sub in ln["needs"]:
                if sub["name"].lower() == s["name"].lower():
                    continue  # this card is itself one of the pieces
                p *= p_need(s, {**sub, "for": "ceiling"}, n_seen)
            return p
        if need["kind"] == "class":
            key = need["name"]
            if key in cmd_classes:
                return 1.0
            K = counts.get(key, 0) - (1 if key in tags.get(s["name"].lower(), []) and s["name"].lower() in deck_names else 0)
            return p_at_least(K, max(1, need["count"]), n_seen - 1)
        target = need["name"].lower()
        if target in cmd:
            return 1.0
        finders = [f for f in need.get("found_by", []) if f.lower() in in_list]
        K = (1 if (target in in_list or not deck_names) else 0) + len(finders)
        return p_at_least(K, 1, n_seen - 1)

    for s in scored:
        floor = [n for n in s.get("needs", []) if n["for"] == "floor"]
        ceil = [n for n in s.get("needs", []) if n["for"] == "ceiling"]
        pf = 1.0
        for n in floor:
            pf *= p_need(s, n, seen_floor)
        pc = pf
        for n in ceil:
            pc *= p_need(s, n, seen_ceil)
        vc, vf, vd = s["value_ceiling"], s["value_floor"], s["value_dead"]
        ev = pc * vc + (pf - pc) * vf + (1 - pf) * vd
        s.update(p_floor=round(pf, 2), p_ceiling=round(pc, 2), ev_computed=round(ev, 1),
                 model_verdict=s["verdict"], verdict=next(v for cut, v in VERDICT_BY_EV if ev >= cut))
    order = {"core": 0, "strong": 1, "playable": 2, "fringe": 3, "cut": 4}
    scored.sort(key=lambda s: (order[s["verdict"]], -s["ev_computed"]))
    return counts


# --------------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------------
def report(cmdrs, bracket, d, ti, plan, scored, deck_names):
    t = d["theses"][ti]
    L = [f"# {' + '.join(c['name'] for c in cmdrs)} - bracket {bracket}", "",
         "## Commander role", f"**{d['commander_role']['role'].replace('_', ' ')}** (plan comes from: "
         f"{d['plan_source'].replace('_', ' ')}) - {d['commander_role']['evidence']}", "",
         f"- **Cards in the list that use it:** {', '.join(d['commander_role']['deck_cards_using_it']) or 'none'}",
         f"- **Swap test:** {d['commander_role']['swap_test']}",
         *([f"- **Legal replacements:** " + "; ".join(f"{' + '.join(c['commanders'])} ({c['deck_changes']})"
                                                     for c in d['commander_role']['swap_candidates'])]
           if d['commander_role'].get('swap_candidates') else []),
         f"- **What it covers:** {'; '.join(d['commander_role']['what_it_covers'])}", "",
         "## The core engine", d["primitive"]["what_it_does"], "",
         f"- **Supplies:** {'; '.join(d['primitive']['supplies'])}",
         f"- **Demands:** {'; '.join(d['primitive']['demands'])}",
         f"- **Rewards:** {'; '.join(d['primitive']['rewards'])}",
         f"- **Does not affect:** {'; '.join(d['primitive']['does_not_affect'])}", "",
         "## Theses"]
    for i, th in enumerate(d["theses"]):
        mark = " **(analysed below)**" if i == ti else ""
        pool = ", ".join(f"{p['matches']}" for p in th.get("pool", []))
        L += [f"### {i}. {th['name']}{mark}", f"*Wins by:* {th['win_condition']}  ",
              f"*Commander converts:* {th['how_the_commander_converts']}  ",
              f"*Plan:* {th['game_plan']}  ", f"*Systems:* {th['systems_emphasis']}  ",
              f"*Strengths:* {'; '.join(th['strengths'])}  ", f"*Weaknesses:* {'; '.join(th['weaknesses'])}  ",
              f"*Pool depth (cards matching each query, in identity):* {pool}", ""]
    L += [f"*Picked {ti}: {d['which_thesis']['why']}*", "", f"## Peak plan - {t['name']}",
          plan["peak_summary"], "",
          f"Engine online by turn **{plan['engine_online_turn']}**, threatening a win by turn "
          f"**{plan['threaten_win_turn']}**.", "", "**Winning lines**"]
    L += [f"- {w['line']} - needs {w['pieces_needed']}; {w['how_often']}" for w in plan["winning_lines"]]
    L += ["", "**Requirements (capabilities, not quotas)**", "", "| System | Capability | Already covered by | ~Count |",
          "|---|---|---|---|"]
    L += [f"| {r['system']} | {r['capability']} | {r['covered_by_commander_or_engine']} | {r['rough_count']} |"
          for r in plan["requirements"]]
    if plan.get("issues"):
        L += ["", "**Plan check - corrections (read these before the plan above)**", ""]
        L += [f"- *{i['where']}* - {i['claim']}: {i['problem']} -> {i['fix']}" for i in plan["issues"]]
    L += ["", f"**Curve:** {plan['curve_shape']}", "", "**Bracket guardrails:** " + "; ".join(plan["bracket_guardrails"]),
          "", "## Card evaluations", "",
          *([f"Class counts in the list: " + ", ".join(f"{k} {v}" for k, v in plan["class_counts"].items()),
             f"Command zone (always available): " + "; ".join(f"{n}: {', '.join(v) or 'none'}" for n, v in plan["commander_tags"].items()),
             *[f"- **{c['key']}** ({plan['class_counts'].get(c['key'], 0)}): {c['description']}" for c in plan["classes"]],
             f"Cards seen: {plan['cards_seen'][0]} for everyday needs (by the engine turn), {plan['cards_seen'][1]} for "
             "best cases (by the win turn, counting the deck's draw engines).", ""]
            if plan.get("class_counts") else []),
          "*Verdict and EV are computed: each card's ceiling / floor / dead values weighed by the odds "
          "(from the list's class counts) of having what it needs by the target turn. The model's own "
          "verdict is shown when it differs.*", "",
          "| Verdict | EV | P(floor) | P(ceiling) | Card | Cost | Needs | Deciding factor |",
          "|---|---|---|---|---|---|---|---|"]
    for s in scored:
        tag = (" *(in deck)*" if s["name"].lower() in deck_names else "") + (" ⚡" if s.get("instant_speed") else "") \
              + (" GC" if s.get("game_changer") else "")
        needs = "; ".join(f"{n['name']}{'x' + str(n['count']) if n['count'] > 1 else ''} ({n['for']})"
                          for n in s.get("needs", [])) or "-"
        mv = f" (model: {s['model_verdict']})" if s.get("model_verdict") and s["model_verdict"] != s["verdict"] else ""
        L.append(f"| {s['verdict']}{mv} | {s.get('ev_computed', s['expected_value'])} | {s.get('p_floor', 1):.0%} | "
                 f"{s.get('p_ceiling', 1):.0%} | {s['name']}{tag} | {s.get('mana_cost', '')} | {needs} | {s['reasoning']} |")
    L += ["", "## Range of outcomes (core and strong)", ""]
    for s in scored:
        if s["verdict"] in ("core", "strong"):
            L += [f"**{s['name']}** - EV {s['expected_value']}",
                  f"- Best: {s['best_case']}", f"- Usually: {s['most_common_case']}",
                  f"- Worst: {s['worst_case']}", f"- Cost: {s['cost_fit']} · Intangibles: {s['intangibles']}"
                  f" · Attention: {s['attention']}", f"- Without it: {s['marginal_value']}", ""]
    return "\n".join(L)


def main():
    global MODEL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("commander", nargs="+", help="commander name(s); partner / Background as a second name")
    ap.add_argument("--bracket", type=int, choices=[2, 3, 4], default=3)
    ap.add_argument("--thesis", type=int, help="analyse this thesis (0-based) instead of the recommended one")
    ap.add_argument("--deck", help="a decklist file ('1 Card Name' lines) to infer the thesis and score")
    ap.add_argument("--theme", help="your gameplan in a sentence - outranks the commander and the list")
    ap.add_argument("--refresh-classes", action="store_true",
                    help="rebuild this deck's cached resource classes and tags (lab_cache/) instead of reusing them")
    ap.add_argument("--cap", type=int, default=72, help="max candidate cards to score")
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()
    MODEL = args.model

    cmdrs = [card(n) for n in args.commander]
    identity = "".join(c for c in "WUBRG" if any(c in (x.get("color_identity") or []) for x in cmdrs))
    deck = []
    if args.deck:
        for line in Path(args.deck).read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\s*(\d+)?x?\s*([^#(]+?)\s*(\(.*)?$", line)
            if m and m.group(2).strip() and not line.strip().startswith(("//", "#")):
                try:
                    c = card(m.group(2).strip())
                except SystemExit as e:
                    print(f"  skipped: {e}")
                    continue
                if "Basic" not in type_line(c):
                    deck.append(c)
    print(f"[1/4] decomposing {' + '.join(c['name'] for c in cmdrs)} ({identity}) at bracket {args.bracket}...", flush=True)
    d = decompose(cmdrs, identity, args.bracket, deck, args.theme)
    print(f"   commander role: {d['commander_role']['role']} (plan from {d['plan_source']})", flush=True)
    bad = check_swaps(d["commander_role"], identity)
    if bad:
        print(f"   swap test: {len(bad)} illegal replacement(s) dropped: {'; '.join(bad)}", flush=True)
    measure_pools(d["theses"], identity)
    ti = args.thesis if args.thesis is not None else d["which_thesis"]["index"]
    ti = max(0, min(ti, len(d["theses"]) - 1))
    for i, th in enumerate(d["theses"]):
        print(f"   {'>' if i == ti else ' '} {i}. {th['name']} - pool {[p['matches'] for p in th['pool']]}", flush=True)
    print(f"[2/4] peak plan for thesis {ti}...", flush=True)
    plan = peak(cmdrs, identity, args.bracket, d["theses"][ti], deck, d)
    print("      checking the plan against Scryfall and the card text...", flush=True)
    plan["issues"] = check_plan(cmdrs, identity, d, d["theses"][ti], plan)
    print(f"      {len(plan['issues'])} issue(s) found", flush=True)
    print("[3/4] gathering candidates...", flush=True)
    cands = gather(plan, d["theses"][ti], identity, args.bracket, deck, [c["name"] for c in cmdrs], cap=args.cap)
    print(f"[4/4] scoring {len(cands)} cards...", flush=True)
    print("      resource classes + tagging...", flush=True)
    key = re.sub(r"[^a-z0-9]+", "-", "-".join(c["name"] for c in cmdrs).lower()).strip("-") + f"-b{args.bracket}"
    classes, lines, tags = deck_classes(cmdrs, d["theses"][ti], plan, d, cands, key, refresh=args.refresh_classes)
    deck_names = [c["name"].lower() for c in deck]
    counts = {c["key"]: sum(1 for n in deck_names if c["key"] in tags.get(n, [])) for c in classes} if deck else None
    needs = derive_needs(cands, cmdrs, d["theses"][ti], classes, lines, counts, key, deck_names,
                         refresh=args.refresh_classes)
    scored = score(cands, cmdrs, identity, args.bracket, d["theses"][ti], plan, d=d, classes=classes, counts=counts,
                   lines=lines, needs=needs)
    seen = horizons(plan, counts or {c["key"]: c["target_count"] for c in classes}, classes)
    counts = apply_odds(scored, classes, tags, deck_names, [c["name"] for c in cmdrs], seen, lines)
    plan.update(classes=classes, lines=lines, class_counts=counts, cards_seen=seen,
                commander_tags={c["name"]: tags.get(c["name"].lower(), []) for c in cmdrs})

    OUT_DIR.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", cmdrs[0]["name"].lower()).strip("-")
    stem = OUT_DIR / (f"{slug}-b{args.bracket}" + (f"-t{args.thesis}" if args.thesis is not None else ""))
    md = report(cmdrs, args.bracket, d, ti, plan, scored, {c["name"].lower() for c in deck})
    stem.with_suffix(".md").write_text(md, encoding="utf-8")
    stem.with_suffix(".json").write_text(json.dumps({"decomposition": d, "thesis_index": ti, "peak": plan,
                                                     "scores": scored}, indent=1), encoding="utf-8")
    if deck:  # store the analysis the advisor reads for this commander + bracket (deck_analysis.py)
        import deck_analysis
        odds = line_odds(lines, classes, tags, deck_names, [c["name"] for c in cmdrs], seen)
        saved = deck_analysis.save(deck_analysis.build(
            [c["name"] for c in cmdrs], args.bracket, deck_names, d, ti, plan, classes, lines, tags, counts, seen,
            scored, odds))
        hb(f"advisor analysis saved: {saved} - the advisor reads it on its next restart")
    print(f"done - ~${ask.cost:.2f}. Report: {stem.with_suffix('.md')}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
