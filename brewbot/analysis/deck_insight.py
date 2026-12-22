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
import os
import re
import time
from math import comb

from brewbot.rules import brackets
from brewbot.analysis import card_facts as cf
from brewbot.analysis import card_power as cpw
from brewbot.analysis import deck_targets as dt
from brewbot import paths

DIR = paths.CACHE / "insight"
MODEL = "claude-sonnet-5-5"
REUSE_JACCARD = 0.8  # a list this similar to an analysed one reuses its plan (counts are recomputed)
REUSE_CONTAIN = 0.8  # ...or one that still holds this share of the analysed list (cards only being added)
REGROW = 1.5  # ...unless the list has grown past this multiple of the analysed one (nonbasic cards)
# Bump when PROMPT / PLAN_SCHEMA change in a way that makes old plans wrong: older cached plans are then
# never reused, so every deck gets a fresh plan the next time it's analysed (~$0.10 each).
# v2 (2026-12-10): every win route gets a line, traps are rules facts only, unplaced cards are questions.
# v5 (2026-12-11): the hybrid plan - ramp / draw / interaction filled by code from Scryfall tags, their
# targets calculated; the model writes BDD's gameplan (one-sentence win, path, stance, sized skills).
PLAN_VERSION = 7  # 7: pace - how the deck plays to its bracket's win window
# The plan call's effort. Sonnet's adaptive thinking mostly skips thinking at "medium", so there's no
# reasoning to log; "high" thinks (and its summary is kept with the plan).
PLAN_EFFORT = os.getenv("ADVISOR_PLAN_EFFORT", "medium")
# The card sort's effort: it reads every card against every job, so it gets room to think.
SORT_EFFORT = os.getenv("ADVISOR_SORT_EFFORT", "high")
MIN_CARDS = 40  # below this many non-commander cards there is no plan to count yet: no model call
BASICS = {"plains", "island", "swamp", "mountain", "forest", "wastes"} | {
    f"snow-covered {b}" for b in ("plains", "island", "swamp", "mountain", "forest")}

BRACKETS = {b: brackets.bracket_line(b) for b in brackets.BRACKETS}  # official rules, see brackets.py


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
    "plan": _obj({"name": S, "win": S, "engine_turn": I, "win_turn": I, "threshold_cards": _arr(S),
                  "stance": {"type": "string", "enum": ["threat", "balanced", "controller"]}, "stance_why": S,
                  "pace_mode": {"type": "string", "enum": ["wins", "pressure", "stop", "drag", "behind", "fast"]},
                  "pace": S}),
    "path": _arr(S),
    "jobs": _arr(_obj({"key": S, "description": S, "kind": {"type": "string", "enum": ["skill", "piece"]},
                       "needed_by": I, "match": _arr(MATCH), "also": _arr(S), "except": _arr(S)})),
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
3. plan - the deck's character sheet, worked BACKWARDS from the win:
   name: a short name. win: how it wins in ONE sentence naming the specific cards ("Meren recurs Gray
   Merchant of Asphodel three or four times and drains the table"); then any backup route in a second
   sentence. Many decks have more than one route (combat, a combo, draining, milling the table, an
   alt-win): name every one the list supports, primary first. Milling opponents out IS a win.
   engine_turn / win_turn: the turn the plan is usually working and the turn it usually threatens to
   win, for this list at this bracket - honestly, whether that's inside the bracket's window or not.
   pace_mode: the Target line gives the bracket's PACE - the turns its games are usually won in. How does
   THIS deck play to it? "wins" - it threatens to close inside the window; "pressure" - by the window's
   last turn it has a strong board or engine the table must answer, and closes soon after; "stop" - it
   holds up cheap interaction that stops the others' wins and wins later; "drag" - a control deck that
   wants a long game and slows the table past the window (taxes, wipes, locks, counters); "behind" - as
   built it does none of these by then; "fast" - it usually wins BEFORE the window, so it plays above
   this bracket (a god hand doing it now and then is fine - this is for its typical game).
   pace: 1-2 sentences - what this deck prioritizes, in order, to play to that pace (the commander out
   on time, cheap or few-piece combo lines, fast mana, cheap instant-speed interaction, protection, a
   steady clock, slowing the table) - whichever fit this commander and list (the player's stated
   gameplan outranks your guess); and what the list is missing for it, if anything. Aim for the window,
   not faster.
   threshold_cards: the 1-3 cards that must be on the battlefield before the plan STARTS working - the
   commander when the plan runs through it, else the engine pieces. Not finishers. (The code reads their
   mana value as the deck's mana threshold and sizes its lands and ramp from it.)
   stance: "threat" when the deck IS the problem at the table (it builds a board or engine the others
   must answer - it needs protection), "controller" when it wins by stopping the others first (it needs
   more removal and wipes), else "balanced". stance_why: one line.
   path: 3-5 short steps from the winning board back to the opening turns, last turn first ("Turn 7:
   attack with ... while ... is out", "Turn 5: ... resolves", "Turn 3: ...") - what has to be on the
   battlefield by each turn, from cards in this list.
4. jobs - the gameplan SKILLS: the 2-8 categories the path needs beyond the basics. The commander's own
   abilities are its primary skills; these are the secondary ones: what powers the win, what makes it
   snowball (amplifiers), what the path needs on the battlefield. RAMP, CARD DRAW, INTERACTION (removal,
   counters, wipes, protection) AND LANDS ARE COUNTED BY THE CODE from Scryfall's tags - each card's
   UTILITY line shows where it already sits - so never make a job for them (no ramp, card_flow,
   removal, protection or wipe jobs). A line may still need "ramp", "card_flow" or "interaction". Tutors
   and recursion are skills only when the path leans on them (keys "tutors", "recursion"; a tutor finds
   a NONLAND card - fetching basics is ramp).
   kind: "skill" for a broad category the plan wants several of; "piece" for a small group a line needs
   (untappers, a loop's outlets) - pieces aren't sized, their odds show in the lines.
   needed_by: the turn the path first needs one (skills: the code sizes them from it - about 12 to see one
   by turn 2, 9 by turn 5, 7 by turn 8).
   Double duty is good: a card can sit in several skills and a utility bucket. Every nonland card that
   does something the plan uses should be in a skill or a utility bucket. Before you finish, go through
   the list once more: a nonland card in neither is almost always serving a route you haven't named yet
   (a mass land return in a landfall deck, mill creatures in a deck that mills the table) - add the skill
   or line it serves; leave it out only when it truly does nothing for any route.
   LANDS are their own category and never go in a job (the code drops them anyway). A modal double-faced
   card with a land side (Agadeem's Awakening) is a land first, but its SPELL side counts toward the
   skill that spell serves. A land that matters to a route (a fog land a land tutor fetches, a
   creature-land finisher) goes into a LINE as a named card need.
   Define each job as filters over the FACT tags (match: a card qualifies if any filter matches - tag
   plus optional scope / speeds / repeatable_only / free_only; leave speeds empty for any speed). SPLIT
   a job wherever speed or scope decides whether a card can do it: an attack-triggered outlet can't
   answer a tutor on the stack; a creature-only outlet can't sacrifice an artifact. Use also / except
   (exact card names from the list) for deck-specific membership the tags can't express, e.g. which
   creatures are the plan's real threats. snake_case keys, a one-line description each.
   NAME EXACTLY WHAT EVERY MEMBER DOES: the key and description must be true of each card in the job.
   When cards do different things for the same route, split them (extra_land_drops for Azusa and
   Exploration; play_lands_from_graveyard for Crucible of Worlds and Icetill Explorer) or name what
   they truly share (land_plays). Before you finish, read each job's members against its name. When the deck
   sacrifices creatures, keep a cheap-fodder skill (disposable bodies: token makers, creatures that
   leave value when they die, cheap bodies with high power for their cost).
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
def _thinking(msg):
    """The summarized reasoning from a response's thinking blocks ("" when none came back)."""
    return "\n\n".join((getattr(b, "thinking", "") or "").strip() for b in msg.content
                       if getattr(b, "type", "") == "thinking" and getattr(b, "thinking", "")).strip()


def _ask(prompt):
    import anthropic
    client = anthropic.Anthropic(timeout=240, max_retries=2)
    # display "summarized": the thinking is billed the same either way; this returns a readable summary of
    # it (the raw chain of thought is never returned), kept with the plan to show how it was worked out
    extra = {"thinking": {"type": "adaptive", "display": "summarized"}, "fallbacks": "default",
             "output_config": {"effort": PLAN_EFFORT, "format": {"type": "json_schema", "schema": PLAN_SCHEMA}}}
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
            return json.loads(text), cost, _thinking(msg)
        except json.JSONDecodeError as e:
            last = e
        except Exception as e:  # noqa: BLE001 - network / API errors: retry, then give up
            last = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"deck plan failed: {last}")


# --------------------------------------------------------------------------------------------------
# sorting: every nonland card's jobs, judged from its text (one call per plan, then one per batch of
# cards added to a list that reuses the plan)
# --------------------------------------------------------------------------------------------------
# The plan defines its jobs as filters over broad tags, and ramp / draw / interaction come from Scryfall's
# tags; both catch cards that don't do the job and miss cards that do. The sort reads each card's text
# against every job's description and gives the card's complete job list. Its answer is stored in the
# plan ("placed") and is authoritative for those cards; cards added later are sorted the next time the
# analysis may call a model, and until then are placed by the filters.
# Basic-job keys the sort may use: wipe and protection are kinds of interaction (the panel shows them apart).
SORT_BASIC = {
    "ramp": "makes mana beyond your land drop or puts extra lands onto the battlefield: mana rocks and dorks, "
            "land ramp spells, extra land drops, cost reducers, rituals, Treasure makers. A land fetched to your "
            "HAND only is fixing, not ramp; removal that gives the OPPONENT a land (Path to Exile) is not ramp.",
    "card_flow": "card advantage or access: draws cards, impulse-draws or plays cards from the top or from exile, "
                 "a repeatable 'do X, draw a card' engine, or cheap dig (Ponder, Impulse). Not: scry/surveil alone, "
                 "a tutor (finds one card, adds none), returning ONE card from the graveyard (that is recursion).",
    "interaction": "answers an opponent's permanent or spell one at a time: removal, counterspells, bounce, "
                   "edicts, and creatures/pingers that reliably kill something. Incidental damage a finisher "
                   "could aim at a creature doesn't count.",
    "wipe": "answers many opponents' permanents at once (board wipes, mass bounce, one-sided sweepers).",
    "protection": "keeps YOUR other permanents or your combo turn safe: grants hexproof / indestructible / "
                  "phasing / protection to your things, fogs, damage prevention, 'opponents can't cast spells "
                  "during your turn'. A card that only protects itself is not protection; counterspells are "
                  "interaction.",
}
_SORT_TO_UTILITY = {"ramp": "ramp", "card_flow": "card_flow", "interaction": "interaction",
                    "wipe": "interaction", "protection": "interaction"}

SORT_SCHEMA = _obj({"cards": _arr(_obj({"name": S, "jobs": _arr(S)})),
                    "new_jobs": _arr(_obj({"key": S, "description": S}))})

SORT_PROMPT = """Sort the cards of a Commander deck into the JOBS they do in it. A card's jobs decide how the deck
is counted (is there enough ramp, enough of each gameplan skill?) and a nonland card in no job reads as a
cut candidate - so every call matters.

COMMANDER(S): {cmdrs}
THE DECK'S PLAN: {plan}

THE JOBS (key: what every member must actually do):
BASICS - counted for every deck:
{basics}
THE PLAN'S JOBS:
{jobs}

Rules:
- Judge each card by its TEXT, in THIS deck, against the job's description. A job's key and description
  must be true of every member: a card that gains life is not a payoff for gaining life, a creature with
  lifelink doesn't grant lifelink, a mana dork is not a landfall payoff. Read power / toughness from the
  stats in brackets, never from memory.
- Give a card EVERY job it really does (double duty is common: a Treasure maker that draws is ramp and
  card_flow), and no job it only touches in passing. "now and then" still counts; "technically could" doesn't.
- Lands are never sorted here. A modal double-faced card is placed by its SPELL side.
- The GUESS beside each card comes from broad tags and is often wrong in both directions - correct it.
- Exact job keys only. A card that serves the plan in a way no job names: {new_jobs_rule}
- [] only for a card that truly does nothing for this deck's plan (it then reads as a cut candidate).

CARDS TO SORT ({n}):
{cards}"""

NEW_JOBS_FULL = ("when two or more cards share that purpose (recursion in a graveyard deck, goad in a goad deck), "
                 "add a job for it to new_jobs (at most 3: a snake_case key and a one-line description) and use "
                 "it; a lone card goes in the closest job that is true of it, or [].")
NEW_JOBS_INC = "put it in the closest job that is true of it, or []. Return new_jobs empty."


def _ask_sort(prompt):
    """The sorting call: (result, cost)."""
    import anthropic
    client = anthropic.Anthropic(timeout=240, max_retries=2)
    extra = {"thinking": {"type": "adaptive", "display": "summarized"}, "fallbacks": "default",
             "output_config": {"effort": SORT_EFFORT, "format": {"type": "json_schema", "schema": SORT_SCHEMA}}}
    with client.beta.messages.stream(model=MODEL, max_tokens=24000, system=SYSTEM,
                                     messages=[{"role": "user", "content": prompt}],
                                     extra_body=extra, betas=["server-side-fallback-2026-07-01"]) as s:
        msg = s.get_final_message()
    u = msg.usage
    pin, pout = cf.PRICES[MODEL]
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    return {**json.loads(text), "_reasoning": _thinking(msg)}, (u.input_tokens * pin + u.output_tokens * pout) / 1e6


def _sortable(cmdr_cards, deck_cards):
    """{lower name: card} for the nonland, non-commander cards the sort places (MDFCs by their spell side)."""
    cmdr_low = {c["name"].lower() for c in cmdr_cards}
    return {c["name"].lower(): c for c in deck_cards
            if c["name"].lower() not in BASICS | cmdr_low and not is_pure_land(c)}


def _guesses(plan, cmdr_cards, deck_cards, facts):
    """{lower name: [sort keys]} - where the tag filters and Scryfall's tags put each card now (ignoring any
    earlier sort), plus the job list as compute sees it (the code's fodder job included)."""
    bare = core_keys({**plan, "placed": {}})
    out = compute(bare, cmdr_cards, deck_cards, facts)
    parts = next((j.get("parts") or {} for j in out["jobs"] if j["key"] == "interaction"), {})
    wipes = {n.lower() for n in parts.get("wipes") or []}
    prot = {n.lower() for n in parts.get("protection") or []}
    g = {}
    for c in out["cards"]:
        n = c["name"].lower()
        ks = [k for k in c["jobs"] if k != "interaction"]
        if "interaction" in c["jobs"]:
            ks += [k for k, s in (("wipe", wipes), ("protection", prot)) if n in s] or ["interaction"]
        g[n] = ks
    return g, [j for j in out["jobs"] if not j.get("utility")], out["members"]


def sort_cards(plan, cmdr_cards, deck_cards, facts, log=print):
    """The plan with every unsorted nonland card's jobs judged from its text (plan["placed"]). The first
    sort of a plan places the whole list and may add jobs the plan missed; later ones place only the cards
    added since. (plan, cost). On failure the plan is returned unchanged - the filters still place cards."""
    cards = _sortable(cmdr_cards, deck_cards)
    placed = dict(plan.get("placed") or {})
    todo = [n for n in cards if n not in placed]
    if not todo:
        return plan, 0.0
    full = not placed
    guess, plan_jobs, members = _guesses(plan, cmdr_cards, deck_cards, facts)
    proper = {n: c["name"] for n, c in cards.items()}
    jobs_txt = []
    for j in plan_jobs:
        line = f"- {j['key']}: {j.get('description', '')}"
        if not full:  # what's already in it, so new cards are placed the same way
            have = [proper.get(m, m) for m in members.get(j["key"], []) if m in placed]
            line += f"\n  (already in it: {'; '.join(have) or 'none'})"
        jobs_txt.append(line)
    p = plan.get("plan") or {}
    prompt = SORT_PROMPT.format(
        cmdrs="\n".join(_card_text(c, None) for c in cmdr_cards),
        plan=f"{p.get('name', '')} - {p.get('win', '')} Engine: {plan.get('engine', '')}",
        basics="\n".join(f"- {k}: {v}" for k, v in SORT_BASIC.items()),
        jobs="\n".join(jobs_txt) or "(none)", n=len(todo),
        new_jobs_rule=NEW_JOBS_FULL if full else NEW_JOBS_INC,
        cards="\n".join(f"- {_card_text(cards[n], None)}\n  GUESS: {', '.join(guess.get(n) or []) or 'no job'}"
                        for n in todo))
    try:
        got, cost = _ask_sort(prompt)
    except Exception as e:  # noqa: BLE001 - the sort is a refinement; never lose the plan over it
        log(f"deck plan: card sort failed ({str(e)[:120]})")
        return plan, 0.0
    jobs = list(plan.get("jobs") or [])
    known = {j["key"] for j in jobs}
    eng = int(p.get("engine_turn") or 5)
    if full:
        for nj in (got.get("new_jobs") or [])[:3]:
            k = re.sub(r"[^a-z0-9_]+", "_", str(nj.get("key") or "").lower()).strip("_")
            if k and k not in known and k not in SORT_BASIC and not _util_key(k):
                jobs.append({"key": k, "description": str(nj.get("description") or ""), "kind": "skill",
                             "needed_by": eng, "match": [], "also": [], "except": [], "added": "sort"})
                known.add(k)
    valid = known | set(SORT_BASIC) | {j["key"] for j in plan_jobs}  # the code's fodder job too
    moved, n_sorted = [], 0
    todo_set = set(todo)
    for e in got.get("cards") or []:
        n = str(e.get("name") or "").lower()
        if n not in todo_set:
            continue
        ks = list(dict.fromkeys(k for k in e.get("jobs") or [] if k in valid))
        placed[n] = ks
        n_sorted += 1
        if set(ks) != set(guess.get(n) or []):
            moved.append(f"{proper[n]}: {', '.join(guess.get(n) or []) or '-'} -> {', '.join(ks) or '-'}")
    for n in todo_set - set(placed):  # a card the answer skipped keeps its guess (and isn't re-sent each time)
        placed[n] = [k for k in guess.get(n) or [] if k in valid]
    added = [j["key"] for j in jobs if j.get("added") == "sort" and j["key"] not in {x["key"] for x in plan.get("jobs") or []}]
    log(f"deck plan: sorted {n_sorted}/{len(todo)} cards, {len(moved)} moved"
        + (f", new jobs {', '.join(added)}" if added else ""))
    note = (f"Sorted {n_sorted} card{'s' if n_sorted != 1 else ''} ({'whole list' if full else 'added since the plan'})"
            + (f"; new jobs: {', '.join(added)}" if added else "") + ".\n"
            + ("\n".join(moved) if moved else "No card moved from the tag-based guess."))
    reasoning = (got.get("_reasoning") or "").strip()
    prev = plan.get("check_reasoning") or ""
    entry = note + (f"\n\n{reasoning}" if reasoning else "")
    return {**plan, "jobs": jobs, "placed": placed, "checked": time.strftime("%Y-%m-%d %H:%M"),
            "check_reasoning": (entry if full or not prev else f"{prev}\n\n---\n{entry}")[-20000:]}, cost


def _card_text(c, facts):
    faces = c.get("card_faces") or [c]
    tl = c.get("type_line") or " // ".join(f.get("type_line", "") for f in faces)
    text = " // ".join(f.get("oracle_text", "") for f in faces).strip()
    stats = " // ".join(f"{f['power']}/{f['toughness']}" if f.get("power") is not None else f"loyalty {f['loyalty']}"
                        for f in faces if f.get("power") is not None or f.get("loyalty") is not None)
    base = f"{c['name']} {c.get('mana_cost') or ''} - {tl}{f' ({stats})' if stats else ''}: {text}"
    return base if facts is None else f"{base}\n  FACTS: {cf.short(facts) or 'none'}"


def _utility(c, facts):
    """The utility buckets (ramp / card_flow / interaction) a card fills - never for a pure land."""
    if is_pure_land(c):
        return set()
    return dt.utility_of(c["name"], (facts or {}).get(c["name"].lower()), c)


_UTIL_LABEL = {k: label.lower() for k, label, _ in dt.UTILITY}


def _util_txt(c, facts):
    u = _utility(c, facts)
    return f"\n  UTILITY: {', '.join(_UTIL_LABEL[k] for k in dt.UTILITY_KEYS if k in u)}" if u else ""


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
            if cf.has(f, m["tag"], m.get("scope"), m.get("speeds") or None,
                      True if m.get("repeatable_only") else None, m.get("free_only")):
                out.add(n)
                break
    out |= {a.lower() for a in job.get("also", []) if a.lower() in names}
    out -= {e.lower() for e in job.get("except", [])}
    # LANDS trump every other category: a land is a land, never ramp, a tutor or a cut lead. Land-based
    # plays (a fog land, a creature-land finisher) are named in LINES. `lands` holds pure lands only:
    # an MDFC is primarily a land but its spell side also counts toward its job.
    return out - set(lands)


def _types(c):
    return (c.get("type_line") or " // ".join(f.get("type_line", "") for f in c.get("card_faces") or [])).split("//")[0]


def is_land_card(c):
    """A land for the deck's purposes: the front face is a land (not a land creature), or it's a modal
    double-faced card with a land face (Agadeem's Awakening). A transform card that BECOMES a land
    (Growing Rites of Itlimoc) is not - you cast its front."""
    faces = c.get("card_faces") or []
    front = (faces[0].get("type_line") if faces else None) or (c.get("type_line") or "").split("//")[0]
    if "Land" in front and "Creature" not in front:
        return True
    return c.get("layout") == "modal_dfc" and any("Land" in (f.get("type_line") or "") for f in faces)


def is_pure_land(c):
    """A land with no spell side: kept out of every job. An MDFC is a land FIRST (grouped and protected as
    one) but its spell side still does a job, so it also counts there."""
    return is_land_card(c) and c.get("layout") != "modal_dfc"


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


# The utility jobs (ramp, card_flow, interaction) are made by the code, not the plan. A plan job under a
# utility name - or an older plan's core job (spot_interaction, protection...) - is dropped, and a line
# that needs one needs the utility job instead.
_UTIL_ALIASES = {
    "ramp": "ramp", "mana_ramp": "ramp", "mana": "ramp", "acceleration": "ramp",
    "card_flow": "card_flow", "card_draw": "card_flow", "draw": "card_flow", "card_advantage": "card_flow",
    "interaction": "interaction", "spot_interaction": "interaction", "removal": "interaction",
    "spot_removal": "interaction", "targeted_removal": "interaction", "target_interaction": "interaction",
    "mass_interaction": "interaction", "board_wipe": "interaction", "board_wipes": "interaction",
    "wipes": "interaction", "mass_removal": "interaction", "sweepers": "interaction",
    "protection": "interaction",
}
CORE_JOBS = dt.UTILITY_KEYS + ["tutors", "recursion"]  # the keys the deck editor's basic jobs map to


def _util_key(k):
    base = re.sub(r"_(instant|sorcery|cheap|repeatable|free|creature|artifact|any)$", "", k)
    return _UTIL_ALIASES.get(k) or _UTIL_ALIASES.get(base)


def core_keys(plan):
    """The plan's own jobs without any utility job (the code makes those), and its lines pointing at the
    utility jobs for any ramp / draw / interaction need."""
    jobs = [j for j in plan.get("jobs") or [] if not _util_key(j["key"])]
    lines = [{**ln, "needs": [{**n, "name": _util_key(n["name"]) or n["name"]} if n.get("kind") == "job" else n
                              for n in ln.get("needs") or []]} for ln in plan.get("lines") or []]
    return {**plan, "jobs": jobs, "lines": lines}


def _utility_jobs(nonbasic, facts, placed=None):
    """Ramp, card draw and interaction as jobs, membership from Scryfall's tags (dt.utility_of), with the
    interaction job's wipes and protection named apart - or, for a card the sort placed, from its sort.
    Targets are filled in by compute()."""
    placed = placed or {}
    mem = {k: [] for k in dt.UTILITY_KEYS}
    parts = {"wipes": [], "protection": []}
    try:
        from brewbot.analysis import role_index
    except Exception:  # noqa: BLE001
        role_index = None
    for c in nonbasic:
        sorted_as = placed.get(c["name"].lower())
        if sorted_as is not None and not is_pure_land(c):
            u = {_SORT_TO_UTILITY[k] for k in sorted_as if k in _SORT_TO_UTILITY}
            for k in u:
                mem[k].append(c["name"])
            parts["wipes"] += [c["name"]] if "wipe" in sorted_as else []
            parts["protection"] += [c["name"]] if "protection" in sorted_as else []
            continue
        u = _utility(c, facts)
        for k in u:
            mem[k].append(c["name"])
        if "interaction" in u and role_index:
            roles = role_index.roles_for(c["name"])
            if "Mass Interaction" in roles:
                parts["wipes"].append(c["name"])
            if "Protection" in roles:
                parts["protection"].append(c["name"])
    return [{"key": k, "description": desc, "kind": "utility", "utility": True, "match": [], "also": mem[k],
             "except": [], "target": 0, **({"parts": parts} if k == "interaction" else {})}
            for k, _, desc in dt.UTILITY]


def _mv(c):
    return float((c or {}).get("cmc") or 0)


def _median(xs, default):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else default


def compute(plan, cmdr_cards, deck_cards, facts):
    """Coverage, odds and per-card evidence for the current list under a plan. deck_cards may repeat a
    card once per copy (basic lands): copies count toward needs and odds."""
    names = [c["name"].lower() for c in deck_cards]
    by_name = {c["name"].lower(): c for c in deck_cards + cmdr_cards}
    cmdr = {c["name"].lower() for c in cmdr_cards}
    nameset = set(names)
    nonbasic = list({c["name"].lower(): c for c in deck_cards if c["name"].lower() not in BASICS}.values())
    placed = plan.get("placed") or {}
    job_list = _utility_jobs(nonbasic, facts, placed) + _with_fodder_job(list(plan["jobs"]), facts, deck_cards)
    jobs = {j["key"]: j for j in job_list}
    lands = {n for n in nameset if is_pure_land(by_name[n])}  # MDFCs double-count: land + their spell's job
    members = {k: _members(j, facts, nameset, lands) for k, j in jobs.items()}
    # a card the sort placed sits in exactly the plan jobs it named (utility jobs took theirs above)
    sorted_here = {n for n in nameset if n in placed and n not in lands}
    for k, j in jobs.items():
        if not j.get("utility"):
            members[k] = (members[k] - sorted_here) | {n for n in sorted_here if k in placed[n]}
    # A plan job that only lands fill (fetchlands to replay for landfall) breaks "lands are their own
    # category" - but a line may still need it. Keep it as a LAND ROUTE: its lands are counted for the
    # line's odds, it has no target (never THIN) and its lands stay lands (never cut leads).
    for k, j in list(jobs.items()):
        if not j.get("utility") and not members[k]:
            raw = _members(j, facts, nameset)
            if raw:
                members[k] = raw
                jobs[k] = {**j, "kind": "land_route", "target": 0,
                           "description": "LAND ROUTE (lands, counted for the lines that need them): "
                                          + j.get("description", "")}
    job_list = [jobs[j["key"]] for j in job_list]
    cmd_jobs = {k for k, j in jobs.items() if not j.get("utility") and _members(j, facts, cmdr)}
    counts = {k: len(v) for k, v in members.items()}
    eng = max(1, int(plan["plan"].get("engine_turn") or 5))
    win = max(eng, int(plan["plan"].get("win_turn") or eng + 2))
    seen_floor, seen_win = 7 + eng, _seen_by(win, counts.get("card_flow", 0))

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

    tg = _targets(plan, cmdr_cards, deck_cards, by_name, members, counts, p_need, win)
    # a skill the PRIMARY winning line needs is core; the rest support backup lines or improve the plan
    primary_needs = {nd["name"] for nd in ((plan.get("lines") or [{}])[0].get("needs") or []) if nd.get("kind") == "job"}
    n_draw = counts.get("card_flow", 0)
    for k, j in list(jobs.items()):
        if j.get("utility"):
            t = tg[k]["target"]
        elif j.get("needed_by") and j.get("kind", "skill") == "skill":
            core = k in primary_needs
            j = {**j, "importance": "core" if core else "support"}
            t = dt.skill_target(j["needed_by"], _seen_by(j["needed_by"], n_draw), core, _seen_by(win, n_draw))
        elif j.get("kind") in ("piece", "land_route"):
            t = 0
        else:
            t = j.get("target") or 0
        jobs[k] = {**j, "target": t}
    job_list = [jobs[j["key"]] for j in job_list]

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
        surplus = bool(my_jobs) and all(_over(jobs[k], counts[k]) for k in my_jobs)
        competes = []
        if my_jobs:
            k = min(my_jobs, key=lambda x: counts[x])
            competes = sorted(m for m in members[k] if m != n)[:5]
        cards.append({"name": c["name"], "mv": c.get("cmc", 0), "is_land": is_land_card(c),
                      "summary": f.get("summary", ""), "facts": cf.short(f), "jobs": my_jobs,
                      "lines": in_lines, "thin_jobs": thin_jobs, "sole_jobs": sole, "surplus": surplus,
                      "needs": need_txt, "p_works": round(p, 2), "competes_with": competes,
                      "needs_unclear": unclear, "cmdr_synergy": list(dict.fromkeys(synergy))})
    # BDD: engine pieces (cards that need other cards before they do anything) have a low floor - a few
    # are fine, a deck full of them does nothing when it draws the wrong half
    tg["low_floor"] = [c["name"] for c in cards if not c["is_land"] and c["needs"] and not c["cmdr_synergy"]
                       and c["p_works"] < 0.6 and c["mv"] >= 3]
    return {"counts": counts, "members": {k: sorted(v) for k, v in members.items()}, "cmd_jobs": sorted(cmd_jobs),
            "lines": lines, "seen": [seen_floor, seen_win], "cards": cards, "jobs": job_list, "targets": tg}


def _over(job, count):
    """Over-covered: well past a real target. A line piece or land route has no target, and a SUPPORT
    skill's target is "a few is enough", not a cap - none of those is ever over (or a cut lead for it)."""
    t = job.get("target") or 0
    return bool(t) and job.get("importance") != "support" and count > 1.5 * t


DRAW_YIELD = 2.5  # extra cards an average draw spell / engine gives by the win turn
INTERACTION_BASE = {1: 8, 2: 10, 3: 11, 4: 12, 5: 12}


def _seen_by(turn, n_draw):
    """Cards seen by `turn` (on the play, plus the opening seven) with n_draw card-draw sources in 99: each
    one drawn by then adds about DRAW_YIELD cards."""
    base = 7 + turn
    return base + round(n_draw * base / 99 * DRAW_YIELD)


def _targets(plan, cmdr_cards, deck_cards, by_name, members, counts, p_need, win):
    """The utility targets, calculated: mana threshold -> lands + ramp (simulated), the primary line's odds
    -> card draw, the stance -> interaction; plus BDD's total mana test."""
    bracket = plan.get("bracket")
    p = plan["plan"]
    cmdr_low = {c["name"].lower() for c in cmdr_cards}
    # mana threshold: the plan's threshold cards (the commander when the plan runs through it)
    flips = [by_name[n.lower()] for n in p.get("threshold_cards") or [] if str(n).lower() in by_name]
    cmdr_mv = max((_mv(c) for c in cmdr_cards), default=4.0)
    threshold = max(1, min(8, round(max(_mv(c) for c in flips) if flips else cmdr_mv)))
    flip_names = [c["name"] for c in flips] or [c["name"] for c in cmdr_cards]
    ramp_mvs = [_mv(by_name.get(n)) for n in members.get("ramp", ())]
    ramp_cost = max(1, min(3, round(_median(ramp_mvs, 2.0))))
    lands_now = sum(1 for c in deck_cards if is_land_card(c))
    mana = dt.mana_report(threshold, bracket, lands_now, counts.get("ramp", 0), ramp_cost)

    # card draw: Lily trades draw against ramp (a cheap threshold wants more draw); then enough to put the
    # primary winning line together by the win turn LINE_GOAL of the time
    lines = plan.get("lines") or []
    primary = lines[0] if lines else None

    def line_p(n_draw):
        out = 1.0
        for nd in primary["needs"]:
            out *= p_need(nd, _seen_by(win, n_draw))
        return out
    floor = max(8, min(16, 22 - mana["ramp"]))
    draw_t, reach = floor, None
    if primary:
        reach = next((n for n in range(floor, 19) if line_p(n) >= dt.LINE_GOAL), None)
        draw_t = reach or floor
    draw = {"target": draw_t, "now": counts.get("card_flow", 0), "floor": floor,
            "line": primary["name"] if primary else None, "line_reachable": reach is not None,
            "p_now": round(line_p(counts.get("card_flow", 0)), 2) if primary else None,
            "p_target": round(line_p(draw_t), 2) if primary else None}

    # interaction: the bracket's baseline, moved by BDD's stance - "am I the problem, or stopping it?"
    stance = p.get("stance") or "balanced"
    inter_t = INTERACTION_BASE.get(bracket or 3, 11) + (2 if stance == "controller" else 0)
    want = {"threat": (1, 3), "balanced": (2, 2), "controller": (3, 1)}[stance if stance in ("threat", "controller") else "balanced"]
    inter = {"target": inter_t, "now": counts.get("interaction", 0), "stance": stance,
             "stance_why": p.get("stance_why") or "", "wipes_want": want[0], "protection_want": want[1]}

    # BDD's total mana test: the win's cards plus the ramp, draw and removal cast on the way, against
    # what a game at this bracket gives you
    win_cost, counted = 0.0, set()
    for c in cmdr_cards:
        if c["name"] in flip_names or (plan.get("role") or {}).get("role") in ("engine", "amplifier"):
            win_cost += _mv(c)
            counted.add(c["name"].lower())
    for nd in (primary or {}).get("needs") or []:
        if nd["kind"] == "card":
            n = nd["name"].lower()
            if n not in counted and n in by_name:
                win_cost += _mv(by_name[n])
                counted.add(n)
        else:
            mvs = [_mv(by_name.get(m)) for m in members.get(nd["name"], ()) if m not in cmdr_low]
            win_cost += max(1, nd.get("count") or 1) * _median(mvs, 3.0)
    med = {k: _median([_mv(by_name.get(m)) for m in members.get(k, ())], 2.0) for k in dt.UTILITY_KEYS}
    along = med["ramp"] + 2 * med["card_flow"] + 2 * med["interaction"]
    budget = dt.MANA_BUDGET.get(bracket or 3, 35)
    return {"threshold": threshold, "threshold_cards": flip_names, "bracket": bracket or 3,
            "lands": {"target": mana["lands"], "now": lands_now},
            "ramp": {"target": mana["ramp"], "now": counts.get("ramp", 0), "cost": ramp_cost},
            "mana": mana, "card_flow": draw, "interaction": inter,
            "mana_test": {"win": round(win_cost), "along": round(along), "total": round(win_cost + along),
                          "budget": budget}}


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
    by_key = {j["key"]: j for j in a["jobs"]}
    cards = []
    for c in a.get("cards") or []:
        n = c["name"].lower()
        mine = sorted(ov[n] if n in ov else (k for k in keys if n in {m.lower() for m in members[k]}))
        competes = sorted(m for m in members[min(mine, key=lambda x: counts[x])] if m.lower() != n)[:5] if mine else []
        cards.append({**c, "jobs": mine, "thin_jobs": [k for k in mine if counts[k] < 0.6 * target[k]],
                      "sole_jobs": [k for k in mine if counts[k] <= 2],
                      "surplus": bool(mine) and all(_over(by_key[k], counts[k]) for k in mine),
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
        deck_txt = "\n".join(f"- {_card_text(c, facts.get(c['name'].lower()))}{_util_txt(c, facts)}" for c in nonbasic)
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
        got, plan_cost, reasoning = _ask(prompt)
        plan = {**got, "reasoning": reasoning, "v": PLAN_VERSION, "commanders": cmdr_names, "bracket": bracket, "theme": theme or "", "deck": uniq,
                "n_cards": len(names), "made": time.strftime("%Y-%m-%d %H:%M")}
        DIR.mkdir(parents=True, exist_ok=True)
        (DIR / f"{_ckey(cmdr_names, bracket)}-{_hash(uniq, theme)}.json").write_text(
            json.dumps(plan, indent=1), encoding="utf-8")
        reused, note = False, f"new plan ({why})"
    else:
        reused, note = sim < 1.0, f"plan reused from {plan.get('made', '?')}: {why}"
        log(f"deck plan: {note}")
    if use_model and set(_sortable(cmdr_cards, deck_cards)) - set(plan.get("placed") or {}):
        # sort the cards no sort has placed yet: the whole list for a new plan, the adds for a reused one
        before = plan.get("placed")
        plan, sort_cost = sort_cards(plan, cmdr_cards, deck_cards, facts, log)
        plan_cost += sort_cost
        if plan.get("placed") != before:
            (DIR / f"{_ckey(plan['commanders'], plan['bracket'])}-{_hash(plan['deck'], plan.get('theme'))}.json").write_text(
                json.dumps(plan, indent=1), encoding="utf-8")
            note += " - cards sorted"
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
            "targets": out["targets"], "path": plan.get("path") or [], "plan_reused": reused,
            "plan_id": plan.get("made") or "",
            "reasoning": plan.get("reasoning") or "", "check_reasoning": plan.get("check_reasoning") or "",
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


def _target_lines(a, tg):
    """The TARGETS block: each utility target with the reason it is that number, from the current counts
    (the player's job overrides included)."""
    cnt = {j["key"]: j.get("count", 0) for j in a.get("jobs") or []}
    jb = {j["key"]: j for j in a.get("jobs") or []}
    m, L, R = tg["mana"], tg["lands"], tg["ramp"]
    ramp_now = cnt.get("ramp", R["now"])
    p_now = dt.mana_odds(max(0, min(60, L["now"])), max(0, min(40, ramp_now)), R["cost"], m["threshold"], m["turn"])
    out = [f"TARGETS (calculated for this commander and plan - Rebel Lily's structure, numbers solved for this deck): "
           f"mana threshold {tg['threshold']} ({', '.join(tg['threshold_cards'])}), wanted by turn {m['turn']}."]
    out.append(f"- lands {L['now']}/{L['target']} and ramp {ramp_now}/{R['target']} (typical ramp costs {R['cost']}): "
               f"{L['target']} + {R['target']} reach {tg['threshold']} mana on turn {m['turn']} in {m['p']:.0%} of "
               f"games (simulated); this list as it stands: {p_now:.0%}, with a 2+ land opener {m['keep_now']:.0%}. "
               "Lands and ramp trade against each other - judge them together, and cheaper ramp counts for more.")
    d = tg["card_flow"]
    dn = cnt.get("card_flow", d["now"])
    if d.get("line"):
        why = (f"enough to put the primary line ({d['line']}) together by the win turn {d['p_target']:.0%} of the "
               f"time (now {d['p_now']:.0%})" if d["line_reachable"] else
               f"draw alone won't put the primary line ({d['line']}) together most games - it needs more copies or "
               "tutors, not more draw")
    else:
        why = "the floor for this threshold"
    out.append(f"- card draw {dn}/{d['target']}: {why}; never below {d['floor']} here (a cheaper threshold leaves "
               "room for more draw).")
    i = tg["interaction"]
    parts = (jb.get("interaction") or {}).get("parts") or {}
    out.append(f"- interaction {cnt.get('interaction', i['now'])}/{i['target']} (removal, counters, wipes, protection) - "
               f"stance: {i['stance']}{' - ' + i['stance_why'].rstrip('. ') if i.get('stance_why') else ''}. Wants ~{i['wipes_want']}+ "
               f"wipes (has {len(parts.get('wipes') or [])}) and ~{i['protection_want']}+ protection (has "
               f"{len(parts.get('protection') or [])}).")
    mt = tg["mana_test"]
    verdict = "fits" if mt["total"] <= mt["budget"] else "OVER - the win costs more than a game at this bracket gives"
    out.append(f"- total mana test (BDD): the primary win's cards ~{mt['win']} + ramp, draw and removal on the way "
               f"~{mt['along']} = ~{mt['total']} against a bracket {tg['bracket']} game's ~{mt['budget']}: {verdict}.")
    lf = tg.get("low_floor") or []
    if len(lf) > 6:
        out.append(f"- LOW FLOOR: {len(lf)} engine pieces that do little until other cards show up ({', '.join(lf[:8])}"
                   f"{'...' if len(lf) > 8 else ''}) - a few are fine; prefer cards with an immediate effect.")
    return out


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
    br = a.get("bracket") or brackets.DEFAULT_BRACKET
    mode = {"wins": "threatens to win in the window", "pressure": "strong pressure by the window, closes soon after",
            "stop": "stops the others' wins, wins later", "drag": "control - drags the game past the window",
            "behind": "BEHIND - as built it can't win, stop a win or put real pressure on the table in the window; "
                      "closing that gap comes before any other upgrade",
            "fast": "FAST - it usually wins before the window, which plays above this bracket; don't make it faster"
            }.get(p.get("pace_mode") or "")
    out.append(f"PACE (bracket {br}: {brackets.pace_text(br)}{'. This deck: ' + mode if mode else ''})"
               + (f": {p['pace']}" if p.get("pace") else ".") + " Weigh every add and cut by what it does for this.")
    if a.get("path"):
        out.append("Path (worked back from the win): " + " <- ".join(a["path"][:5]))
    tg = a.get("targets")
    if tg:
        out += _target_lines(a, tg)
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
    out.append("COVERAGE - the jobs this plan depends on (count in this list / target: members). ramp, card_flow "
               "and interaction are counted from Scryfall's tags with calculated targets (see TARGETS); the gameplan "
               "skills from each card's text-derived facts. A CORE skill (the primary win needs it) is sized to see one "
               "by the turn the path needs it; a SUPPORT skill (backup lines, upgrades) wants only a few - see one by "
               "the win turn about half the time. Both count the deck's card draw. A 'piece' job has no target - its "
               "odds are in the lines:")
    cmd = set(a.get("cmd_jobs") or [])
    for j in a["jobs"]:
        t = j.get("target") or 0
        flag = " THIN" if t and j["count"] < 0.6 * t else (" OVER" if _over(j, j["count"]) else "")
        cz = " (+ the command zone)" if j["key"] in cmd else ""
        m = j["members"]
        imp = f" [{j['importance']}]" if j.get("importance") else ""
        out.append(f"- {j['key']}{imp} {j['count']}/{t}{flag}{cz} ({_short(j['description'], 110)}): "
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
    lands = [c for c in a["cards"] if c["is_land"]]
    if lands:
        mdfc = [c["name"] for c in lands if " // " in c["name"]]
        out.append(f"LANDS ({len(lands)} nonbasic lands{f', incl. MDFCs: ' + ', '.join(mdfc) if mdfc else ''}): "
                   "their own category - never ramp, tutors or any other job, never cut leads (an MDFC is a land "
                   "first and never a cut lead, but its spell side also counts toward that spell's job). Leave the landbase "
                   "alone unless the player asks about lands, mana or colors; then judge it as a landbase.")
    out.append("(Facts and counts are computed, not judged: the best / usual / worst case, the comparison against "
               "competitors and the swap are yours to argue from this evidence and the card text.)")
    return out
