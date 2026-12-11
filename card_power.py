"""
Card power - a card's RAW power in Commander, graded once per card and shared by every deck.

Deck fit (deck_insight.py) says what a card does for THIS deck; this says how good the card is on its
own, so the advisor can tell "a weak card doing a real job" from "a strong card off-plan". The grade is a
judgment against an explicit rubric (RUBRIC), calibrated by anchor cards (ANCHORS + the player's own
overrides), never popularity: EDHREC rank and price are deliberately not inputs.

Cache: lab_cache/card_power.json, keyed like card_facts (lowercase front-face name):
  {"grade": "B", "scores": {criterion: 1-5}, "why": "...", "model": "...", "v": 1}
  An entry with "source": "player" is the player's own grade: never re-graded, and used as an anchor.
  An entry with "source": "review" was hand-corrected in a Claude Code review (old grade kept in "was"): a batch
  regrade leaves it alone too.

Seeding: power_seed.py grades the most-played Commander cards in bulk through the Message Batches API.
Cards outside the seed are graded on demand (grade_missing) by Sonnet the first time a deck holds them.
"""
import json
import re
import threading
from pathlib import Path

ROOT = Path(__file__).parent
PATH = ROOT / "lab_cache" / "card_power.json"
VERSION = 1
SEED_MODEL = "claude-opus-5-5"
LIVE_MODEL = "claude-sonnet-5-5"
GRADES = ["S", "A", "B", "C", "D"]
CRITERIA = ["self_sufficiency", "rate", "resilience", "repeatability", "impact", "reliability", "flexibility"]

# The calibration points: the player's calls first (they set the scale), then format touchstones.
ANCHORS = [
    ("Craterhoof Behemoth", "S", "wins on the spot from almost any board"),
    ("Rhystic Study", "S", "repeatable card advantage every opponent's turn for 3 mana"),
    ("Swords to Plowshares", "A", "1-mana instant answer to any creature, minimal drawback"),
    ("Cultivate", "B", "fair ramp plus a land in hand, sorcery-speed 3 mana"),
    ("Hedge Shredder", "B", "self-contained engine: mills itself and turns milled lands into ramp and landfall "
                            "with no crew needed for that half; a 5/5 for 4 that's only a creature while "
                            "attacking, so sorcery-speed creature removal and wraths miss it"),
    ("Constable of the Realm", "C", "win-more and conditional: removal only when +1/+1 counters land on it, "
                                    "5 mana, and every exile returns when it leaves - often a dead card"),
    ("Savannah Lions", "D", "a 2/1 for 1 has no impact at 40 life in four-player games"),
    ("Sol Ring", "S", "fast mana: +1 mana every turn from turn 1 is acceleration slower decks can't catch up to"),
    ("Chrome Mox", "A", "fast mana: free mana every turn for a card; the tempo is worth more than the card"),
    ("Divination", "D", "3 mana sorcery for two cards is below the format's rate"),
]

RUBRIC = """You grade Magic cards' RAW POWER in Commander (100-card singleton, four players, 40 life, games
running to turn 7-10). Raw power is how much the card does for its cost in a deck built to use it, judged
on its USUAL game, not its best case. It is not deck fit (a separate analysis judges that) and not
popularity or price - ignore how often the card is played.

Judge each card IN A DECK BUILT TO USE IT, at a typical upgraded table (bracket 3). A build-around isn't
weak because most decks can't use it - how many decks want a card is deck fit, not power. (A 2/1 for 1 is
still weak in a deck built for it.)

But a deck built around a CATEGORY of cards is not a deck built around one partner card. An engine that
pays off a broad category (lands entering tapped, landfall, tokens, spells cast) gets credit for that
category. A COMBO PIECE gets no credit for its combo: grade what it does without its specific partner
card(s) - the combo belongs to the deck analysis, which lifts a card that's part of a winning line. A
2-mana 1/3 that scries is a 2-mana 1/3 that scries, whatever it wins with alongside one other card.

Grade the text, not the reputation. Ignore how famous a card is, how cEDH (bracket 5) uses it, tournament
results, price and play rates - you have seen these cards discussed a lot, and that is exactly the bias to
set aside.

FAST MANA is the exception that keeps its reputation honestly: a source costing 0-2 that nets mana the turn
it lands (Sol Ring, Moxen, Mana Vault, Ancient Tomb) puts you turns ahead, and that tempo is something
slower decks can't catch up on - A, or S when the jump is huge (Sol Ring nets 2 every
turn, Mana Vault 3 on turn 1). Card disadvantage (a Mox) is a small
price for it. One-shot bursts that cost a card (rituals, Lotus Petal) get less.

Score every card 1-5 on each criterion, reading its exact text: the type line too (a card counts itself
when its text counts permanents of its own types), abilities that need no setup count fully, and a cost
on one ability limits only that ability.
- self_sufficiency: does it work on its own, or does it need other cards first? A card that enables its own
  payoff (mills itself AND profits from the milled cards) is self-contained.
- rate: what you get for the mana - stats, effect size, mana value vs. what the format pays for that effect.
- resilience: how hard it is to answer or to blank. Higher for things removal misses (a vehicle that's only a
  creature while attacking dodges creature removal and wraths), value already banked when it resolves,
  instant speed, indestructible/hexproof, recursion built in. Lower for a creature that does nothing the
  turn it lands and dies to everything.
- repeatability: an engine that keeps giving beats a one-shot.
- impact: how much the game changes when it works - winning or locking it (5), a big swing (4), solid value
  (3), incremental (2), negligible (1).
- reliability: how often it does something real in the usual game. Win-more cards (only good once you're
  already ahead), conditional answers (need setup, or undo themselves when the card leaves), and narrow
  conditions score low here.
- flexibility: whether it does more than one thing or has more than one mode.

Then the grade, holistically from those scores (not an average - one 5 in impact can carry a card):
S = game-warping: wins or breaks the game, or is so efficient every deck that can play it should.
A = premium: high impact at a strong rate; a reason to be in the colors.
B = solid: does its job at a fair rate, or a strong card held back by one real weakness.
C = filler: playable only with heavy support, or win-more / conditional - dead in many games.
D = below the format: the rate or impact is too low for Commander.

why: one line naming the deciding factors. Calibrate to the ANCHORS - they are the player's own calls."""

SCHEMA = {
    "type": "object",
    "properties": {"cards": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "scores": {"type": "object", "properties": {k: {"type": "integer"} for k in CRITERIA},
                       "required": CRITERIA, "additionalProperties": False},
            "grade": {"type": "string", "enum": GRADES},
            "why": {"type": "string"},
        },
        "required": ["name", "scores", "grade", "why"], "additionalProperties": False}}},
    "required": ["cards"], "additionalProperties": False,
}

_lock = threading.Lock()
_db: dict | None = None
cost = [0.0]
PRICES = {"claude-opus-5-5": (4, 20), "claude-sonnet-5-5": (2, 10)}  # $ per MTok in / out (batch: half)


def key(name: str) -> str:
    return name.split(" // ")[0].strip().lower()


def _load() -> dict:
    global _db
    if _db is None:
        try:
            _db = json.loads(PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            _db = {}
    return _db


def _save():
    PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(_load(), indent=0, ensure_ascii=False), encoding="utf-8")
    tmp.replace(PATH)


def lookup(names) -> dict:
    """{key: entry} for the names that have a grade (missing ones are left out)."""
    db = _load()
    return {key(n): db[key(n)] for n in names if key(n) in db}


def set_player_grade(name: str, grade: str, why: str = "") -> None:
    """The player's own grade: kept as-is and used as an anchor for every later grading call."""
    if grade not in GRADES:
        raise ValueError(grade)
    with _lock:
        db = _load()
        db[key(name)] = {**db.get(key(name), {}), "name": name, "grade": grade, "why": why or "the player's call",
                         "source": "player", "v": VERSION}
        _save()


def anchors_text() -> str:
    """The anchor block: the player's overrides (newest wins) plus the built-in anchors."""
    db = _load()
    rows, seen = [], set()
    for e in db.values():
        if e.get("source") == "player" and e.get("name"):
            rows.append((e["name"], e["grade"], e.get("why", "")))
    rows += list(ANCHORS)
    out = []
    for n, g, w in rows:
        if key(n) in seen:
            continue
        seen.add(key(n))
        out.append(f"- {n}: {g} - {w}")
    return "ANCHORS (graded by the player - match their scale):\n" + "\n".join(out[:40])


def card_text(c: dict) -> str:
    faces = c.get("card_faces") or [c]
    parts = []
    for f in faces:
        pt = f" [{f.get('power')}/{f.get('toughness')}]" if f.get("power") is not None else ""
        parts.append(f"{f.get('name', c.get('name'))} {f.get('mana_cost') or ''} - {f.get('type_line', '')}{pt}: "
                     + (f.get("oracle_text") or "").replace("\n", " "))
    return " // ".join(parts)


def request_params(cards: list[dict], model: str = SEED_MODEL, effort: str = "high") -> dict:
    """Messages params grading one batch of cards (also used for Message Batches requests)."""
    return {
        "model": model, "max_tokens": 32000,
        "system": [{"type": "text", "text": RUBRIC + "\n\n" + anchors_text(), "cache_control": {"type": "ephemeral"}}],
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
        "messages": [{"role": "user", "content": "Grade each card:\n" + "\n".join(f"- {card_text(c)}" for c in cards)}],
    }


def store(cards: list[dict], got: dict, model: str) -> int:
    """Save graded entries for the cards asked about (matched by name). Returns how many were stored."""
    by_key = {key(c["name"]): c["name"] for c in cards}
    n = 0
    with _lock:
        db = _load()
        for g in got.get("cards") or []:
            k = key(str(g.get("name", "")))
            if k not in by_key or db.get(k, {}).get("source") in ("player", "review") or g.get("grade") not in GRADES:
                continue
            db[k] = {"name": by_key[k], "grade": g["grade"], "scores": g.get("scores") or {},
                     "why": str(g.get("why", ""))[:300], "model": model, "v": VERSION}
            n += 1
        _save()
    return n


def grade_now(cards: list[dict], model: str = LIVE_MODEL, batch: int = 20, log=print) -> int:
    """Grade cards right away (no batch discount) - for cards a deck holds that the seed didn't cover."""
    import anthropic
    client = anthropic.Anthropic(timeout=600, max_retries=2)
    done = 0
    for i in range(0, len(cards), batch):
        chunk = cards[i:i + batch]
        p = request_params(chunk, model, effort="low" if model == LIVE_MODEL else "high")
        # this SDK version doesn't type these two params yet: send them in the body
        extra = {"thinking": p.pop("thinking"), "output_config": p.pop("output_config")}
        try:
            with client.messages.stream(**p, extra_body=extra) as s:
                msg = s.get_final_message()
        except Exception as e:  # noqa: BLE001 - grading is a refinement; the deck still works without it
            log(f"card power: grading failed ({str(e)[:120]})")
            continue
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        pin, pout = PRICES.get(model, PRICES[LIVE_MODEL])
        cost[0] += (msg.usage.input_tokens * pin + msg.usage.output_tokens * pout) / 1e6
        try:
            done += store(chunk, json.loads(text), model)
        except json.JSONDecodeError:
            log("card power: unparseable grading reply")
    return done


def grade_missing(cards: list[dict], log=print) -> int:
    """Grade the nonland, non-basic cards that have no grade yet."""
    db = _load()
    todo = [c for c in {key(c["name"]): c for c in cards}.values()
            if key(c["name"]) not in db and "Basic" not in (c.get("type_line") or "")]
    return grade_now(todo, log=log) if todo else 0


def label(e: dict | None) -> str:
    """'B' / 'B (your grade)' for context lines; '' when ungraded."""
    if not e:
        return ""
    return e["grade"] + (" (your grade)" if e.get("source") == "player" else "")


def here_grade(raw: str, c: dict) -> str:
    """The grade IN THIS DECK: the raw grade moved one step by what the deck analysis counted - up for a
    piece of a winning line, a commander synergy, one of <=2 cards doing a job, or a card doing 3+ jobs;
    down for a card doing no counted job or only over-covered ones."""
    i = GRADES.index(raw)
    up = bool(c.get("lines") or c.get("cmdr_synergy") or c.get("sole_jobs") or len(c.get("jobs") or []) >= 3)
    down = (not c.get("jobs") and not c.get("lines")) or (c.get("surplus") and not c.get("sole_jobs"))
    return GRADES[max(0, min(len(GRADES) - 1, i - int(up) + int(down and not up)))]


_NAME_RES = [re.compile(r"^##\s+(.+?)(?:\s+\{|\s*$)", re.M), re.compile(r"\*\*([^*\n]{2,60})\*\*")]


def tool_note(result: str, limit: int = 15) -> str:
    """A POWER line for the graded cards a tool result shows (card lookups, searches, suggestions)."""
    db = _load()
    seen, rows = set(), []
    for rx in _NAME_RES:
        for m in rx.finditer(result or ""):
            k = key(m.group(1))
            if k in db and k not in seen:
                seen.add(k)
                e = db[k]
                rows.append(f"{e.get('name', m.group(1))} {label(e)} ({e.get('why', '')[:90]})")
    if not rows:
        return ""
    return ("\n\nPOWER (raw grade S-D, the card on its own in a deck built to use it - not popularity; judge fit "
            "separately): " + "; ".join(rows[:limit]))
