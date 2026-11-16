"""
Card facts - what a card DOES, judged once per card and shared by every deck.

The card lab's expensive part was judging every card from scratch in every deck. Most of that is a
property of the card, not the deck: Krark-Clan Ironworks is a free, instant-speed, repeatable outlet
that only takes artifacts, in any deck that runs it. So the facts live here, in a fixed vocabulary
(TAGS) with the attributes that decide whether a card can do a job (speed, cost, what it takes,
repeatable), plus what the card needs from the rest of the deck to work. A deck's own analysis
(deck_insight.py) then defines its jobs as filters over these facts and counts them in code.

Cache: lab_cache/card_facts.json, keyed by card name (lowercase, front face). A card is judged once,
by Sonnet at low effort, in batches; every later deck reads it for free. Plain JSON - review or edit it.
"""
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent
PATH = ROOT / "lab_cache" / "card_facts.json"
MODEL = "claude-sonnet-5-5"
PRICES = {"claude-opus-5-5": (4, 20), "claude-sonnet-5-5": (2, 10), "claude-haiku-5-5": (0.10, 0.50)}
VERSION = 3  # 2: needs name enablers, not payoffs / lands / plain creatures (older entries are not re-judged)
# 3: goad, attack_damage, drain_engine - older entries are topped up with just these tags (see _top_up)

# The closed vocabulary. Each card gets every tag that describes something it does (most get 1-4).
TAGS = {
    # mana
    "ramp_land": "puts extra lands onto the battlefield or grants extra land drops",
    "mana_rock": "artifact that taps for mana",
    "mana_dork": "creature that taps for mana",
    "ritual": "one-shot burst of mana (rituals, sacrifice-for-mana, Lotus Petal)",
    "treasure_maker": "creates Treasure (or other mana tokens)",
    "cost_reducer": "makes your spells or abilities cheaper",
    "fixing": "produces or finds more than one color of mana",
    # cards
    "draw_burst": "draws or grants access to several cards once",
    "draw_engine": "repeatable card draw or card access (draw, impulse from the top, play from exile)",
    "card_selection": "scry, surveil, loot, look-at-top-X - quality, not quantity",
    "tutor": "searches the library for a nonland card (scope = what it can find)",
    # interaction
    "removal": "removes a single permanent or creature (scope = what it can hit)",
    "counterspell": "counters a spell or ability",
    "board_wipe": "removes many permanents at once (scope = what it hits)",
    "graveyard_hate": "exiles graveyards or stops graveyard use",
    "stax": "taxes, restricts or slows opponents",
    "goad": "goads creatures or forces opponents' creatures to attack (goad, 'attacks each combat if able', forced combat)",
    "fog": "prevents combat damage",
    "protection": "grants hexproof / indestructible / phasing / shroud / protection, or regenerates",
    # graveyard
    "recursion": "returns cards from graveyard to hand or library, or lets you cast them (scope = what)",
    "reanimation": "returns a permanent card from a graveyard to the battlefield (scope = what)",
    "self_mill": "puts cards from your library into your graveyard",
    "discard_outlet": "lets you discard cards (looting, madness enablers)",
    # sacrifice / bodies
    "sac_outlet": "lets you sacrifice permanents as a cost or effect (scope = what it takes)",
    "fodder": "a permanent you're glad to sacrifice: replaces itself, leaves value when it dies, or is cheap and recursive",
    "creature_tokens": "creates creature tokens",
    "artifact_tokens": "creates noncreature artifact tokens other than Treasure (Clues, Food, Blood, ...)",
    # payoffs
    "death_payoff": "triggers when creatures or other permanents die / are sacrificed",
    "artifact_gy_payoff": "triggers when artifacts go to the graveyard",
    "drain": "makes opponents lose life outside combat (each-opponent drain, pings)",
    "etb_payoff": "triggers when permanents enter",
    "attack_payoff": "triggers on attacking or combat damage",
    "attack_damage": "deals damage to, or drains, a player when creatures attack or deal combat damage - not attack triggers that only make tokens, draw, goad or pump",
    "drain_engine": "repeatable damage or life loss to EACH opponent that scales with what the deck does (per creature dying / entering / attacking, per spell) - not a one-off ping or a single-target pinger",
    "landfall_payoff": "triggers when lands enter",
    "cast_payoff": "triggers when you cast spells (of some kind)",
    "lifegain_payoff": "triggers on gaining life",
    "counters_payoff": "puts or rewards +1/+1 or other counters",
    "token_payoff": "rewards having or making tokens",
    "graveyard_payoff": "rewards cards in graveyards",
    # amplifiers
    "doubler": "doubles triggers, tokens, counters, damage or mana",
    "anthem": "pumps your creatures as a group",
    "extra_combat": "grants additional combat phases",
    "haste_enabler": "gives your creatures haste",
    "evasion": "makes your creatures hard to block",
    "cheat_into_play": "puts creatures or permanents onto the battlefield without casting them",
    "copy": "copies permanents or spells",
    "flicker": "exiles and returns permanents (re-using enter effects)",
    "untapper": "untaps permanents",
    # threats / wins
    "big_threat": "a body that is a real clock on its own (high power, evasive, or snowballing)",
    "finisher": "wins or nearly wins the game from a normal board (overrun, mass drain, alt-win)",
    "lifegain": "gains life",
    "card_type_matters": "cares about a card type or creature type density (artifacts, tribal, ...)",
}
ADDED = {3: ["goad", "attack_damage", "drain_engine"]}
SPEEDS = ["instant", "sorcery", "trigger", "static"]
COSTS = ["free", "mana", "tap", "life", "sacrifice", "other"]
SCOPES = ["creature", "artifact", "enchantment", "land", "planeswalker", "permanent", "nonland", "any"]


def _obj(props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


_S = {"type": "string"}
FACT = _obj({
    "tag": {"type": "string", "enum": list(TAGS)},
    "speed": {"type": "string", "enum": SPEEDS},
    "cost": {"type": "string", "enum": COSTS},
    "scope": {"type": "string", "enum": SCOPES},
    "repeatable": {"type": "boolean"},
})
NEED = _obj({"tag": {"type": "string", "enum": list(TAGS)}, "scope": {"type": "string", "enum": SCOPES},
             "count": {"type": "integer"}})
SCHEMA = _obj({"cards": {"type": "array", "items": _obj({
    "name": _S, "facts": {"type": "array", "items": FACT}, "needs": {"type": "array", "items": NEED},
    "summary": _S})}})

SYSTEM = """You classify Magic: The Gathering cards for Commander deck analysis. Read the Oracle text
exactly; rules precision matters more than reputation. Every field holds settled conclusions only."""

INSTRUCTIONS = """For each card, list the FACTS - every tag from the vocabulary that describes something it
does - with the attributes that decide whether it can do that job:
 - speed: instant = usable at instant speed / any time you have priority (instants, flash, activated
   abilities without a sorcery-speed limit); sorcery = only at sorcery speed (sorceries, "activate only
   as a sorcery", casting a creature for its enter effect); trigger = happens only when an event
   occurs (attack, enter, upkeep, death) - it can't be used on demand; static = always on.
 - cost: free = no mana and no tap (sacrificing the fodder itself doesn't count); mana; tap; life;
   sacrifice (it sacrifices something other than the thing the job is about); other.
 - scope: what it affects, takes or finds (a creature-only sac outlet is scope creature; KCI is
   artifact; Ashnod's Altar creature; Phyrexian Altar creature; Carrion Feeder creature). "any" when
   it isn't limited or the tag has no object.
 - repeatable: can it do this more than once without being re-cast?
Then NEEDS: what the card needs from the REST of the deck to do its everyday job - as tags from the same
vocabulary with a scope and how many at once (KCI needs fodder/artifact 1; Ashnod's Altar needs fodder/
creature 1; Blood Artist needs nothing to be playable but rewards fodder, so leave it empty). Most
cards need nothing. Never list the commander or a specific card. A need names what SUPPLIES the card
(the enabler), never another payoff: Aetherflux Reservoir triggers on any spell you cast, so it needs
nothing - not cast_payoff. Don't list what every deck has: lands (Utopia Sprawl needs a Forest - any
deck with Forests has one, so leave it empty), creatures in general (a card that grows or counts your
creatures needs nothing; creature_tokens is only for a card that needs TOKENS specifically), or spells.
summary: one short line on what the card does, in plain words.
Return one entry per card, with the card's exact name.

VOCABULARY:
""" + "\n".join(f"- {k}: {v}" for k, v in TAGS.items())

_lock = threading.Lock()
_cache: dict | None = None
cost = [0.0]


def _load() -> dict:
    global _cache
    if _cache is None:
        try:
            _cache = json.loads(PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            _cache = {}
    return _cache


def _save():
    PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(_cache, indent=0, sort_keys=True), encoding="utf-8")
    tmp.replace(PATH)


def key(name: str) -> str:
    return name.lower().split(" // ")[0].strip()


def _text(c: dict) -> str:
    faces = c.get("card_faces") or [c]
    tl = c.get("type_line") or " // ".join(f.get("type_line", "") for f in faces)
    text = " // ".join(f.get("oracle_text", "") for f in faces).strip()
    pt = f" [{c['power']}/{c['toughness']}]" if c.get("power") is not None else ""
    return f"{c['name']} {c.get('mana_cost') or ''} (MV {c.get('cmc', 0):g}) - {tl}{pt}: {text}"


_client = None


def _ask(prompt: str, model: str = MODEL, schema: dict | None = None) -> list:
    global _client
    import anthropic
    if _client is None:
        _client = anthropic.Anthropic(timeout=180, max_retries=2)
    extra = {"thinking": {"type": "adaptive"},
             "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": schema or SCHEMA}}}
    for attempt in range(3):
        try:
            with _client.beta.messages.stream(model=model, max_tokens=16000, system=SYSTEM,
                                         messages=[{"role": "user", "content": prompt}],
                                         extra_body=extra) as s:
                msg = s.get_final_message()
            u = msg.usage
            pin, pout = PRICES.get(model, (2, 10))
            with _lock:
                cost[0] += (u.input_tokens * pin + u.output_tokens * pout) / 1e6
            text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
            return json.loads(text)["cards"]
        except (json.JSONDecodeError, KeyError):
            continue
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))
    return []


def _clean(entry: dict) -> dict:
    facts = [f for f in entry.get("facts") or [] if f.get("tag") in TAGS]
    needs = [n for n in entry.get("needs") or [] if n.get("tag") in TAGS]
    return {"facts": facts, "needs": needs, "summary": str(entry.get("summary") or "")[:200], "v": VERSION}


def _new_tags(v) -> list[str]:
    """Tags added to the vocabulary after an entry of version v was judged."""
    return [t for ver, tags in ADDED.items() if (v or 1) < ver for t in tags]


def _top_up(cards: list[dict], batch: int = 30, workers: int = 4, log=print) -> None:
    """Judge cached cards only for the tags added since they were judged, and merge them in - cheaper
    than re-judging every card, and their other facts stay as they were."""
    cache = _load()
    todo = [c for c in cards if (e := cache.get(key(c["name"]))) and _new_tags(e.get("v"))]
    if not todo:
        return
    tags = sorted({t for c in todo for t in _new_tags(cache[key(c["name"])].get("v"))})
    fact = _obj({**FACT["properties"], "tag": {"type": "string", "enum": tags}})
    schema = _obj({"cards": {"type": "array", "items": _obj({"name": _S, "facts": {"type": "array", "items": fact}})}})
    attrs = INSTRUCTIONS.split("Then NEEDS:")[0].split("decide whether it can do that job:")[1]
    head = ("These cards were already classified; only these tags are new. For each card list the facts from "
            "THESE TAGS ONLY (most cards get none - return an empty list), with the same attributes as always:\n"
            + attrs + "\nNEW TAGS:\n" + "\n".join(f"- {t}: {TAGS[t]}" for t in tags))
    chunks = [todo[i:i + batch] for i in range(0, len(todo), batch)]
    log(f"card facts: topping up {len(todo)} card(s) with {', '.join(tags)}")

    def one(chunk):
        body = "\n".join(f"- {_text(c)}" for c in chunk)
        return chunk, _ask(head + f"\n\nCARDS ({len(chunk)}):\n{body}", schema=schema)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for chunk, res in ex.map(one, chunks):
            got = {key(r.get("name", "")): r for r in res}
            for c in chunk:
                r = got.get(key(c["name"]))
                if r is None:
                    continue  # stays at its old version; topped up next time
                with _lock:
                    e = cache[key(c["name"])]
                    new = [f for f in r.get("facts") or [] if f.get("tag") in tags]
                    e["facts"] = [f for f in e.get("facts") or [] if f.get("tag") not in tags] + new
                    e["v"] = VERSION
    with _lock:
        _save()


def cached(cards: list[dict]) -> dict:
    """{key(name): facts or None} from the cache only - never calls a model."""
    cache = _load()
    return {key(c["name"]): cache.get(key(c["name"])) for c in cards}


def get(cards: list[dict], batch: int = 20, workers: int = 4, log=print) -> dict:
    """{key(name): facts} for the given full Scryfall cards, judging only the ones not cached yet."""
    cache = _load()
    _top_up(cards, log=log)
    todo = {key(c["name"]): c for c in cards if key(c["name"]) not in cache}
    if todo:
        items = list(todo.values())
        chunks = [items[i:i + batch] for i in range(0, len(items), batch)]
        log(f"card facts: judging {len(items)} new card(s) in {len(chunks)} batch(es)")

        def one(chunk):
            body = "\n".join(f"- {_text(c)}" for c in chunk)
            return chunk, _ask(INSTRUCTIONS + f"\n\nCARDS ({len(chunk)}):\n{body}")

        for attempt in range(2):
            missing = []
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for chunk, res in ex.map(one, chunks):
                    got = {key(r.get("name", "")): r for r in res}
                    for c in chunk:
                        r = got.get(key(c["name"]))
                        if r is None:
                            missing.append(c)
                        else:
                            with _lock:
                                cache[key(c["name"])] = _clean(r)
            with _lock:
                _save()
            if not missing:
                break
            chunks = [missing[i:i + 5] for i in range(0, len(missing), 5)]
    return {key(c["name"]): cache.get(key(c["name"])) for c in cards}


def has(f: dict | None, tag: str, scope: str | None = None, speeds=None, repeatable=None, free=None,
        overlap=False) -> bool:
    """Does a card's facts include this job, with these limits? overlap=True (for a card's NEEDS) accepts
    a narrower supplier too: a need for fodder/permanent is met by artifact fodder."""
    for x in (f or {}).get("facts", []):
        if x["tag"] != tag:
            continue
        if scope and not (_scope_ok(x["scope"], scope) or (overlap and _scope_ok(scope, x["scope"]))):
            continue
        if speeds and x["speed"] not in speeds:
            continue
        if repeatable is not None and x["repeatable"] != repeatable:
            continue
        if free and x["cost"] not in ("free", "life"):
            continue
        return True
    return False


def _scope_ok(have: str, want: str) -> bool:
    """A card whose scope is broader covers the narrower ask (an 'any' outlet takes artifacts)."""
    if want in ("any", None) or have == want:
        return True
    broad = {"any": set(SCOPES), "permanent": {"creature", "artifact", "enchantment", "land", "planeswalker"},
             "nonland": {"creature", "artifact", "enchantment", "planeswalker"}}
    return want in broad.get(have, set())


def short(f: dict | None) -> str:
    """Compact text of a card's facts for a prompt: 'sac_outlet(artifact, instant, free, rep)'."""
    out = []
    for x in (f or {}).get("facts", []):
        bits = [b for b in (x["scope"] if x["scope"] != "any" else "", x["speed"],
                            x["cost"] if x["cost"] != "mana" else "", "rep" if x["repeatable"] else "") if b]
        out.append(f"{x['tag']}({', '.join(bits)})" if bits else x["tag"])
    return ", ".join(out)
