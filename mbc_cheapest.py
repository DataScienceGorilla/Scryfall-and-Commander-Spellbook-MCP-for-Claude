"""Rough expected value of a Mystery Booster Commander Edition box (24 packs), from Scryfall prices.

Usage: python mbc_cheapest.py  ->  prints per-slot averages and box EV, writes mbc_cheapest.csv

Pack layout (Wizards, "What's Inside Mystery Booster Commander Edition"):
  3 each W/U/B/R/G common/uncommon reprints, 1 reprint wildcard (any rarity), 1 reprinted rare/mythic
  commander, 1 new-to-Magic commander, 1 Future Sight frame slot, 1 playtest card.

Pricing:
  - Reprints (Scryfall files them as The List, e:plst date=2026-10-19): cheapest non-foil USD printing of the card.
  - Future Sight slot: the card's existing Future Sight printing (mostly Mystery Booster 2), non-foil or foil
    to match the slot odds; the 10 new future frames (e:mbc) fall back to the cheapest printing.
  - New commanders and acorn foils have no prices yet: NEW_COMMANDER_USD / ACORN_USD are guesses.
  - Playtest cards: average price of the 2021 playtest set (cmb2).
Every card in a pool is assumed equally likely; Wizards doesn't publish per-card odds.
"""
import csv
import json
import time
import urllib.parse
import urllib.request

API = "https://api.scryfall.com/cards/search?"
HEADERS = {"User-Agent": "mbc-ev/1.0", "Accept": "application/json"}
REPRINTS = "e:plst date=2026-10-19"
BATCH = 25  # card names per query, to keep the request count low
PACKS = 24

NEW_COMMANDER_USD = 0.50  # guess until e:mbc has prices
ACORN_USD = 1.00  # guess
COLORS = "WUBRG"

FUTURE_SIGHT = """Dust to Dust|Chaos Warp|Chromatic Lantern|Fellwar Stone|Jeweled Amulet|Mind Stone|Swiftfoot Boots|
Thought Vessel|Exotic Orchard|Path of Ancestry|Future Sight|Hoodwink|Contagion|Dakmor Sorceress|Rot Hulk|Ball Lightning|
Goblin Settler|Hunting Cheetah|Triumph of Ferocity|Hogaak, Arisen Necropolis|Hostage Taker|O-Kagachi, Vengeful Kami|
Black Vise|Proteus Staff|The Rack|Serum Powder|Tsabo's Web|Goblin Gang Leader|Velukan Dragon|Giver of Runes|
Kataki, War's Wage|Nomads en-Kor|Rest in Peace|Scalelord Reckoner|Serenity|Swords to Plowshares|Back to Basics|
Brainstorm|Chain of Vapor|Counterbalance|Counterspell|Cunning Wish|Echo of Eons|Energy Flux|Equilibrium|Flusterstorm|
Gush|Hydroblast|Mana Short|Merchant Scroll|Mindbreak Trap|Pact of Negation|Reset|Show and Tell|Standstill|Stifle|
Temporal Manipulation|Thassa's Oracle|Cabal Ritual|Dark Ritual|Death's Shadow|Demonic Consultation|Doomsday|
Eater of the Dead|Mind Twist|Pox|Rain of Daggers|Snuff Out|Zombie Master|Control of the Court|Final Fortune|
Goblin King|Goblin Recruiter|Kobolds of Kher Keep|Maddening Hex|Mana Flare|Nalathni Dragon|Pyroblast|Ruination|
Underworld Breach|Winds of Change|Ancient Stirrings|Collected Company|Crashing Footfalls|Elvish Reclaimer|Forest Bear|
Greater Good|Manabond|Mirri's Guile|Natural Order|Norwood Priestess|Oath of Druids|Seeker of Skybreak|Spike Weaver|
Tinder Wall|Aether Vial|Basalt Monolith|Engineered Explosives|Ensnaring Bridge|Goblin Charbelcher|Grafdigger's Cage|
Grinding Station|Krark-Clan Ironworks|Lightning Greaves|Lotus Petal|Meekstone|Memnite|Power Matrix|
Relic of Progenitus|Sensei's Divining Top|Sol Ring|Tormod's Crypt|Torpor Orb|Urza's Bauble|Walking Ballista|Arena|
City of Brass|Rishadan Port|Tower of the Magistrate|Foil|Urza, Lord High Artificer|Gix, Yawgmoth Praetor|
Dragon's Approach|Squee, Goblin Nabob|Multani, Yavimaya's Avatar|Titania, Protector of Argoth|Captain Sisay|
Gerrard, Weatherlight Hero|Mirri, Weatherlight Duelist|Xantcha, Sleeper Agent|Arcane Signet|Karn, Legacy Reforged|
Command Tower|Reflecting Pool"""
FUTURE_SIGHT = [n.strip() for n in FUTURE_SIGHT.split("|")]


def get(url):
    time.sleep(0.5)  # well under Scryfall's rate limit
    req = urllib.request.Request(url, headers=HEADERS)
    return json.load(urllib.request.urlopen(req))


def search(q, unique="prints"):
    url = API + urllib.parse.urlencode({"q": q, "unique": unique})
    while url:
        try:
            page = get(url)
        except urllib.error.HTTPError as e:
            if e.code == 404:  # no matches
                return
            raise
        yield from page["data"]
        url = page.get("next_page")


def by_name(names, extra):
    """Every printing of the given card names matching `extra`, a few queries at a time."""
    for i in range(0, len(names), BATCH):
        ors = " or ".join('!"%s"' % n.replace('"', "") for n in names[i:i + BATCH])
        yield from search(f"({ors}) {extra}")


def cheapest(names):
    """name -> (usd, set name) of the cheapest non-foil printing."""
    best = {}
    for c in by_name(names, "usd>0"):
        usd = c["prices"]["usd"]
        if usd and (c["name"] not in best or float(usd) < best[c["name"]][0]):
            best[c["name"]] = (float(usd), c["set_name"])
    return best


def colors(card):
    return card.get("colors", card.get("card_faces", [{}])[0].get("colors", []))


def avg(xs):
    return sum(xs) / len(xs) if xs else 0.0


# --- Reprints: sort into the color, commander and wildcard pools ---
reprints = {c["name"]: c for c in search(REPRINTS, unique="cards")}
low = cheapest(list(reprints))
pools = {k: [] for k in [*COLORS, "commander", "wildcard"]}
rows = []
for name, c in reprints.items():
    cs, rarity = colors(c), c["rarity"]
    if rarity in ("rare", "mythic") and "Legendary Creature" in c["type_line"]:
        pool = "commander"
    elif rarity in ("common", "uncommon") and len(cs) == 1:
        pool = cs[0]
    else:
        pool = "wildcard"
    usd, where = low.get(name, (None, "(no USD price)"))
    if usd is not None:
        pools[pool].append(usd)
    rows.append((usd, name, rarity, pool, where))

# --- Future Sight slot: price the card's own future-frame printing ---
fs = {}  # name -> (rarity, usd, usd_foil, set name)
for c in by_name(FUTURE_SIGHT, "frame:future -e:plst"):
    p = c["prices"]
    usd = float(p["usd"]) if p["usd"] else None
    foil = float(p["usd_foil"]) if p["usd_foil"] else None
    old = fs.get(c["name"])
    if old is None or (old[1] is None and usd is not None):  # prefer a priced print (mb2 over mbc)
        fs[c["name"]] = (c["rarity"], usd, foil, c["set_name"])
unpriced = [n for n, v in fs.items() if v[1] is None]
fallback = cheapest(unpriced)
fs_pool = {"cu": [], "rm": []}
for name, (rarity, usd, foil, where) in fs.items():
    if usd is None and name in fallback:
        usd, where = fallback[name][0], fallback[name][1] + " (fallback)"
    if usd is None:
        rows.append((None, name, rarity, "future sight", "(no USD price)"))
        continue
    foil = foil or usd
    fs_pool["cu" if rarity in ("common", "uncommon") else "rm"].append((usd, foil))
    rows.append((usd, name, rarity, "future sight", where))

fs_cu = (0.433 * avg([u for u, _ in fs_pool["cu"]]) + 0.02 * avg([f for _, f in fs_pool["cu"]]))
fs_rm = (0.52 * avg([u for u, _ in fs_pool["rm"]]) + 0.024 * avg([f for _, f in fs_pool["rm"]]))
fs_slot = fs_cu + fs_rm + 0.003 * ACORN_USD

playtest = avg([float(c["prices"]["usd"]) for c in search("e:cmb2") if c["prices"]["usd"]])

# --- Per-pack EV ---
slots = [(f"3x {k} common/uncommon", 3 * avg(pools[k]), len(pools[k])) for k in COLORS]
slots += [
    ("Reprint wildcard", avg(pools["wildcard"]), len(pools["wildcard"])),
    ("Reprinted commander", avg(pools["commander"]), len(pools["commander"])),
    ("New commander (guess)", NEW_COMMANDER_USD, 60),
    ("Future Sight slot", fs_slot, len(fs_pool["cu"]) + len(fs_pool["rm"])),
    ("Playtest card (cmb2 avg)", playtest, 121),
]
pack = sum(v for _, v, _ in slots)

print(f"{'slot':30} {'avg $':>8} {'priced cards':>13}")
for label, value, n in slots:
    print(f"{label:30} {value:8.2f} {n:13}")
print(f"{'Pack EV':30} {pack:8.2f}")
print(f"{'Box EV (24 packs)':30} {pack * PACKS:8.2f}")
print(f"\nScryfall has {len(reprints)} of the reprints so far (Wizards says 2,000+ cards in total), "
      f"{sum(1 for r in rows if r[0] is None)} cards unpriced.")

rows.sort(key=lambda r: (r[0] is None, -(r[0] or 0)))
with open("mbc_cheapest.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["usd", "name", "rarity", "pool", "priced_from"])
    w.writerows(rows)
