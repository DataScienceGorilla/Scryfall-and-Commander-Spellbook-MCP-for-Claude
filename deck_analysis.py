"""
Stored deck analysis - the card lab's thinking, saved once and read by the advisor on every turn.

The lab (card_lab.py) works out what a deck is doing (commander role, thesis, peak plan), what it
actually has (resource classes and their members), the odds of its winning lines, and a judgment of
each card against that plan (jobs, needs, best / usual / worst case, a computed expected value).
`save()` stores that as lab_cache/analysis/<commanders>-b<bracket>.json; `context_lines()` turns it
into a compact evidence block for the advisor's CURRENT DECK context, so its recommendations can
cite this deck's own facts - coverage counts, the competitors for a job, how often a card delivers -
instead of generic "good effect, fits the curve" reasoning.

The analysis is tied to the list it was computed for: when the live deck has drifted, the block says
which cards changed and that the numbers are approximate.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).parent
DIR = ROOT / "lab_cache" / "analysis"


def key_for(commanders, bracket) -> str:
    names = "-".join(sorted(n.lower() for n in commanders))
    return re.sub(r"[^a-z0-9]+", "-", names).strip("-") + f"-b{bracket or 0}"


def _short(text, n=220):
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "..."


def build(cmdr_names, bracket, deck_names, decomposition, thesis_index, plan, classes, lines, tags, counts, seen,
          scores, line_odds) -> dict:
    """Assemble the stored analysis from the lab's outputs (all plain JSON)."""
    deck = {n.lower() for n in deck_names}
    th = decomposition["theses"][thesis_index]
    role = decomposition["commander_role"]

    def members(key):
        return sorted(n for n in deck if key in tags.get(n, []))

    def competitors(name):
        """Cards in the list that do one of this card's jobs - the ones it has to beat for the slot.
        Uses its narrowest class (fewest members), where the comparison is most meaningful."""
        mine = [k for k in tags.get(name.lower(), []) if counts.get(k)]
        if not mine:
            return []
        k = min(mine, key=lambda x: counts.get(x, 99))
        return [n for n in members(k) if n != name.lower()][:5]

    cards = []
    for s in scores:
        mine = [k for k in tags.get(s["name"].lower(), []) if k in counts]
        cards.append({
            "name": s["name"], "in_deck": s["name"].lower() in deck, "verdict": s["verdict"],
            "is_land": bool(s.get("is_land")),
            "job_class": min(mine, key=lambda x: counts.get(x, 99)) if mine else None,
            "ev": s.get("ev_computed", s.get("expected_value")), "p_floor": s.get("p_floor"),
            "p_ceiling": s.get("p_ceiling"), "jobs": s.get("jobs", []),
            "needs": [f"{n['name']}{' x' + str(n['count']) if n.get('count', 1) > 1 else ''} ({n['for']})"
                      for n in s.get("needs", [])],
            "best": _short(s.get("best_case")), "usual": _short(s.get("most_common_case")),
            "worst": _short(s.get("worst_case")), "why": _short(s.get("reasoning"), 300),
            "competes_with": competitors(s["name"]),
        })
    return {
        "commanders": list(cmdr_names), "bracket": bracket, "deck": sorted(deck),
        "role": {"role": role["role"], "evidence": _short(role["evidence"], 400),
                 "covers": role.get("what_it_covers", [])[:5],
                 "swaps": [" + ".join(c["commanders"]) for c in role.get("swap_candidates", [])]},
        "engine": _short(decomposition["primitive"]["what_it_does"], 500),
        "does_not_affect": decomposition["primitive"].get("does_not_affect", [])[:6],
        "thesis": {"name": th["name"], "win": _short(th["win_condition"], 300)},
        "peak": {"summary": _short(plan["peak_summary"], 500), "engine_turn": plan["engine_online_turn"],
                 "win_turn": plan["threaten_win_turn"]},
        "lines": [{"name": ln["name"], "needs": [n["name"] for n in ln["needs"]],
                   "odds": round(line_odds.get(ln["key"], 0), 2)} for ln in lines],
        "classes": [{"key": c["key"], "description": _short(c["description"], 160), "count": counts.get(c["key"], 0),
                     "target": c.get("target_count"), "members": members(c["key"])} for c in classes],
        "cards_seen": list(seen),
        "plan_corrections": [_short(f"{i['claim']}: {i['problem']}", 200) for i in plan.get("issues", [])][:8],
        "cards": cards,
    }


def save(analysis: dict) -> Path:
    DIR.mkdir(parents=True, exist_ok=True)
    path = DIR / f"{key_for(analysis['commanders'], analysis['bracket'])}.json"
    path.write_text(json.dumps(analysis, indent=1), encoding="utf-8")
    return path


def load(commanders, bracket):
    path = DIR / f"{key_for(commanders, bracket)}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _pct(p):
    return "-" if p is None else f"{p:.0%}"


def context_lines(deck: dict, max_adds=9, max_core=6, max_cuts=8) -> list[str]:
    """The evidence block for the advisor's CURRENT DECK context, or [] when there's no analysis."""
    if not isinstance(deck, dict):
        return []
    cmdrs = deck.get("commander") or []
    a = load(cmdrs, deck.get("bracket")) if cmdrs else None
    if not a:
        return []
    basics = {"plains", "island", "swamp", "mountain", "forest", "wastes"} | {f"snow-covered {b}" for b in
                                                                          ("plains", "island", "swamp", "mountain", "forest")}
    live = ({str(c.get("name", "")).lower() for c in deck.get("cards") or []} - {n.lower() for n in cmdrs}) - basics
    stored = set(a["deck"]) - basics
    added, removed = sorted(live - stored), sorted(stored - live)
    out = ["", "# DECK ANALYSIS (precomputed by the card lab for this deck - cite it as evidence, see "
               "JUSTIFYING RECOMMENDATIONS)"]
    if added or removed:
        drift = len(added) + len(removed)
        out.append(f"(Computed for an earlier version of this list - {drift} card(s) differ since: "
                   + (f"added {', '.join(added[:12])}" if added else "")
                   + ("; " if added and removed else "")
                   + (f"removed {', '.join(removed[:12])}" if removed else "")
                   + ". Counts and odds are approximate; judge the changed cards from their text.)")
    r = a["role"]
    out.append(f"Commander role: {r['role'].replace('_', ' ')} - {r['evidence']}")
    if r.get("covers"):
        out.append("What the command zone covers: " + "; ".join(r["covers"]))
    out.append(f"Core engine: {a['engine']}")
    out.append(f"Plan: {a['thesis']['name']} - {a['thesis']['win']} Peak: engine online ~turn {a['peak']['engine_turn']}, "
               f"threatening a win ~turn {a['peak']['win_turn']}.")
    if a.get("does_not_affect"):
        out.append("Traps (what the engine does NOT affect): " + "; ".join(a["does_not_affect"]))
    if a.get("lines"):
        out.append(f"Winning lines (rough odds all pieces are drawn by the win turn, ~{a['cards_seen'][1]} cards seen - a "
                   "simple draw model that ignores digging and tutoring beyond the deck's draw count, so treat these as "
                   "'how often it comes together naturally', not exact): "
                   + "; ".join(f"{ln['name']} {_pct(ln['odds'])}" for ln in a["lines"]))
    out.append("COVERAGE - what this list actually has, by job (count / what a well-built version runs: members):")
    for c in a["classes"]:
        thin = " THIN" if c.get("target") and c["count"] < 0.6 * c["target"] else ""
        out.append(f"- {c['key']} {c['count']}/{c.get('target', '?')}{thin} ({_short(c['description'], 110)}): "
                   + (", ".join(c["members"][:8]) + (f" +{len(c['members']) - 8} more" if len(c["members"]) > 8 else "")
                      or "none"))
    if a.get("plan_corrections"):
        out.append("Plan corrections (facts checked against card text): " + " | ".join(a["plan_corrections"]))

    def row(c):
        bits = [f"{c['name']} [{c['verdict']}, EV {c['ev']}, works {_pct(c['p_floor'])}, best case {_pct(c['p_ceiling'])}]",
                f"jobs: {', '.join(c['jobs'][:4])}"]
        if c["needs"]:
            bits.append(f"needs: {'; '.join(c['needs'])}")
        if c["competes_with"]:
            bits.append(f"competes with: {', '.join(c['competes_with'])}")
        bits.append(f"best: {_short(c['best'], 130)} | usually: {_short(c['usual'], 130)} | "
                    f"worst: {_short(c['worst'], 100)} | why: {_short(c['why'], 200)}")
        return "- " + " - ".join(bits)

    in_deck = [c for c in a["cards"] if c["in_deck"] and c["name"].lower() in live]
    spells = [c for c in in_deck if not c.get("is_land")]
    lands = [c for c in in_deck if c.get("is_land")]
    adds = [c for c in a["cards"] if not c["in_deck"] and c["name"].lower() not in live]
    by_ev = lambda c: c["ev"] or 0  # noqa: E731
    out.append("STRONGEST CARDS IN THE LIST (the engine - protect these):")
    out += [row(c) for c in sorted(spells, key=by_ev, reverse=True)[:max_core]]
    out.append("WEAKEST NONLAND CARDS IN THE LIST (cut candidates - check pets, must-keeps and combo pieces of the "
               "player's stated finisher first; a low score on a combo piece means its line is rarely assembled, "
               "not that the piece is bad):")
    out += [row(c) for c in sorted(spells, key=by_ev)[:max_cuts]]
    if lands:
        out.append("LOWEST-SCORED LANDS (lands follow CUTTING LANDS in your instructions - a utility land is a spell "
                   "in a land slot; never lower the land count to make room): "
                   + "; ".join(f"{c['name']} (EV {c['ev']}: {c['why']})" for c in sorted(lands, key=by_ev)[:4]))
    out.append("BEST ADDS SCORED (not in the list - verified, in identity, bracket-legal), GROUPED BY THE JOB THEY "
               "FILL. Cards in one group compete for the same job: the deck usually wants one or two, not all - "
               "pick the best of a group and spread adds across jobs:")
    groups: dict = {}
    for c in sorted(adds, key=by_ev, reverse=True)[:max_adds * 2]:
        groups.setdefault(c.get("job_class") or "other", []).append(c)
    shown = 0
    for job, cs in sorted(groups.items(), key=lambda kv: -max(by_ev(c) for c in kv[1])):
        if shown >= max_adds:
            break
        out.append(f"  [{job}]")
        for c in cs[:3]:
            out.append("  " + row(c))
            shown += 1
    out.append("(Odds are computed from this list's own counts; 'works' = its everyday job is available by the "
               "engine turn, 'best case' = its ceiling is assembled by the win turn. EV weighs best / usual / dead "
               "by those odds.)")
    return out
