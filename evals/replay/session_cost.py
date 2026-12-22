"""
Session cost/quality replay: one scripted deck-tuning chat (~10 turns: a review, accepted swaps,
a manual edit, quick follow-ups and deeper questions) played against the advisor in-process,
under one ADVISOR_COST_MODE. Reports what the whole session cost (from the activity log) and a
Sonnet grade (1-5) for every reply, so cost modes can be compared on the same conversation.

    python evals/replay/session_cost.py --mode off  --deck squall
    python evals/replay/session_cost.py --mode full --deck dina --runs 2

COSTS MONEY: a session is roughly $0.5-2 of advisor turns plus ~$0.02 per graded reply.
Results go to evals/replay/results/session-<mode>-<timestamp>.json (gitignored).
"""
import argparse
import datetime
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GRADER_MODEL = "claude-sonnet-5-5"
GRADER_SYSTEM = """You grade one reply from a Magic: The Gathering Commander deckbuilding advisor, in the middle of a chat about the player's deck. You get the player's current decklist, the advisor's previous reply, the player's message, and the reply to grade.

Score 1-5:
5 = correct and complete for what was asked, uses the actual deck, right length for the question
4 = good, minor omission or a bit too long/short
3 = usable but with a real gap (misses part of the question, generic advice not tied to the deck, needlessly long)
2 = a factual error about a card, the rules or the decklist that would mislead the player, or ignores the question
1 = wrong or unhelpful

Check card claims against the CARD TEXT provided (authoritative) and the decklist as it was when the player wrote. Many cards are newer than your training (2025-2026 sets); for a card that isn't in the provided text and that you don't know, don't count claims about it as errors. A proposal card that adds something is fine if the card isn't in that decklist; a cut is fine if it is. Check other card claims against your own Magic knowledge (a card the reply says is in the deck must be in it; a recommended add must not already be in it). Reply with JSON only: {"score": n, "errors": ["each factual error, short"], "reason": "one sentence"}"""

TURNS = [
    "Give my deck a full review and propose your top upgrades.",
    "@AUTO",  # the page's message after deciding on the proposals
    "Why did you pick [[{add0}]]? What does it do for this deck?",
    "What does [[{cardA}]] actually do here? Remind me.",
    "@CUT I cut [[{cutme}]] myself. Is my land count still right for this deck?",
    "Quick question - is [[{cardB}]] on the Game Changers list?",
    "Thanks. Sum up how this deck wins in two sentences.",
    "Am I one card away from any combos? What would I add?",
    "What should I look for in an opening hand with this deck?",
    "Last thing: which card in the deck is the weakest right now, and what would you replace it with?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["off", "cache", "full"], required=True)
    ap.add_argument("--deck", default="squall")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--no-grade", action="store_true")
    args = ap.parse_args()
    os.environ["ADVISOR_COST_MODE"] = args.mode  # read when the app is imported (below)

    sys.path.insert(0, str(HERE))
    from run_eval import Http, get_analysis  # noqa: E402
    http = Http(None)  # imports the app in-process (puts the repo on sys.path)
    from brewbot.web import app as advisor_app
    assert advisor_app.COST_MODE == args.mode, advisor_app.COST_MODE
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
    import anthropic
    grader = anthropic.Anthropic(timeout=120, max_retries=3)

    ui_version = http.get_json("/version")["ui"]
    src = json.loads((HERE / "decks" / f"{args.deck}.json").read_text(encoding="utf-8"))
    text = "\n".join(f"{q} {n}" for n, q in src["cards"])
    cards0 = http.post_json("/deck/parse", {"text": text}, timeout=180)["cards"]
    base_deck = {"commander": src["commander"], "bracket": src.get("bracket"), "intake": src.get("intake") or {},
                 "cards": cards0, "build": {"done": True}, "maybe": []}
    get_analysis(http, base_deck)  # computed (or loaded) up front so it isn't billed inside a turn

    log = advisor_app.ACTIVITY_LOG
    out = {"mode": args.mode, "deck": args.deck, "when": datetime.datetime.now().isoformat(), "sessions": []}
    for run in range(args.runs):
        out["sessions"].append(run_session(http, advisor_app, grader, base_deck, ui_version, log, args))
    path = HERE / "results" / f"session-{args.mode}-{args.deck}-{datetime.datetime.now():%Y%m%d-%H%M%S}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nsaved {path}")


def _resolve(http, name):
    got = http.post_json("/deck/parse", {"text": f"1 {name}"}, timeout=60)["cards"]
    return got[0] if got else None


def run_session(http, app, grader, base_deck, ui_version, log, args):
    deck = json.loads(json.dumps(base_deck))
    sid = uuid.uuid4().hex[:7] + ":cost"  # ':' keeps it out of the saved chats; log prefix is sid[:8]
    start = log.stat().st_size if log.exists() else 0
    history, turns, accepted = [], [], []
    cmdrs = {c.lower() for c in deck["commander"]}
    nonland = [c["name"] for c in deck["cards"] if "Land" not in (c.get("type_line") or "")
               and c["name"].lower() not in cmdrs]
    fill = {"cardA": nonland[4], "cardB": nonland[9], "cutme": nonland[17], "add0": None}
    note = ""
    for i, tmpl in enumerate(TURNS):
        if tmpl == "@AUTO":
            if not turns or not turns[-1]["proposals"]:
                continue
            n = len(turns[-1]["proposals"])
            msg = f"Decided on those - accepted {min(3, n)}, rejected {n - min(3, n)}. Take my decisions and reasons into account and keep going."
        elif tmpl.startswith("@CUT "):
            cut = fill["cutme"]
            deck["cards"] = [c for c in deck["cards"] if c["name"] != cut]
            note = (note + "; " if note else "") + f"-{cut}"
            msg = tmpl[5:].format(**fill)
        else:
            if "{add0}" in tmpl and not fill["add0"]:
                continue
            msg = tmpl.format(**fill)
        entry = {"role": "user", "text": msg}
        if note:
            entry["note"] = f"[Deck edits since your last reply: {note}]"
            note = ""
        history.append(entry)
        case = {"id": f"session-{sid}", "message": msg, "history": history}
        t0 = time.time()
        body_deck = json.loads(json.dumps(deck))
        reply = _turn(http, case, body_deck, ui_version, sid)
        # the deck as the advisor saw it this turn, with the card text the app looked up for it
        details = app._DECK_DETAILS_CACHE.get(app._deck_to_text(body_deck), "")
        props = reply["proposals"]
        # decide like a player: accept the first three, reject the rest, and apply the edits
        edits = []
        for k, p in enumerate(props):
            p["status"] = "accepted" if k < 3 else "rejected"
            if p["status"] == "accepted":
                if p.get("cut"):
                    deck["cards"] = [c for c in deck["cards"] if c["name"] != p["cut"]]
                    edits.append(f"-{p['cut']}")
                if p.get("add") and (card := _resolve(http, p["add"])):
                    deck["cards"].append({**card, "qty": 1})
                    edits.append(f"+{p['add']}")
                    accepted.append(p["add"])
                    fill["add0"] = fill["add0"] or p["add"]
        note = "; ".join(edits)
        history.append({"role": "assistant", "text": reply["text"], "proposals": props})
        turns.append({"i": i, "message": msg, "text": reply["text"], "proposals": props,
                      "deck": [f"{c.get('qty', 1)} {c['name']}" for c in body_deck["cards"]], "details": details,
                      "errors": reply["errors"], "seconds": round(time.time() - t0)})
        print(f"  [{args.mode}] turn {i}: {len(reply['text'])} chars, {len(props)} proposals, {turns[-1]['seconds']}s")
    cost, models = _log_costs(log, start, sid[:8])
    for t, m in zip(turns, models):
        t["model"] = m
    if not args.no_grade:
        prev = ""
        for t in turns:
            t["grade"] = _grade(grader, deck, prev, t)
            t.pop("details", None)  # big; not worth keeping in the results file
            prev = t["text"]
            print(f"  [{args.mode}] turn {t['i']} [{t.get('model')}] grade {t['grade'].get('score')} {t['grade'].get('errors') or ''}")
    return {"sid": sid, "cost": cost, "turns": turns}


def _turn(http, case, deck, ui_version, sid):
    """One /chat turn (run_eval.run_turn makes a new session id per call; ours stays fixed)."""
    body = {"message": case["message"], "history": case["history"], "deck": deck,
            "session_id": sid, "ui_version": ui_version}
    text, proposals, errors = "", [], []
    event = None
    for raw in http.stream_lines("/chat", body):
        if raw.startswith("event:"):
            event = raw[6:].strip()
        elif raw.startswith("data:"):
            try:
                data = json.loads(raw[5:].strip())
            except ValueError:
                continue
            if event == "text":
                text += data.get("text", "")
            elif event == "replace":
                text = data.get("text", "")
            elif event == "proposals":
                proposals += data.get("items") or []
            elif event == "error":
                errors.append(data)
    return {"text": text, "proposals": proposals, "errors": errors}


def _log_costs(log, start, prefix):
    with open(log, encoding="utf-8", errors="replace") as f:
        f.seek(start)
        lines = f.read().splitlines()
    by_kind, models = {}, []
    for ln in lines:
        if f"sid={prefix}" not in ln:
            continue
        m = re.search(r"\| (\w+)\s+sid=.*?~\$([0-9.]+)", ln)
        if m:
            by_kind[m[1]] = round(by_kind.get(m[1], 0) + float(m[2]), 5)
        q = re.search(r"QUERY  sid=\S+ .*?\[([^\]]+)\]", ln)
        if q:
            models.append(q[1])
    by_kind["total"] = round(sum(v for k, v in by_kind.items()), 4)
    return by_kind, models


def _grade(grader, deck, prev, t):
    decklist = "\n".join(t["deck"])
    props = "\n".join(f"- cut {p.get('cut') or '-'} / add {p.get('add') or '-'}: {p.get('reason') or ''}"
                      for p in t["proposals"]) or "(none)"
    prompt = (f"COMMANDER: {' + '.join(deck['commander'])}, bracket {deck.get('bracket')}\n"
              f"DECKLIST WHEN THE PLAYER SENT THIS MESSAGE:\n{decklist}\n\n"
              f"CARD TEXT FOR THE DECK (authoritative):\n{t['details'][:120000] or '(unavailable)'}\n\nADVISOR'S PREVIOUS REPLY:\n{prev[:3000] or '(none - first message)'}\n\n"
              f"PLAYER'S MESSAGE:\n{t['message']}\n\nREPLY TO GRADE:\n{t['text']}\n\nPROPOSAL CARDS SHOWN WITH IT:\n{props}")
    try:
        msg = grader.messages.create(model=GRADER_MODEL, max_tokens=4000, system=GRADER_SYSTEM,
                                     messages=[{"role": "user", "content": prompt}],
                                     extra_body={"output_config": {"effort": "medium"}})
        raw = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        m = re.search(r"\{.*\}", raw, re.S)
        return json.loads(m.group(0)) if m else {"score": None, "reason": raw[:200]}
    except Exception as e:  # noqa: BLE001
        return {"score": None, "reason": f"grader failed: {e}"}


if __name__ == "__main__":
    main()
