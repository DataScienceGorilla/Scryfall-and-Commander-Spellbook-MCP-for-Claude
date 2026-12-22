"""
Seed card_power's grades for the most-played Commander cards, through the Message Batches API (half price).

EDHREC order only picks WHICH cards to grade ahead of time; it is never an input to the grade.

    python -m brewbot.ingest.power_seed submit --top 5000    # fetch the cards from Scryfall, send the batch
    python -m brewbot.ingest.power_seed status               # how far the batch has got
    python -m brewbot.ingest.power_seed collect              # store the finished grades in lab_cache/card_power.json

The batch id and the cards each request covers are kept in lab_cache/power_seed.json, so collect works from
a later session too.
"""
import argparse
import json
import sys
import time

import anthropic
from dotenv import load_dotenv
import httpx

from brewbot.analysis import card_power as cp
from brewbot import paths

load_dotenv(paths.ROOT / ".env")  # the API key lives in .env, as for the app
STATE = paths.CACHE / "power_seed.json"
PER_REQUEST = 20
UA = {"User-Agent": "brewbot-power-seed/1.0", "Accept": "application/json"}


def fetch_top(n: int) -> list[dict]:
    """The n most-played Commander-legal cards (no basic lands), in EDHREC order - from Scryfall's bulk
    oracle-cards file (one download; the search endpoint rate-limits a 29-page crawl)."""
    with httpx.Client(headers=UA, timeout=300, follow_redirects=True) as h:
        meta = h.get("https://api.scryfall.com/bulk-data/oracle-cards")
        meta.raise_for_status()
        print("  downloading Scryfall's oracle-cards file...")
        m = meta.json()
        url = m.get("download_uri") or m["jsonl_download_uri"]
        raw = h.get(url).content
    if url.endswith(".gz"):
        import gzip
        raw = gzip.decompress(raw)
    text = raw.decode("utf-8")
    cards = json.loads(text) if text.lstrip().startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]
    cards = [c for c in cards if (c.get("legalities") or {}).get("commander") == "legal"
             and c.get("edhrec_rank") and "Basic" not in (c.get("type_line") or "")]
    cards.sort(key=lambda c: c["edhrec_rank"])
    return cards[:n]


def _slim(c: dict) -> dict:
    keep = ("name", "mana_cost", "type_line", "oracle_text", "power", "toughness")
    s = {k: c.get(k) for k in keep if c.get(k) is not None}
    if c.get("card_faces"):
        s["card_faces"] = [{k: f.get(k) for k in keep if f.get(k) is not None} for f in c["card_faces"]]
    return s


def submit(top: int, regrade: bool) -> None:
    cards = fetch_top(top)
    db = cp._load()
    todo = [_slim(c) for c in cards if regrade or cp.key(c["name"]) not in db]
    todo = [c for c in todo if db.get(cp.key(c["name"]), {}).get("source") != "player"]
    if not todo:
        print("every card already has a grade")
        return
    chunks = [todo[i:i + PER_REQUEST] for i in range(0, len(todo), PER_REQUEST)]
    reqs = [{"custom_id": f"p{i:04d}", "params": cp.request_params(ch)} for i, ch in enumerate(chunks)]
    batch = anthropic.Anthropic().messages.batches.create(requests=reqs)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps({"batch": batch.id, "made": time.strftime("%Y-%m-%d %H:%M"),
                                 "chunks": {f"p{i:04d}": ch for i, ch in enumerate(chunks)}}), encoding="utf-8")
    print(f"sent {len(todo)} cards in {len(reqs)} requests: batch {batch.id}")


def status() -> str:
    st = json.loads(STATE.read_text(encoding="utf-8"))
    b = anthropic.Anthropic().messages.batches.retrieve(st["batch"])
    c = b.request_counts
    print(f"{b.processing_status}: {c.succeeded} done, {c.processing} running, {c.errored} errored, {c.expired} expired")
    return b.processing_status


def collect() -> None:
    st = json.loads(STATE.read_text(encoding="utf-8"))
    client = anthropic.Anthropic()
    stored = failed = 0
    tin = tout = 0
    for r in client.messages.batches.results(st["batch"]):
        chunk = st["chunks"].get(r.custom_id) or []
        if r.result.type != "succeeded":
            failed += len(chunk)
            continue
        msg = r.result.message
        tin += msg.usage.input_tokens + (msg.usage.cache_read_input_tokens or 0) + (msg.usage.cache_creation_input_tokens or 0)
        tout += msg.usage.output_tokens
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        try:
            stored += cp.store(chunk, json.loads(text), cp.SEED_MODEL)
        except json.JSONDecodeError:
            failed += len(chunk)
    pin, pout = cp.PRICES[cp.SEED_MODEL]
    print(f"stored {stored} grades, {failed} cards failed; ~${(tin * pin + tout * pout) / 2e6:.2f} at batch prices")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["submit", "status", "collect", "wait"])
    ap.add_argument("--top", type=int, default=5000)
    ap.add_argument("--regrade", action="store_true", help="grade cards that already have a model grade again")
    a = ap.parse_args()
    if a.cmd == "submit":
        submit(a.top, a.regrade)
    elif a.cmd == "status":
        status()
    elif a.cmd == "collect":
        collect()
    else:  # wait: poll until done, then collect
        while status() != "ended":
            time.sleep(120)
        collect()
    sys.exit(0)
