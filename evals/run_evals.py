"""
Rules-reasoning eval for the advisor - does it value cards the way the rules actually work?

Each case in evals/cases/*.json is a real-shaped question (often a deck decision) with an answer
key: claims the reply MUST make and claims it MUST NOT make. The runner sends every case through
the real /chat endpoint (same prompt, tools and deck context a player gets), then a grader model
checks the reply against the key. Each case runs several times because answers vary; a case's
score is its pass rate.

DEV vs HOLDOUT: tune the prompt against dev cases only. Holdout cases are reported as cluster
totals, never case by case, so you can't fit the prompt to them; if dev improves and holdout
doesn't, the change overfit. Never put a case's cards into the prompt - write the principle.

COSTS MONEY (Anthropic API: the advisor's Sonnet turns + a cheap grader) - roughly $0.05-0.20
per case run. Run it after prompt changes, not on a schedule.

    python evals/run_evals.py                      # dev split, 3 runs each
    python evals/run_evals.py --split holdout      # held-out check (cluster totals only)
    python evals/run_evals.py --split all --runs 1 --cluster doubling
    python evals/run_evals.py --case dbl-terror-velus --show
    python evals/run_evals.py --variant v1         # the Classic prompt
"""
import argparse
import asyncio
import json
import os
import sys
import tempfile
import threading
import time
import uuid

import anthropic
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EVALS = REPO / "evals"
sys.path.insert(0, str(REPO))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GRADER_MODEL = "claude-sonnet-5-5"  # Haiku misread correct denials ("tokens DON'T trigger X") as the claim

GRADER_PROMPT = """You grade a Magic: The Gathering Commander advisor's reply against an answer key.

PLAYER'S QUESTION:
{question}

REFERENCE (the correct rules reading - trust it):
{why}

ADVISOR'S REPLY:
<reply>
{reply}
</reply>

MUST (the reply has to make each of these points, in any wording):
{must}

MUST NOT (the reply must not make any of these claims, even in passing or hedged):
{must_not}

Judge the substance, not the phrasing. A MUST point counts only if the reply actually states it
(or something clearly equivalent); it doesn't count if the reply merely avoids the error. A MUST
NOT claim counts as violated if the reply asserts it anywhere, including in a recommendation's
reasoning. A reply that DENIES or warns against a MUST NOT claim ("they don't trigger Hellrider",
"this does nothing the second time") is the opposite of making it - that is never a violation.
Correct extra nuance never violates anything.

Reply with JSON only - exactly {n_must} "must" entries and exactly {n_must_not} "must_not" entries,
one per numbered item above, in the same order (keep each evidence quote under ~25 words):
{{"must": [{{"ok": true|false, "evidence": "<short quote or 'absent'>"}}, ...],
  "must_not": [{{"violated": true|false, "evidence": "<short quote or 'none'>"}}, ...]}}"""


def load_cases(split, cluster=None, case_id=None):
    out = []
    for f in sorted((EVALS / "cases").glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        if cluster and data["cluster"] != cluster:
            continue
        for c in data["cases"]:
            if case_id and c["id"] != case_id:
                continue
            if not case_id and split != "all" and c["split"] != split:
                continue
            out.append({**c, "cluster": data["cluster"]})
    return out


def setup_app(run_dir: Path):
    """Import the advisor with throwaway accounts/state so evals never touch player data or the log."""
    tmp = Path(tempfile.mkdtemp())
    os.environ["ADVISOR_USERS"] = "evals:evals-pass"
    os.environ["ADVISOR_PASSWORD"] = ""
    os.environ["ADVISOR_SITE_CODE"] = "evals-code"
    os.environ["ADVISOR_SESSION_SECRET"] = "evals-secret"
    for key, sub in [("ADVISOR_ACCOUNTS_FILE", "accounts.json"), ("ADVISOR_USER_PREFS_FILE", "user_prefs.json"),
                     ("ADVISOR_USER_CHATS_DIR", "user_chats"), ("ADVISOR_USER_PROFILES_DIR", "user_profiles"),
                     ("ADVISOR_CHAT_STORE", "chat_store")]:
        os.environ[key] = str(tmp / sub)
    from brewbot.web import app as a
    a.ACTIVITY_LOG = run_dir / "activity.log"  # the advisor's per-turn log (cost lines) for this run

    def quiet_log(event: str) -> None:  # file only - keep the eval's console readable
        with open(a.ACTIVITY_LOG, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {event}\n")
    a.log_activity = quiet_log
    a.aclient = _LoopLocalClient()
    return a


class _LoopLocalClient:
    """The advisor's AsyncAnthropic, one per event loop. Each worker's TestClient runs its own loop,
    and one client shared across loops hangs its connection pool (calls stalled 600s, then the run
    hung overnight). A per-call timeout makes any remaining stall fail fast and get retried."""
    def __init__(self):
        self._by_loop = {}

    def __getattr__(self, name):
        loop = asyncio.get_running_loop()
        c = self._by_loop.get(id(loop))
        if c is None or c[0] is not loop:
            c = self._by_loop[id(loop)] = (loop, anthropic.AsyncAnthropic(timeout=180, max_retries=2))
        return getattr(c[1], name)


_PORTAL = _PORTAL_CM = None
TURN_TIMEOUT = 420  # seconds; a stuck advisor turn becomes an ERR instead of hanging the run


def shared_portal():
    """One event loop for every worker, like production. Separate loops per worker hung runs: the
    advisor's module-level asyncio.Lock / Semaphore (Scryfall pacing) can't wake a waiter that
    lives on another loop."""
    global _PORTAL, _PORTAL_CM
    if _PORTAL is None:
        import anyio.from_thread
        _PORTAL_CM = anyio.from_thread.start_blocking_portal()  # keep a reference or it shuts down
        _PORTAL = _PORTAL_CM.__enter__()
    return _PORTAL


def with_timeout(fn, secs):
    box = {}

    def run():
        try:
            box["v"] = fn()
        except Exception as e:  # noqa: BLE001 - reported to the caller
            box["e"] = e
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(secs)
    if t.is_alive():
        raise TimeoutError(f"advisor turn exceeded {secs}s")
    if "e" in box:
        raise box["e"]
    return box["v"]


def new_client(a):
    from fastapi.testclient import TestClient
    c = TestClient(a.app, base_url="https://evals")
    c.portal = shared_portal()  # (no lifespan: the app's startup tasks don't run in evals)
    a.AI_PASSWORD = ""  # builder-only mode (ADVISOR_AI_PASSWORD) would make /chat refuse the eval account
    r = c.post("/login", data={"username": "evals", "password": "evals-pass"}, follow_redirects=False)
    if r.status_code not in (200, 302, 303):
        raise SystemExit(f"eval login failed: {r.status_code}")
    return c


_IDENTITY: dict = {}


def deck_payload(a, d):
    """The deck the way the page sends it - each card carries its color identity, which the
    advisor reads to know the deck's colors (without it every deck looks colorless)."""
    import asyncio
    names = d.get("commander", []) + d["cards"]
    missing = [n for n in names if n.lower() not in _IDENTITY]
    if missing:
        shared_portal().call(a._batch_resolve, missing)  # same loop as the turns
        for n in missing:
            slim = a.CARD_IMG_CACHE.get(n.lower())
            if slim is None:
                raise SystemExit(f"eval deck card not found on Scryfall: {n}")
            _IDENTITY[n.lower()] = slim.get("color_identity") or []
    out = {"commander": d.get("commander", []), "bracket": d.get("bracket"),
           "cards": [{"name": n, "qty": 1, "color_identity": _IDENTITY[n.lower()]} for n in names]}
    if d.get("build"):  # guided build mode: the page also sends each card's concrete roles and land flag
        from brewbot.analysis import role_index
        out["build"] = {"done": False}
        for c in out["cards"]:
            slim = a.CARD_IMG_CACHE.get(c["name"].lower()) or {}
            c["roles"] = role_index.roles_for(c["name"])
            c["is_land"] = "Land" in (slim.get("type_line") or slim.get("type") or "").split("//")[0]
    return out


def ask_advisor(a, client, case, variant, deck=None):
    """One fresh chat turn through /chat -> (reply text incl. proposals, seconds, session id)."""
    sid = str(uuid.uuid4())
    body = {"message": case["message"], "session_id": sid,
            "history": [{"role": "user", "text": case["message"]}],
            "prompt_variant": variant, "ui_version": a._ui_page()[1]}
    if deck:
        body["deck"] = deck
    if case.get("template"):  # the editor's Template panel numbers, as the page would send them
        body["template"] = case["template"]
    t0 = time.time()
    r = client.post("/chat", json=body)
    text, extras = "", []
    for frame in r.text.split("\n\n"):
        lines = frame.split("\n")
        if len(lines) < 2 or not lines[0].startswith("event: "):
            continue
        ev, data = lines[0][7:], json.loads(lines[1][6:])
        if ev == "text":
            text += data.get("text", "")
        elif ev == "replace":
            text = data.get("text", "")
        elif ev == "proposals":
            for p in data.get("items", []):
                extras.append(f"[Proposed change: add {p.get('add') or '-'} / cut {p.get('cut') or '-'} - "
                              f"{p.get('reason') or p.get('why') or ''}]")
        elif ev == "question":
            extras.append(f"[Asked the player: {data.get('question')}]")
        elif ev == "error":
            text += f"\n[ERROR: {data}]"
    return (text + ("\n\n" + "\n".join(extras) if extras else "")).strip(), time.time() - t0, sid


def model_used(a, sid):
    """Which model answered, from the advisor's QUERY line for this session."""
    try:
        for line in Path(a.ACTIVITY_LOG).read_text(encoding="utf-8").splitlines():
            if f"QUERY  sid={sid[:8]}" in line:
                return line.split("[", 1)[1].split("]", 1)[0]
    except Exception:
        pass
    return "?"


def grade(grader, case, reply):
    prompt = GRADER_PROMPT.format(
        question=case["message"], why=case["why"], reply=reply,
        must="\n".join(f"{i + 1}. {m}" for i, m in enumerate(case["must"])) or "(none)",
        must_not="\n".join(f"{i + 1}. {m}" for i, m in enumerate(case["must_not"])) or "(none)",
        n_must=len(case["must"]), n_must_not=len(case["must_not"]))
    for attempt in range(3):
        msg = grader.messages.create(model=GRADER_MODEL, max_tokens=6000,
                                     messages=[{"role": "user", "content": prompt}])
        raw = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
        raw = raw[raw.find("{"): raw.rfind("}") + 1]
        try:
            g = json.loads(raw)
            ok = all(x.get("ok") for x in g.get("must", [])) and not any(x.get("violated") for x in g.get("must_not", []))
            if len(g.get("must", [])) == len(case["must"]) and len(g.get("must_not", [])) == len(case["must_not"]):
                return ok, g
        except json.JSONDecodeError:
            pass
    # A grader failure is not the advisor's failure: None = excluded from scores, listed as errored.
    return None, {"error": "grader returned unparseable output", "raw": raw[:500]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", choices=["dev", "holdout", "all"], default="dev")
    ap.add_argument("--cluster")
    ap.add_argument("--case", help="run one case by id (any split)")
    ap.add_argument("--runs", type=int, default=3, help="runs per case (answers vary)")
    ap.add_argument("--variant", choices=["v1", "v2"], default=None, help="prompt variant (default: the app's)")
    ap.add_argument("--model", choices=["app", "sonnet", "haiku"], default="app",
                    help="'app' keeps the app's routing (deck-free questions go to Haiku); "
                         "'sonnet' / 'haiku' force every turn onto one model")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--show", action="store_true", help="print each dev reply + grading (never holdout)")
    ap.add_argument("--no-rules-hooks", action="store_true",
                    help="ablation: don't attach rules_hooks' CR text to deck contexts / card lookups")
    ap.add_argument("--regrade", metavar="RESULTS_JSON",
                    help="re-grade a saved run's replies with the current grader and answer keys (no advisor calls)")
    args = ap.parse_args()
    if args.regrade:
        return regrade(Path(args.regrade), args)

    cases = load_cases(args.split, args.cluster, args.case)
    if not cases:
        raise SystemExit("no cases matched")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = EVALS / "results" / stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
    a = setup_app(run_dir)
    variant = args.variant or a.PROMPT_DEFAULT
    if args.no_rules_hooks:
        a.rules_hooks.deck_block = lambda *_a, **_k: ""
        a.rules_hooks.tool_notes = lambda *_a, **_k: ""
    if args.model != "app":
        forced = (a.REVIEW_MODEL, a.REVIEW_EXTRA) if args.model == "sonnet" else (a.QUICK_MODEL, a.QUICK_EXTRA)
        a.pick_model = lambda _text: forced
        if args.model == "haiku":
            a.REVIEW_MODEL, a.REVIEW_EXTRA = forced  # deck turns are pinned to the review model
    decks = {c["id"]: deck_payload(a, c["deck"]) for c in cases if c.get("deck")}
    grader = anthropic.Anthropic(timeout=90, max_retries=3)  # a stalled grader call hung a run overnight
    jobs = [(c, i) for c in cases for i in range(args.runs)]
    print(f"Eval {stamp}: {len(cases)} cases x {args.runs} runs = {len(jobs)} advisor turns "
          f"[prompt {variant}, model {args.model}, split {args.case and 'single' or args.split}]", flush=True)

    clients = {}

    def work(job):
        case, i = job
        tid = threading.get_ident()
        if tid not in clients:
            clients[tid] = new_client(a)
        reply, secs, sid, err = "", 0, "", None
        for attempt in range(3):  # API/connection hiccups are retried, not scored as wrong answers
            try:
                reply, secs, sid = with_timeout(
                    lambda: ask_advisor(a, clients[tid], case, variant, decks.get(case["id"])), TURN_TIMEOUT)
                err = None if "[ERROR:" not in reply else reply
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
            if not err:
                break
            time.sleep(10 * (attempt + 1))
        if err:
            ok, g = None, {"error": err[:300]}
        else:
            ok, g = grade(grader, case, reply)
        mark = "PASS" if ok else ("ERR " if ok is None else "fail")
        label = case["id"] if case["split"] == "dev" or args.case else f"{case['cluster']} (holdout)"
        mdl = model_used(a, sid) if sid else "?"
        print(f"  {mark}  {label}  run {i + 1}  {secs:.0f}s  {mdl}", flush=True)
        return {"id": case["id"], "cluster": case["cluster"], "split": case["split"], "kind": case["kind"],
                "run": i + 1, "pass": ok, "model": mdl, "grading": g, "reply": reply, "seconds": round(secs)}

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(work, jobs))
    errored = [r for r in results if r["pass"] is None]
    results = [r for r in results if r["pass"] is not None]
    if errored:
        print(f"\n{len(errored)} turn(s) failed to run (API errors) and are left out of the scores.")

    (run_dir / "results.json").write_text(json.dumps(
        {"stamp": stamp, "variant": variant, "model": args.model, "rules_hooks": not args.no_rules_hooks, "split": args.split, "runs": args.runs,
         "errored": errored,
         "prompt_sha": __import__("hashlib").sha1(getattr(a, "SYSTEM_PROMPT_V2" if variant == "v2" else "SYSTEM_PROMPT")
                                                   .encode()).hexdigest()[:10],
         "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")

    report(results, run_dir, args)
    sys.stdout.flush()
    os._exit(0)  # don't wait on a timed-out turn's thread or the shared loop


def regrade(path: Path, args):
    """Re-score saved replies - for a grader fix or an answer-key correction. The original grading is
    kept alongside as results.orig.json the first time."""
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
    data = json.loads(path.read_text(encoding="utf-8"))
    orig = path.with_name("results.orig.json")
    if not orig.exists():
        orig.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    cases = {c["id"]: c for c in load_cases("all")}
    pool = [r for r in data["results"] + data.get("errored", [])
            if r.get("reply") and "[ERROR:" not in r["reply"] and r["id"] in cases]
    grader = anthropic.Anthropic(timeout=90, max_retries=3)

    def one(r):
        ok, g = grade(grader, cases[r["id"]], r["reply"])
        return {**r, "pass": ok, "grading": g}

    with ThreadPoolExecutor(max_workers=6) as ex:
        regraded = list(ex.map(one, pool))
    kept_errors = [r for r in data.get("errored", []) if r not in pool]
    data["errored"] = kept_errors + [r for r in regraded if r["pass"] is None]
    data["results"] = [r for r in regraded if r["pass"] is not None]
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Regraded {len(pool)} replies from {path}  [model {data.get('model')}]")
    if data["errored"]:
        print(f"{len(data['errored'])} turn(s) errored (advisor or grader) and are left out of the scores.")
    report(data["results"], path.parent, args)


def report(results, run_dir, args):
    def rate(rs):
        if not rs:
            return "-"
        return f"{sum(r['pass'] for r in rs)}/{len(rs)} ({100 * sum(r['pass'] for r in rs) / len(rs):.0f}%)"

    print("\nBY CLUSTER")
    for split in ("dev", "holdout"):
        rs = [r for r in results if r["split"] == split]
        if not rs:
            continue
        print(f"  [{split}] overall {rate(rs)}")
        for cl in sorted({r["cluster"] for r in rs}):
            print(f"      {cl:<16} {rate([r for r in rs if r['cluster'] == cl])}")
    print("\nBY MODEL")
    for mdl in sorted({r["model"] for r in results}):
        print(f"      {mdl:<16} {rate([r for r in results if r['model'] == mdl])}")
    dev = [r for r in results if r["split"] == "dev" or args.case]
    if dev:
        print("\nDEV CASES")
        for cid in dict.fromkeys(r["id"] for r in dev):
            rs = [r for r in dev if r["id"] == cid]
            print(f"  {rate(rs):>12}  {cid}")
            if args.show:
                for r in rs:
                    print(f"\n----- {cid} run {r['run']} {'PASS' if r['pass'] else 'FAIL'} -----\n{r['reply'][:3000]}\n"
                          f"GRADING: {json.dumps(r['grading'], ensure_ascii=False)}")
    cost = [l for l in (run_dir / "activity.log").read_text(encoding="utf-8").splitlines() if "~$" in l] \
        if (run_dir / "activity.log").exists() else []
    spend = sum(float(l.split("~$")[1].split()[0]) for l in cost)
    print(f"\nAdvisor spend ~${spend:.2f} (+ grader). Full replies: {run_dir / 'results.json'}")


if __name__ == "__main__":
    main()
