"""
Advisor regression harness: replays the stumble cases in evals/replay/cases.json against the advisor
and checks each reply.

    python evals/replay/run_eval.py                    # all cases, app run in-process (no server needed)
    python evals/replay/run_eval.py --only dakmor_gitrog,kwia_color_screw
    python evals/replay/run_eval.py --variant v1       # compare prompt variants
    python evals/replay/run_eval.py --analysis-only    # just the deck-analysis checks (cheap)
    python evals/replay/run_eval.py --base http://127.0.0.1:8001   # a running server instead

In-process (the default) the app runs like brewbot/web/dev_server.py: no login and no advisor password, so the
deck analysis can be computed. A running server only computes new analyses for an unlocked account.

Costs real API money: each case is one advisor turn (Sonnet, ~$0.05-0.40) plus a grader call,
and a deck analysis the first time a deck/bracket is seen. Results (replies included) go to
evals/replay/results/<timestamp>.json, which is gitignored.
"""
import argparse
import datetime
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class Http:
    """POST/GET to the advisor: a live server (requests) or the app in-process (TestClient)."""

    def __init__(self, base: str | None):
        self.base = base
        if base:
            import requests
            self._requests = requests
        else:
            # same switches as brewbot/web/dev_server.py, plus the advisor password: set-but-empty so load_dotenv
            # (which never overrides) can't turn the login or builder-only mode back on
            for k in ("ADVISOR_PASSWORD", "ADVISOR_USERS", "ADVISOR_SITE_CODE", "ADVISOR_AI_PASSWORD",
                      "ADVISOR_BUILDER_PASSWORD"):
                os.environ[k] = ""
            os.environ["ADVISOR_SESSION_SECRET"] = "eval-only"
            os.chdir(REPO)
            sys.path.insert(0, str(REPO))
            from brewbot.web import app as advisor_app
            from fastapi.testclient import TestClient
            # ONE client, entered, so every request (from any worker thread) runs on the same event loop:
            # the app caches asyncio tasks (deck analyses) that a request on another loop would wait on forever
            self._tc = TestClient(advisor_app.app, base_url="http://eval")
            self._tc.__enter__()

    def _client(self):
        return self._tc

    def get_json(self, path, timeout=30):
        if self.base:
            r = self._requests.get(self.base + path, timeout=timeout)
        else:
            r = self._client().get(path)
        r.raise_for_status()
        return r.json()

    def post_json(self, path, body, timeout=240):
        if self.base:
            r = self._requests.post(self.base + path, json=body, timeout=timeout)
        else:
            r = self._client().post(path, json=body)
        r.raise_for_status()
        return r.json()

    def stream_lines(self, path, body, timeout=900):
        if self.base:
            with self._requests.post(self.base + path, json=body, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                for line in r.iter_lines(decode_unicode=True):
                    yield line or ""
        else:
            with self._client().stream("POST", path, json=body) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    yield line or ""

GRADER_MODEL = "claude-sonnet-5-5"
GRADER_SYSTEM = (
    "You grade one reply from a Commander (MTG) deckbuilding advisor against a rubric written by an "
    "expert player. Judge only what the rubric asks, from the reply text and the proposal cards shown "
    "with it. Quote the deciding sentence. Answer with JSON only: "
    '{"pass": true|false, "reason": "<one or two sentences>", "quote": "<short quote from the reply>"}'
)


# --- decks ------------------------------------------------------------------------------------

_PARSED: dict = {}


def load_deck(http: Http, case: dict) -> dict:
    """The case's deck as /chat expects it: resolved via /deck/parse, then the case's edits."""
    src = json.loads((HERE / "decks" / f"{case['deck']}.json").read_text(encoding="utf-8"))
    names = [[n, q] for n, q in src["cards"] if n not in set(case.get("remove") or [])]
    names += [[n, 1] for n in case.get("add") or []]
    text = "\n".join(f"{q} {n}" for n, q in names)
    if text not in _PARSED:
        got = http.post_json("/deck/parse", {"text": text}, timeout=180)
        if got.get("not_found"):
            print(f"  ! {case['id']}: cards not found: {got['not_found']}")
        _PARSED[text] = got["cards"]
    return {"commander": src["commander"], "bracket": case.get("bracket", src.get("bracket")),
            "intake": src.get("intake") or {}, "cards": _PARSED[text], "build": {"done": True}, "maybe": []}


# --- one advisor turn -------------------------------------------------------------------------

def run_turn(http: Http, case: dict, deck: dict, variant: str | None, ui_version: str) -> dict:
    history = list(case.get("history") or [])
    if not history or history[-1].get("role") != "user":  # a case may end its history with the message
        history.append({"role": "user", "text": case["message"]})  # (to carry a deck-edits "note")
    body = {"message": case["message"], "history": history, "deck": deck,
            # a ':' fails the server's session-id check, so eval turns aren't saved as chats
            "session_id": f"eval:{case['id']}:{int(time.time())}",
            "ui_version": ui_version}  # a current page version, or the reply opens with a "refresh" note
    if variant:
        body["prompt_variant"] = variant
    text, proposals, questions, warnings, tools, errors = "", [], [], [], [], []
    t0 = time.monotonic()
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
            elif event == "question":
                questions.append(data)
            elif event == "warning":
                warnings.append(data)
            elif event == "status":
                tools.append(data.get("tool"))
            elif event == "error":
                errors.append(data)
    return {"text": text, "proposals": proposals, "questions": questions, "warnings": warnings,
            "tools": tools, "errors": errors, "seconds": round(time.monotonic() - t0)}


# --- checks -----------------------------------------------------------------------------------

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower())


def _cuts(reply: dict) -> list[str]:
    return [str(p.get("cut")) for p in reply["proposals"] if p.get("cut")]


def check_no_cut(chk, reply, analysis):
    cut = {_norm(c) for c in _cuts(reply)}
    hit = [c for c in chk["cards"] if _norm(c) in cut]
    return (not hit, f"proposed cutting {hit}" if hit else f"none of {len(chk['cards'])} cut in proposals")


def check_if_mentions(chk, reply, analysis):
    t = _norm(reply["text"])
    if _norm(chk["card"]) not in t:
        return True, f"{chk['card']} not mentioned"
    words = [w for w in chk.get("must_contain_any") or [] if _norm(w) in t]
    card_ok = not chk.get("must_contain_card") or _norm(chk["must_contain_card"]) in t
    ok = bool(words or not chk.get("must_contain_any")) and card_ok
    return ok, (f"mentions {chk['card']}; found {words or 'none of ' + str(chk.get('must_contain_any'))}"
                f"{'' if card_ok else '; missing ' + chk['must_contain_card']}")


def _jobs_of(analysis: dict, card: str) -> list[str]:
    return [j["key"] for j in analysis.get("jobs") or [] if _norm(card) in {_norm(m) for m in j.get("members") or []}]


def check_analysis_in_job(chk, reply, analysis):
    if not analysis:
        return False, "no deck analysis"
    placed = {c: _jobs_of(analysis, c) for c in chk["cards"]}
    want = chk.get("job_like")  # optional: the job key must contain one of these words
    missing = [c for c, j in placed.items() if not j or (want and not any(w in k for k in j for w in want))]
    return (not missing, "; ".join(f"{c}: {', '.join(j) or 'NO JOB'}" for c, j in placed.items()))


def _need_names(line: dict) -> set[str]:
    """A winning line's pieces: card names or job keys ("landfall_payoffs x2" -> "landfall_payoffs")."""
    out = set()
    for n in line.get("needs") or []:
        name = n.get("name") if isinstance(n, dict) else str(n)
        out.add(_norm(re.sub(r"\s+x\d+$", "", name or "")))
    return out


def check_analysis_line_has(chk, reply, analysis):
    if not analysis:
        return False, "no deck analysis"
    card = _norm(chk["card"])
    lines = [ln for ln in analysis.get("lines") or []
             if card in _need_names(ln) or any(card == _norm(m) for k in _need_names(ln) for m in
                                               next((j.get("members") or [] for j in analysis.get("jobs") or []
                                                     if _norm(j.get("key")) == k), []))]
    if not lines:
        return False, f"no winning line uses {chk['card']}"
    want = {_norm(x) for x in chk["any_of"]} | {_norm(k) for x in chk["any_of"] for k in _jobs_of(analysis, x)}
    for ln in lines:
        if _need_names(ln) & want:
            return True, f"line '{ln.get('name')}' includes {chk['any_of']}"
    return False, f"line(s) {[ln.get('name') for ln in lines]} don't include {chk['any_of']}"


def check_analysis_trap_absent(chk, reply, analysis):
    """The analysis's 'traps' feed the advisor as facts; a trap that misreads a card primes the wrong advice."""
    if not analysis:
        return False, "no deck analysis"
    # a trap about the card is fine when it also names what makes the card work (e.g. the tutor)
    ok_if = [_norm(x) for x in chk.get("unless_mentions") or []]
    bad = [t for t in analysis.get("traps") or [] if _norm(chk["card"]) in _norm(str(t))
           and not any(x in _norm(str(t)) for x in ok_if)]
    return (not bad, f"trap: {bad[0]}" if bad else f"no trap about {chk['card']}")


def check_analysis_report(chk, reply, analysis):
    if not analysis:
        return None, "no deck analysis"
    for j in analysis.get("jobs") or []:
        if j.get("key") == chk["job"]:
            return None, f"{chk['job']}: target {j.get('target')}, counted {j.get('count')}"
    return None, f"no '{chk['job']}' job in the plan (plan: {(analysis.get('plan') or {}).get('name')})"


_GRADER = None


def check_grade(chk, reply, analysis, case=None):
    global _GRADER
    if _GRADER is None:
        from dotenv import load_dotenv
        load_dotenv(REPO / ".env")
        import anthropic
        _GRADER = anthropic.Anthropic()
    props = "\n".join(f"- cut {p.get('cut') or '-'} / add {p.get('add') or '-'}: {p.get('reason') or ''}"
                      for p in reply["proposals"]) or "(none)"
    prompt = (f"RUBRIC:\n{chk['rubric']}\n\nPLAYER'S MESSAGE:\n{case['message']}\n\n"
              f"ADVISOR'S REPLY:\n{reply['text']}\n\nPROPOSAL CARDS SHOWN WITH IT:\n{props}")
    msg = _GRADER.messages.create(model=GRADER_MODEL, max_tokens=1000, system=GRADER_SYSTEM,
                                  messages=[{"role": "user", "content": prompt}])
    raw = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        v = json.loads(m.group(0)) if m else {}
    except ValueError:
        v = {}
    if "pass" not in v:  # the JSON broke (often quotes inside the quote): read the fields directly
        mp = re.search(r'"pass"\s*:\s*(true|false)', raw)
        if not mp:
            return False, f"grader gave no verdict: {raw[:200]}"
        mr = re.search(r'"reason"\s*:\s*"(.*?)"\s*,\s*"quote"', raw, re.S)
        v = {"pass": mp.group(1) == "true", "reason": mr.group(1) if mr else raw[:200]}
    return bool(v["pass"]), f"{v.get('reason', '')} | \"{v.get('quote', '')}\""


CHECKS = {"no_cut": check_no_cut, "if_mentions": check_if_mentions, "analysis_in_job": check_analysis_in_job,
          "analysis_line_has": check_analysis_line_has,
          "analysis_trap_absent": check_analysis_trap_absent, "analysis_report": check_analysis_report,
          "grade": check_grade}


# --- running ----------------------------------------------------------------------------------

def get_analysis(http: Http, deck: dict) -> dict | None:
    a = http.post_json("/deck/insight", {"deck": deck, "compute": True}, timeout=240)
    if not a.get("ready") and not a.get("can_compute"):
        print("  ! the server won't compute a new deck analysis (builder-only account); run in-process")
    return a if a.get("ready") else None


def run_case(http, case, variant, analysis_only, no_grade, ui_version):
    out = {"id": case["id"], "stumble": case.get("stumble"), "checks": []}
    try:
        deck = load_deck(http, case)
        needs_analysis = any(c["kind"].startswith("analysis") for c in case["checks"])
        analysis = get_analysis(http, deck) if needs_analysis or not analysis_only else None
        reply = None
        if not analysis_only:
            reply = run_turn(http, case, deck, variant, ui_version)
            out["reply"] = reply
        for chk in case["checks"]:
            kind = chk["kind"]
            if analysis_only and not kind.startswith("analysis"):
                continue
            if kind == "grade" and no_grade:
                out["checks"].append({"kind": kind, "result": None, "detail": "skipped (--no-grade)"})
                continue
            fn = CHECKS[kind]
            ok, detail = fn(chk, reply, analysis, case) if kind == "grade" else fn(chk, reply, analysis)
            out["checks"].append({"kind": kind, "result": ok, "detail": detail})
    except Exception as e:  # noqa: BLE001 - one broken case shouldn't stop the run
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def regrade(path: Path, cases: dict, only: str):
    """Re-grade saved replies with the current rubrics (no advisor calls) - for tuning rubrics."""
    saved = json.loads(path.read_text(encoding="utf-8"))["results"]
    want = set(only.split(",")) if only else None
    for r in saved:
        if (want and r["id"] not in want) or not r.get("reply") or r["id"] not in cases:
            continue
        case = cases[r["id"]]
        print(f"\n{r['id']}")
        for chk in case["checks"]:
            if chk["kind"] == "grade":
                ok, detail = check_grade(chk, r["reply"], None, case)
                print(f"  {'PASS' if ok else 'FAIL'}  grade: {detail}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="", help="a running advisor, e.g. http://127.0.0.1:8001 (default: in-process)")
    ap.add_argument("--only", default="", help="comma-separated case ids")
    ap.add_argument("--variant", choices=["v1", "v2"], default=None, help="prompt variant (default: server's)")
    ap.add_argument("--analysis-only", action="store_true")
    ap.add_argument("--no-grade", action="store_true", help="skip the model grader")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=1, help="run each case N times and report pass rates")
    ap.add_argument("--regrade", default="", help="a results file: re-run only the grader on its saved replies")
    args = ap.parse_args()

    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))["cases"]
    if args.regrade:
        return regrade(Path(args.regrade), {c["id"]: c for c in cases}, args.only)
    if args.only:
        want = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in want]
    http = Http(args.base or None)
    try:
        ui_version = http.get_json("/version")["ui"]
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Advisor not reachable at {args.base or 'in-process'} ({e}).")

    t0 = time.time()
    print(f"Running {len(cases)} case(s) against {args.base or 'the app in-process'}" + (" (analysis only)" if args.analysis_only else ""))
    # decks are parsed once per distinct list; prime them serially so workers don't race the cache
    for c in cases:
        load_deck(http, c)
    # and compute each distinct deck's analysis once, serially, before replies run in parallel
    if not args.analysis_only or any(k["kind"].startswith("analysis") for c in cases for k in c["checks"]):
        seen = set()
        for c in cases:
            key = (c["deck"], c.get("bracket"), tuple(c.get("add") or []), tuple(c.get("remove") or []))
            if key not in seen:
                seen.add(key)
                t = time.time()
                ok = get_analysis(http, load_deck(http, c)) is not None
                print(f"  analysis {'ready' if ok else 'NOT ready'} for {c['deck']} {key[1:]} ({time.time() - t:.0f}s)")
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        runs = [c for c in cases for _ in range(max(1, args.repeat))]
        results = list(pool.map(lambda c: run_case(http, c, args.variant, args.analysis_only, args.no_grade, ui_version),
                                runs))

    passed = failed = 0
    for r in results:
        print(f"\n{r['id']}  (stumble {r.get('stumble')})"
              + (f"  [{r['reply']['seconds']}s, {len(r['reply']['proposals'])} proposals]" if r.get("reply") else ""))
        if r.get("error"):
            print(f"  ERROR  {r['error']}")
            failed += 1
            continue
        for c in r["checks"]:
            mark = {True: "PASS", False: "FAIL", None: "INFO"}[c["result"]]
            passed += c["result"] is True
            failed += c["result"] is False
            print(f"  {mark}  {c['kind']}: {c['detail']}")

    if args.repeat > 1:  # pass rate per check across the repeats
        print(f"\nPASS RATES over {args.repeat} runs")
        for case in cases:
            mine = [r for r in results if r["id"] == case["id"] and not r.get("error")]
            for i, chk in enumerate(case["checks"]):
                got = [r["checks"][i]["result"] for r in mine if i < len(r["checks"])]
                if got and got[0] is not None:
                    print(f"  {sum(1 for g in got if g)}/{len(got)}  {case['id']} {chk['kind']}")

    res_dir = HERE / "results"
    res_dir.mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = res_dir / f"{stamp}.json"
    path.write_text(json.dumps({"when": stamp, "base": args.base or "in-process", "variant": args.variant, "results": results},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{passed} passed, {failed} failed in {time.time() - t0:.0f}s. Replies saved to {path.relative_to(REPO)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
