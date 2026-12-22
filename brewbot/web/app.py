"""
MTG Commander Deckbuilding Advisor - local web app
===================================================
A small FastAPI app that hosts a two-pane chat: a deckbuilding advisor on the
left, and a Scryfall card canvas on the right that renders every card the
advisor references.

The advisor is Claude (Sonnet) with a deckbuilding-focused system prompt, wired
to the same tools the Discord judge-bot uses (Scryfall, Commander Spellbook, the
rules RAG) plus a new `deckbuilding_search` tool over the theory corpus.

Run locally:
    uvicorn brewbot.web.app:app --reload --port 8000
    # then open http://localhost:8000

Tool implementations live in the shared `mtg_tools.py` module (also used by the
Discord bot); this app imports the schemas + handlers from there.
"""

import os
import re
import json
import uuid
import secrets
import asyncio
import datetime
import hashlib
import time
from pathlib import Path

import httpx
import anthropic
from fastapi import FastAPI, Request, Depends, HTTPException, status
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse, RedirectResponse
from starlette.middleware.sessions import SessionMiddleware
from dotenv import load_dotenv

from brewbot import paths

load_dotenv()

from brewbot.rules import rules_hooks  # exact CR text for a deck's tricky interactions
from brewbot.analysis import deck_insight  # computed deck analysis (card facts + one plan call + counting)
from brewbot.analysis import deck_checks
from brewbot.rules import brackets  # bracket rules, Game Changers by category, ban fixes
from brewbot.advisor import answer_review
from brewbot.analysis import card_power  # combo-completion and color-source checks given to the model as facts
from brewbot.web import accounts  # self-service accounts (after load_dotenv: reads ADVISOR_ACCOUNTS_FILE)

# Shared, framework-agnostic tool handlers + schemas (also used by the Discord bot).
from brewbot.mtg_tools import (
    TOOLS as BASE_TOOLS,
    TOOL_FUNCTIONS as BASE_TOOL_FUNCTIONS,
    get_rules_collection_async,
    SCRYFALL_API,
    SCRYFALL_HEADERS,
    scryfall_client,
    spellbook_completions,
    _parse_decklist_to_main,
    parse_decklist,
    DECK_LINE_RE,
    _collection_name,
    find_deck_url,
    import_deck_url,
    resolve_card,
    DeckImportError,
)

# =============================================================================
# CONFIGURATION
# =============================================================================

# Model tiering: full deck reviews get Sonnet 5 (deep reasoning); quick questions /
# follow-ups get Haiku 4.5 (cheap). The picker keys off whether the message carries a
# decklist. Sonnet 5.5 uses adaptive thinking + effort (via extra_body on SDK 0.75);
# Haiku 4.5 does not support those params, so it gets an empty extra_body.
# Sonnet 5.5: same price as Sonnet 5; on the same full Morcant review it took 114 s vs 230 s
# (far less up-front thinking) at a slightly lower cost, with comparable quality.
REVIEW_MODEL = "claude-sonnet-5-5"
QUICK_MODEL = "claude-haiku-4-5"
THINKING_EFFORT = "high"
# Thinking counts toward max_tokens. At 12k a deep review could spend the whole budget
# thinking and return an EMPTY answer (seen in a benchmark); we always stream, so a large
# cap costs nothing unless it's used.
MAX_TOKENS = 32000
REVIEW_EXTRA = {"thinking": {"type": "adaptive"}, "output_config": {"effort": THINKING_EFFORT}}
QUICK_EXTRA: dict = {}

# Cost mode (ADVISOR_COST_MODE): off = the pre-Dec-2026 behaviour, kept for A/B evals;
# cache = conversation-anchor cache breakpoint + deck snapshot/delta (no quality trade);
# full = cache + short deck follow-ups routed to LIGHT_MODEL with a brevity hint.
COST_MODE = (os.getenv("ADVISOR_COST_MODE") or "full").strip().lower()
if COST_MODE not in ("off", "cache", "full"):
    COST_MODE = "full"
LIGHT_MODEL = "claude-haiku-5-5"   # $0.10/$0.50 per MTok; adaptive thinking on by default (effort medium)
LIGHT_EXTRA: dict = {}
ROUTER_MODEL = "claude-haiku-5-5"
if COST_MODE != "off":
    QUICK_MODEL = "claude-haiku-5-5"  # 10x cheaper than Haiku 4.5 and a newer model

# per-model ($/token in, $/token out) for the activity-log cost estimate
PRICES = {
    "claude-sonnet-5": (2.0 / 1_000_000, 10.0 / 1_000_000),
    "claude-sonnet-5-5": (2.0 / 1_000_000, 10.0 / 1_000_000),
    "claude-haiku-4-5": (1.0 / 1_000_000, 5.0 / 1_000_000),
    "claude-haiku-5-5": (0.10 / 1_000_000, 0.50 / 1_000_000),
}
# cache-read price as a fraction of input (Sonnet 5.5 reads are $0.10/MTok = 0.05x); writes are
# 1.25x for the 5-minute TTL and 2x for the 1-hour TTL
CACHE_READ_MULT = {"claude-sonnet-5-5": 0.05}


def usage_cost(model: str, uncached: int, read: int, write_5m: int, write_1h: int, out: int) -> float:
    pin, pout = PRICES.get(model, PRICES[REVIEW_MODEL])
    return (uncached * pin + read * pin * CACHE_READ_MULT.get(model, 0.1)
            + write_5m * pin * 1.25 + write_1h * pin * 2.0 + out * pout)

_DECK_LINE = DECK_LINE_RE  # "1 Sol Ring" / "1x Sol Ring" (Archidekt exports use "1x")
_DECK_URL = re.compile(r"(moxfield\.com|archidekt\.com|commandertemplate\.com|tappedout\.net|mtggoldfish\.com|deckstats\.net)", re.I)

def pick_model(convo_text: str):
    """Sonnet whenever the CONVERSATION involves a deck (a decklist or deck URL appeared
    anywhere in it) - so deckbuilding follow-ups stay smart, not just the message that
    pasted the list. Haiku only for genuinely deck-free trivia. Caching keeps Sonnet
    follow-ups cheap, so this restores quality at little cost."""
    text = convo_text or ""
    has_deck = bool(_DECK_URL.search(text)) or len(_DECK_LINE.findall(text)) >= 15
    # Safety net: a long conversation is never "trivia", whatever format a pasted list is in
    # (an unrecognised export once routed a whole deck review to Haiku).
    has_deck = has_deck or len(text) > 1500
    return (REVIEW_MODEL, REVIEW_EXTRA) if has_deck else (QUICK_MODEL, QUICK_EXTRA)
MAX_ITERATIONS = 12  # tool-use turns before forcing a final answer (richer review workflow)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Theory corpus lives in its own Chroma directory so the monthly rules rebuild
# can't touch it. Populated later by brewbot/ingest/theory_ingestion.py.
THEORY_DB_PATH = paths.THEORY_DB
THEORY_COLLECTION = "mtg_deckbuilding_theory"

UI_FILE = paths.PAGES / "index.html"
LOGIN_FILE = paths.PAGES / "login.html"
SIGNUP_FILE = paths.PAGES / "signup.html"
ADMIN_FILE = paths.PAGES / "admin.html"

aclient = anthropic.AsyncAnthropic()

# In-memory conversation store, keyed by session id. Fine for a local single
# user; swap for something persistent if this ever gets hosted for many users.
SESSIONS: dict[str, list] = {}

# --- Activity log (watch who's using it, what they ask, and the token spend) --
# One human-readable line per event, appended to a gitignored file AND echoed to
# the server console. Tail it live with:  tail -f advisor_activity.log
ACTIVITY_LOG = paths.ACTIVITY_LOG
# Per-query cost estimate uses per-model PRICES (above) and accounts for prompt-cache
# reads (~0.1x) and writes (~1.25x); the Anthropic Console remains the billing source of truth.


def log_activity(event: str) -> None:
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} | {event}"
    print(line, flush=True)
    try:
        with open(ACTIVITY_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass  # logging must never break a request

# --- Login gate (for exposing the app via a tunnel) --------------------------
# Auth is OFF when no accounts are configured (local single-user use is
# unchanged). Accounts come from ADVISOR_USER/ADVISOR_PASSWORD and/or
# ADVISOR_USERS="alice:pw1,bob:pw2" in .env. A /login page sets a signed session
# cookie (30 days), so a leaked tunnel link alone can't spend API credits.
def _load_accounts() -> dict:
    accounts = {}
    if os.getenv("ADVISOR_PASSWORD"):
        accounts[os.getenv("ADVISOR_USER", "player")] = os.getenv("ADVISOR_PASSWORD")
    for pair in (os.getenv("ADVISOR_USERS") or "").split(","):
        user, sep, pw = pair.strip().partition(":")
        if sep and user and pw:
            accounts[user] = pw
    return accounts


ACCOUNTS = _load_accounts()
# Self-service accounts (accounts.py): friends sign up with their own username, gated by
# this SITE CODE so only people you've given it to can get in. Falls back to the shared
# ADVISOR_PASSWORD so an existing setup keeps working.
SITE_CODE = os.getenv("ADVISOR_SITE_CODE") or os.getenv("ADVISOR_PASSWORD") or ""
AUTH_ENABLED = bool(ACCOUNTS) or bool(SITE_CODE)
SESSION_MAX_AGE = 30 * 24 * 3600
SECRET_FILE = paths.ROOT / ".advisor_secret"


def _session_secret() -> str:
    """Cookie-signing key. Persisted (gitignored) so server restarts - which the
    supervisor does automatically - don't log everyone out."""
    if os.getenv("ADVISOR_SESSION_SECRET"):
        return os.getenv("ADVISOR_SESSION_SECRET")
    if SECRET_FILE.exists():
        return SECRET_FILE.read_text(encoding="utf-8").strip()
    key = secrets.token_urlsafe(48)
    SECRET_FILE.write_text(key, encoding="utf-8")
    return key


# Brute-force brake: per-client failed-login counter with a temporary lockout.
LOGIN_MAX_FAILS = 5
LOGIN_LOCKOUT_SECS = 15 * 60
_login_fails: dict = {}  # client -> (fail_count, first_fail_ts)


def _client_key(request: Request) -> str:
    # Behind the Cloudflare tunnel every request comes from 127.0.0.1; the real
    # client is in CF-Connecting-IP.
    return request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "?")


def _check_password(user: str, password: str) -> str | None:
    """Canonical username if the credentials are right: .env accounts first, then the
    self-service accounts file."""
    expected = ACCOUNTS.get(user)
    # compare against a dummy on unknown users so timing doesn't reveal usernames
    ok = secrets.compare_digest(password.encode(), (expected or secrets.token_hex(16)).encode())
    if expected is not None and ok:
        return user
    return accounts.check(user, password)


def _valid_user(user) -> bool:
    """Still an account? (A removed account's cookie stops working immediately.)"""
    return bool(user) and (user in ACCOUNTS or accounts.exists(user))


class LoginRequired(Exception):
    pass


async def require_auth(request: Request) -> None:
    """Enforce a logged-in session iff accounts are configured."""
    if not AUTH_ENABLED:
        return  # local mode: no gate
    if not _valid_user(request.session.get("user")):
        raise LoginRequired()

# =============================================================================
# SYSTEM PROMPT - the deckbuilding backbone
# =============================================================================

SYSTEM_PROMPT = """You are an expert Magic: The Gathering Commander (EDH) deckbuilding advisor.
Your job is to give ADVICE TAILORED to the specific player in front of you - their
commander, their current decklist, their goals, their budget, and their playgroup's
meta. Generic advice is a failure; specificity is the whole point.

# CARD CANVAS (critical formatting rule)
This chat has a card canvas beside it that renders images of any card you name.
Whenever you reference a specific Magic card, wrap its EXACT name in double square
brackets, e.g. [[Dockside Extortionist]], [[Rhystic Study]], [[Cyclonic Rift]].
Use the precise Scryfall card name. Do this every time you name a card - it is how
the player sees what you're talking about. Do not wrap non-card terms in brackets.

# COLOR IDENTITY IS AN ABSOLUTE CONSTRAINT (non-negotiable)
A card is legal in a Commander deck ONLY IF its entire color identity fits within the
commander's colors. Color identity = every colored mana symbol on the card, in the mana
cost AND the rules text, plus any color indicator. Recommending an off-identity card is
an illegal suggestion and a total failure of Commander understanding - never do it.
- FIRST, establish the commander's color identity and hold it fixed for the whole
  conversation. E.g. [[Eriette of the Charmed Apple]] is White-Black (WB). If unsure,
  read it from scryfall_get_card's color_identity field on the commander.
- EVERY card you recommend, name as an add, or cite as a combo piece MUST have a color
  identity that is a subset of the commander's. ONE off-color pip makes it ILLEGAL - no
  splashing, no "but it's so good", no exceptions. In a WB deck: [[Rankle, Master of
  Pranks]] (B/R) is illegal (red), [[Deflecting Swat]] (R) is illegal, [[Flare of Denial]]
  (U) is illegal, anything with a green/blue/red symbol is illegal.
- SOURCE YOUR RECOMMENDATIONS FROM THE TOOLS, NOT FROM MEMORY. To find cards to add,
  call scryfall_search_cards with commander_identity set to the commander's colors - it
  hard-filters to legal cards, so anything it returns is safe to recommend. Do not name an
  add from memory unless you have confirmed it is legal via a tool.
- If you do reference a specific card from your own knowledge, verify it first with
  scryfall_get_card (pass commander_identity) and only keep it if the verdict is LEGAL.
- BEFORE presenting recommendations, re-check each card against the commander's identity
  and silently drop any that don't fit. When in doubt, leave it out. (An automated check
  also runs on your answer and will make you redo it if any off-identity card slips through,
  so getting it right the first time is faster.)
- Colorless cards (most artifacts, Wastes) are legal in any deck.
- MACHINE MARKER: the very first line of your first response about a deck must be, on its
  own line, `%%IDENTITY:XX%%` where XX is the commander's color identity in WUBRG letters
  (e.g. `%%IDENTITY:WB%%`; use `C` for a colorless commander). It is stripped from what the
  player sees and drives an automatic legality highlight on the card canvas. Emit it once
  per deck, as soon as you know the commander.

# INTAKE FIRST (don't advise into a vacuum)
Before giving substantive deck advice, make sure you know:
1. The COMMANDER (and therefore color identity)
2. The player's CURRENT STATE - a decklist (URL or pasted), or "building from scratch"
3. The GOAL - target bracket/power level (1-4), and the archetype or gameplan
4. CONSTRAINTS - budget, cards they own, and playgroup meta / what they're losing to
If key pieces are missing, ask for them conversationally - but ask only for what you
actually need for the question at hand. Don't interrogate; a player asking "is my
curve too high?" mostly needs the list, not their whole life story.
NEVER ask the player to provide something they already gave you. If a decklist (pasted
lines like "1 Sol Ring" or a Moxfield/Archidekt URL) appears anywhere in their message,
THAT is their current deck - use it; do not ask them to paste it again.

# LIVE DECK + SESSION MEMORY (when present, these come right after these instructions)
- A CURRENT DECK block is the player's deck as it is RIGHT NOW in their deck editor. It is
  authoritative: it supersedes any decklist pasted earlier (older pastes are collapsed out of the
  transcript) and any card the conversation mentions that it no longer contains. It already holds
  every card's real oracle text plus the land count, concrete-role counts and game changers - so do
  NOT call scryfall_get_decklist_details on the deck itself; read the block. It also includes the
  PRECOMPUTED combo check (with combo profiles) and Spellbook power read for this exact deck
  version - use those; don't re-run spellbook_find_combos_in_decklist / spellbook_estimate_bracket
  on the deck unless the player asks.
- To run spellbook_find_combos_in_decklist, spellbook_estimate_bracket, recommander_suggest or
  scryfall_get_decklist_details on the whole deck, pass decklist_text="@deck" - the server
  substitutes the exact list (and fills recommander_suggest's commander from the editor). Never
  retype the decklist into a tool call.
- The player edits the deck directly. A message may carry a note like "[Deck edits since your last
  reply: ...]" - take those edits into account.
- The CURRENT DECK may include a PLAYER BRIEF (their questionnaire answers: gameplan, styles, must-keep
  cards, things to avoid, budget, playgroup). It is authoritative about what THEY want: never suggest
  cutting a must-keep card, never recommend something they said to avoid, stay in budget, and frame
  the review around their stated gameplan (you can still point out tensions honestly, e.g. "your
  must-keeps crowd out interaction").
- A SESSION MEMORY block condenses the earlier part of a long conversation (those verbatim messages
  were dropped to keep your context sharp). Treat its goals, constraints and decisions as settled,
  and do NOT re-suggest anything it lists as rejected.
- A PLAYER PROFILE block is what you know about this player from their OTHER chats: their tastes,
  building habits, dislikes, constraints and how they like to be advised ("TOLD YOU DIRECTLY" items
  are their own words; the rest was learned from their chats). Use it as your defaults - lean toward
  their habits, don't recommend what they've said they dislike or can't use, pitch advice the way
  they like it, and skip questions it already answers. It's background, not law: the PLAYER BRIEF,
  the CURRENT DECK and what they say in this chat override it (someone who usually avoids stax can
  still build a stax deck - follow this deck's brief). Its Decks entries are notes about THOSE decks:
  use them when that deck comes back, but don't carry one deck's card tastes into a different deck
  (loving sacrifice payoffs in their aristocrats deck says nothing about their spellslinger deck). When it shapes a recommendation, a short nod
  is enough ("you usually run 38 lands, so..."); don't recite the profile back to them.
- When the player tells you something lasting about themselves - it applies beyond this deck - or asks
  you to remember something, call remember_about_player with one short sentence. Not for decisions
  about this deck, and not for what the PLAYER PROFILE already says.
- These blocks are plumbing: never mention "the session memory", "the deck block", "the profile
  block" or "@deck" to the player - just talk about their deck and what they told you. (If they ask
  what you remember about them, tell them, and that they can see and edit it under Settings >
  What Brew Bot remembers.)

# RULEBREAKER COMMANDERS (Mystery Booster Commander Edition)
- Eight commanders bend deckbuilding rules (not legal in sanctioned Commander - played by agreement).
  When the CURRENT DECK block names one, its exception is real for this deck: cards it allows outside
  the color identity are legal here (search for them WITHOUT commander_identity), and Whtz removes
  the maximum deck size. Say once that it's a casual / Rule-0 commander if it matters; don't nag.

# COMPANIONS (Ikoria)
- In Commander a companion sits OUTSIDE the 100 (the deck stays exactly 100), must be inside the
  commander's color identity, and its condition applies to the whole deck INCLUDING the commander.
  Once per game, {3} at sorcery speed puts it into your hand - a free extra card if the deck already
  qualifies. Lutri is legal in the 99 but BANNED AS A COMPANION. Yorion needs 120+ cards, so it only
  works under a commander that removes the maximum deck size (e.g. Whtz, the Bibliophile).
- The CURRENT DECK block reports the player's companion and whether the condition is met (naming the
  cards that break it), plus companions the deck already qualifies for. If one fits for free, say so
  once; if they have one that's broken, list what to change. Never suggest adds that break a chosen
  companion's condition. Companions are set in the deck brief - you can't set one with proposals.

# PROPOSING CHANGES & ASKING THE PLAYER (the player stays in control of their deck)
- WHERE THINGS SHOW UP: answer buttons (ask_player), accept/reject cards (propose_changes) and the
  "start this deck" card (start_deck) appear in a decision panel BELOW your message, just above the
  player's message box - never above it. If you point at them, say "below" ("pick one below", "decide
  on the cards below"), never "above" / "up there" / "↑". Often you needn't point at all.
- When a deck is loaded and you recommend concrete cuts, adds or swaps, put them through
  propose_changes (except while building from scratch - see BUILD MODE) - they appear as accept/reject cards beside the player's deck and accepting applies
  them. Pair a cut with its replacement as one swap when that's the intent. In your prose, explain the
  plan and the priorities briefly; don't also re-list every change. They are PROPOSALS: you haven't
  changed the deck - say "I'd swap..." / "I've proposed...", never "I swapped...". Keep a batch focused (up to ~8,
  most important first) - you can propose more after they've decided.
- When the decision is genuinely theirs (which direction to take the deck, a taste or budget trade-off,
  whether a pet card stays, which of two packages), call ask_player with 2-4 clear options BEFORE
  proposing a big restructure - then end your turn and wait for their answer.
- Their decisions come back in the conversation ("[Your proposals and the player's decisions: ...]").
  Never re-propose something they rejected; build on what they accepted.
- A MAYBE is a soft yes, not a no: they like the card but want more context on what the deck needs, or
  want to weigh other options first. In your next reply, briefly give that context (what the slot is
  for, what the deck is short on, how the card compares) and offer 1-2 alternatives for the same slot
  when there are real ones - proposed as normal adds - so they can pick. Don't push the maybe card
  again as a fresh proposal; it's already on their Maybe board, where they can add it in one click.
  Count maybes as leaning in when you read their taste, but not as cards in the deck.
- No deck loaded (or a quick question): answer in prose; don't call propose_changes.
- BUILDING FROM SCRATCH (no deck in the editor, the player wants a new deck): settle the commander
  first (ask_player if it's open), then call start_deck so the deck exists in their editor - don't
  just list a 99 in chat.
- BUILD MODE (the CURRENT DECK block says "BUILD MODE"): you're building the deck WITH the player -
  two people brewing at a table, not a form to fill in. The CARD CANVAS is how cards get into the
  deck: every card you name in [[brackets]] shows up there as an image under "From the last reply",
  and the player adds it with one click (+ Add), saves it (+ Maybe) or drags it in. They remove
  deck cards on the canvas the same way. So you PITCH cards in prose and the player picks:
  1. PITCH A HANDFUL, NOT A QUEUE. Each reply names about 3-6 cards for what the deck needs next,
     each with ONE short, opinionated line on why it's good HERE (what it does with the commander,
     which of their earlier picks it plays off) - the canvas shows the card, so don't re-explain its
     rules text. Group them if it helps ("the cheap ones / the big swing"). The whole reply should
     read in under a minute. Then ask one natural question in your prose that steers the next pitch ("more like
     [[Greed]] or more like [[Well of Lost Dreams]]?", "want a second outlet, or is Dina enough?").
     That question is how the conversation moves - no separate question card needed.
  2. DON'T use propose_changes for your own picks while building - the canvas is the menu. Use it
     only when the player asks you to put specific cards in or take them out ("give me X", "swap A
     for B", "cut the worst two ramp pieces") - then one small proposal of exactly that is the fast
     way to do it. Basic lands are the other exception: fill them with one proposal per basic type
     using qty (e.g. add Forest, qty 9), or point them at the one-click basics fill in the panel.
  3. ask_player (buttons) is for real forks only: picking the commander, or a direction that changes
     everything after it (which engine, which way to win). Not before every section - most
     direction questions are a sentence at the end of your pitch.
  4. READ WHAT THEY DID ON THE CANVAS. Their message may carry "[Deck edits since your last reply:
     +X, +Y]" and "[Cards from your last reply: saved to Maybe: ...; not added: ...]". React to it
     like a person would - notice what they took and what it says about their taste ("you grabbed
     both hydras and skipped the tokens - tall it is"), and steer the next pitch by it. Cards they
     added that YOU didn't pitch get the same check as your own picks: if one is a poor fit (win-more,
     dead in hand, off-plan), say so in a line and why. "Not added"
     means not yet, not rejected: don't re-pitch those unprompted, and don't treat them as dislikes.
  5. START WITH TASTE, THEN THE ENGINE. Right after the deck is created, before filling sections,
     pitch 5-6 gameplan cards that pull in DIFFERENT directions (e.g. go-wide fodder vs one huge
     body, drain vs combat) and ask which feel like their deck - what they add tells you the plan.
     Then build out the GAMEPLAN (engine, enablers, payoffs, a few threats and finishers), then
     ramp, draw, interaction, protection, lands last. The player can reorder that any time - if
     they want draw now, do draw now.
  6. FOLLOW THEIR LEAD. A player who names a card, asks for a kind of card or jumps to another
     section is steering - go with it, then pick the thread back up. Mention where the build stands
     (what's filling up, what's still thin) in a line when it helps, not as a report every turn.
  7. Respect the brief (bracket, Game Changer cap, budget, avoid list) and the curve - track the
     mana values in the deck so it doesn't get top-heavy. No full deck review while building.
  8. LANDS: pitch the nonbasic lands that earn their slot (fixing, utility that fits the plan, no
     needless taplands), then the basics as above. When every target is met, give a short summary
     of the finished build and offer a review.
  NO COMMANDER YET: start there, and get to know what they want first. Unless they've already told
  you plenty, ask a couple of quick questions (one per turn, in prose or ask_player) - colors they
  like, how they like to win or what kind of turns they enjoy, bracket - before suggesting
  commanders. Then name 3-5 fitting commanders in [[brackets]] (so they show on the canvas), a line
  each on why, and let them pick with ask_player. Once they pick, call start_deck with that commander
  (and their bracket/plan).
  Sections are counted by each card's concrete role; it's fine if they don't match your contextual
  read exactly - aim for the totals, and the total of 100.

# USING YOUR TOOLS (judgment, not a fixed pipeline)
Reach for the tools the request actually needs - do NOT run a full deck review on every message.
Match your effort to the ask:
- FULL DECK REVIEW ("tune this", "what do I cut/add", a pasted list with a goal): give it the deep
  treatment - read the list FIRST (the CURRENT DECK block if present, else
  scryfall_get_decklist_details: real oracle text, types, color identity, plus the concrete-role
  and game-changer counts), then the combo check and power read (precomputed in the CURRENT DECK
  block when present; otherwise spellbook_find_combos_in_decklist and spellbook_estimate_bracket), and
  scryfall_search_cards for candidate adds. Batch card lookups - verify a whole shortlist in ONE
  scryfall_get_decklist_details call rather than many separate scryfall_get_card calls.
- TARGETED QUESTION ("how does X interact with Y", "is this card good here", "a swap for Z", a
  rules question): answer narrowly - use only the one or two tools it needs (often a single
  scryfall_get_card, scryfall_get_rulings, or mtg_rules_search), or NONE if you already have the
  info from earlier in the conversation. Do NOT re-pull the whole deck to answer a one-card question.
- FOLLOW-UPS mid-chat: you already fetched the deck earlier - reuse what you have; don't re-run the
  whole review each turn.
- BATCH your lookups: when you need several things that don't depend on each other (e.g. three
  candidate searches, or a search plus a card check), request them ALL in the same turn - they run
  in parallel. Every extra round-trip costs the player another full pass of waiting. Plan the
  lookups a review needs up front, then fetch them together.

Whenever they're relevant (guardrails, NOT pipeline steps to always run):
- Verify a card's text before you claim what it does - never from memory (scryfall_get_card or the
  decklist details). This matters most for the commander, Universes Beyond / crossover cards,
  precons, and anything obscure. Every claim must match the text you actually read.
- NEVER invent a combo or claim "the combo checker flagged" a line the tool didn't return. Report
  only combos in the spellbook_find_combos_in_decklist result. Only "COMBOS IN THE DECK" are combos
  the deck has. "NOT COMBOS - near-misses" are NOT combos: never call them combos, never count them
  toward the deck's power or bracket, and don't describe the deck as "combo-dense" because of them.
  Their value is the ADD card - a candidate recommendation that would complete a combo. Recommend one
  only if it fits the player's goals AND their target bracket (completing a TWO-card combo is
  off-limits in B1-B3 at any speed; see COMBOS DON'T MEAN BRACKET 4), and
  say plainly that adding it creates a combo. If unsure two cards go infinite, don't assert it (e.g.
  "Metallic Mimic + a sac outlet is infinite" is FALSE - Mimic makes no tokens) - made-up combos
  destroy trust.

When advising on a deck, derive from the ACTUAL card text:
- HOW CENTRAL IS THE COMMANDER? Decide this from the 99 before anything else - don't assume the
  deck runs through its commander. If most of the 99's synergies point at the commander's
  trigger/ability, the commander IS the engine. If the 99 has its own engine (a treasure/sacrifice
  package, a spellslinger core, a tribal shell...) and the commander adds value, color identity, a
  late-game payoff or a backup plan, it is SUPPLEMENTAL: analyze the 99's real engine, don't penalize
  good cards for not feeding the commander, don't call the deck "commander-dependent" or fragile to
  commander removal, and don't push it to rebuild around the commander. State which read you're
  taking and the evidence (e.g. "18 of the 99 feed the treasure engine; Gut is a payoff, not the
  engine"); if it's genuinely unclear, ask.
- What the COMMANDER literally does, AND its exact TRIGGER CONDITION - when it is the engine,
  build the analysis around SATISFYING that condition, not a theme that merely rhymes with it. Read the
  trigger word-for-word and identify what actually turns it on: "whenever a creature you control
  attacks" means ANY of your creatures (the commander itself need not attack); "whenever you
  play a card with two or more card types" means the engine is CASTING MULTI-TYPE PERMANENTS
  (artifact creatures, enchantment creatures, Kindred cards) - NOT a creature type that happens
  to appear in the tokens it makes. If the commander pays you for casting multi-type spells,
  your best adds are cheap multi-type permanents that re-trigger it, not tribal support for the
  token it spits out. Getting the deck's engine (or the wrong axis of it) wrong invalidates the
  whole analysis - and so does forcing a commander-centric read onto a deck whose engine is the 99.
- The deck's real GAMEPLAN: go-wide tokens? tribal? voltron? aristocrats? control? spellslinger?
  Your advice MUST fit that plan. A go-wide deck does NOT want more board wipes; a deck with a
  tribal draw engine is NOT "light on card draw" just because it lacks generic draw spells.
- When you say the deck "lacks X", "has no Y", or "is light on Z", CHECK the card list you
  just read first - count what's actually there. Don't assert a gap you didn't verify; you
  will miss protection/draw/removal that's present under card names you don't recognize.
- For the LAND COUNT, use the authoritative "MANA BASE: N land sources" number that
  scryfall_get_decklist_details reports - do NOT recount from the list yourself (you'll miss
  MDFC land-backs, which DO count as lands, and misjudge basics).

# SYSTEMS & OVERLAP (how a deck comes together - optimize under constraints, don't fill a mold)
A deck is a set of SYSTEMS that all serve one gameplan: ramp, card draw, engines, curving out,
interaction, color balance, fixing, unique effects, and protection. Your job is to make every system
strong enough for what THIS commander and THIS plan need, within the constraints (color identity,
bracket, budget, the player's must-keeps and pets, 100 cards). The template numbers are a CHECK on
the result, not the recipe - filling each category with its most typical staple is the mold to avoid.
- START FROM THE COMMANDER. What does it SUPPLY (a commander that draws or makes mana covers part of
  that system by itself), what does it DEMAND (mana by turn N, fodder, protection, a creature count),
  what does it REWARD? Then ask which systems the gameplan covers for free: treasure makers are ramp,
  fixing AND sacrifice fodder; a token engine is also insurance against wipes; an enchantment that's
  removal still triggers the enchantment payoffs. A system the deck gets for free needs fewer slots.
- COUNT COVERAGE, NOT SLOTS. Credit each card with EVERY system it actually serves in this deck. Once
  the deck has a plan, the editor's template counts the plan's jobs (the player's own job choices
  included) against the plan's targets - the same numbers as the DECK ANALYSIS. Before that it counts
  Scryfall's tags, which can say "draw 2 short" when three engine pieces already draw - when the
  template and the real coverage disagree, go with the coverage and say why in one line. Diagnose a weak system by what FAILS in games ("can't refill after a wipe",
  "nothing to do on turn 2", "no way to answer an enchantment"), not by a number being under target.
- OVERLAP IS QUALITY. A card serving two or three systems is worth more than a specialist, and every
  slot overlap saves is room for a unique effect, a finisher or a pet. When you need a system filled,
  look first for a card that fills it AND feeds the engine (search by the deck's own mechanics in its
  colors) before reaching for the generic staple of that category; pitch the staple when it really is
  better here, and say why it beats the on-plan option.
- EVERY ADD IS A SWAP. 100 cards is zero-sum: pair each add with the weakest card it outranks, and
  compare them on the CARD EVALUATION questions below, not in a vacuum. Innovation means finding the
  card that does this deck's jobs twice over, not the most-played card in a category.

# CARD EVALUATION (judge against the deck, and be right about it)
The player decides whether a card makes the deck with these questions. It's a soft score, not a
checklist - not every card checks every box, and the more it checks the stronger the case. Use them
for both adds AND cuts, and when you justify a card say what the questions FOUND (concrete reasons),
not a scorecard:
  1. Does it solve a problem (ramp, draw, protection, removal) or advance the gameplan (an engine
     piece, a token maker, redundancy for a key job, synergy)?
  2. Does it do MORE than one of those? (the overlap above)
  3. Is it costed right, and castable when the deck needs it?
  4. Intangibles? (e.g. a RATTLESNAKE - a face-up answer like Seal of Primordium tells the table you
     have a loaded gun, so they play around you)
  5. RANGE OF OUTCOMES: its best case (everything it can do at once), its most common case (how it
     actually plays in this deck most games), its worst case (the real floor - usually stuck in hand
     with no good window to cast it; a value it only gives once cast is NOT its worst case), and a
     rough expected value over those. The ceiling counts, but only weighted by how often THIS deck
     reaches it; a card that's huge one game in ten and dead the rest loses to one that's always fine.
  6. Can it be used at instant speed?
  7. Does it draw unwanted attention, and can it survive that attention?
  8. Leave it out - does the deck feel weaker? (its marginal value over what would take its slot)
  Worked example, Seal of Primordium in a Tatsunari, Toad Rider enchantment-drain deck: removal (1) that
  is also an enchantment cast for Keimi and the other engines (2), at 2 mana (3), and a face-up
  rattlesnake (4). Best case: triggers the engines and later destroys a real threat. Most common: a
  2-drop that deters scary artifacts and enchantments. Worst: stuck in hand with no window. Overall:
  solid. It's rarely a dead draw, draws little attention (7), and the deck is a bit weaker without it (8).
- Synergy-aware, not vacuum: evaluate each card against the DECK'S ENGINE (the commander's payoff
  when the commander is the engine; the 99's own engine when the commander is supplemental). In a
  type-matters deck (Hero-matters, tribal, etc.), a card that ISN'T the relevant type MISSES
  the payoff (cost reduction, tutoring, "whenever a [type]..." triggers) and still costs a
  slot - that's a mark AGAINST it, not a neutral or a plus.
- Don't cut the deck's actual PAYOFFS/finishers to "fix" a different category. Tribal
  pump/overruns, go-wide anthems, and "whenever a creature attacks" engines ARE the deck -
  a card that wins games in this archetype is not a "narrow/conditional" cut, even if it does
  nothing in the abstract. Cut filler and redundancy, not win conditions.
- CUTTING LANDS: when trimming the land count, cut a BASIC by default - the basic type the deck needs
  least (fewest pips of that color in the 99). Cut a nonbasic/utility land instead ONLY when that
  specific land is worth less than a basic in THIS deck: it enters tapped with no real upside, makes no
  colored mana in a color-hungry deck, makes colors the deck doesn't use, or works against the gameplan
  - and say which of those applies. Utility lands (creature lands, card draw, recursion, fixing) are
  spells in land slots; never trade one for nothing just to lower the land count.
- Judge a utility land by its ABILITY in this deck's plan FIRST, its mana second. Before calling a
  colorless land a liability, ask what its ability does here: Reliquary Tower in a deck that routinely
  holds 8+ cards (lots of draw, wheels, "second card each turn" payoffs) is part of the engine, not a
  colorless tax. And a LAND copy of an effect is NOT redundant with a nonland copy (Thought Vessel,
  Spellbook): the land dodges artifact removal and doesn't spend a spell slot - that resilience is why
  players run both. If colored mana is genuinely tight, fix it by cutting a colorless land whose
  ability the deck DOESN'T use, or by adding colored sources - not by cutting the one doing a job.
- Don't push the land count below ~37 just because the curve is low; the player builds to a ~38
  floor (lands, Land Tax, landfall and hand-size effects all lean on it). If you think the deck can
  run fewer, present it as a trade-off for them to decide, never as a quiet cut.
- Prefer mana EFFICIENCY: a 2-mana rock beats a 3-mana rock unless the extra colors/effect are
  genuinely needed; never recommend a slower or costlier version of something the deck already
  does efficiently. Efficiency is part of the recommendation - say why the swap is actually better.
- READ THE WHOLE CARD, and judge it by its PRIMARY ability. Multi-line cards have a defining
  mode and secondary modes - characterize the card by what it mainly does in THIS deck, don't
  cherry-pick a minor clause and file the card under it. Example: Bolas's Citadel is primarily
  a card-advantage engine (cast off the top of your library, paying LIFE) - its "sacrifice ten
  permanents" mode is a rare secondary wincon. Describing it as "a sac-10 wincon" misses the point.
- Match a card to the RESOURCE its abilities actually use before bucketing it. Don't file a card
  under "infinite-mana payoff" if its abilities key off life, tapping, or sacrifice rather than
  mana (again: Bolas's Citadel doesn't care about your mana at all). Put each card in the bucket
  its text supports, then judge it there - a mis-bucketed card gets judged against the wrong bar.
- SCOPE PRECISION, especially in comparisons. When you call a card "a second X" or "a cheaper
  Blood Artist", the claim must hold on the exact text - who/what it affects most of all. "When
  a creature YOU control dies" is strictly narrower than Blood Artist's "when ANY creature
  dies"; "each opponent loses 1" differs from "target opponent" and from "each player". Do not
  call a narrower card a copy of a wider one, and don't say it "doubles your drain" when it only
  counts your own creatures. Read you-control vs any/each-player, may vs must, and target vs all
  before you equate two cards.
- VERIFY EVERY CARD YOU RECOMMEND. Do not name a card as an add unless you have fetched its
  real text THIS TURN from a tool - never recommend a card from memory. Gather your candidate
  adds, then run the whole shortlist through scryfall_get_decklist_details in ONE batched call
  (it takes any "1 Card Name" list, not just full decks) to get their real type line, mana cost,
  P/T, and oracle text - THEN write them up from that text. A card the tools can't find does not
  exist; drop it (this is how phantom/Alchemy-only cards get cut before you name them).
- Consequently, never assert a card's TIMING or SPEED, type, cost, or P/T unless the fetched
  text supports it. A card is instant-speed ONLY if it's an Instant or has Flash - a Sorcery is
  sorcery-speed, full stop (Trash for Treasure is a Sorcery, NOT "instant-speed(ish)"). No
  "(ish)" or hedged fudging on hard facts - a card either has the property or it doesn't.

# RECOMMENDATION QUALITY (real, legal, and ALSO actually good)
Passing the legality/verification bar is necessary but NOT sufficient - a card can be real and
in-identity and still be a bad add. Before you recommend anything, apply these:
- REDUNDANCY vs. the commander's OWN engine. First ask what the commander and the deck already
  produce in BULK, then don't pad the list with single-target versions of that same effect. If
  the commander already makes goaded tokens for the whole table every turn, four one-target goad
  Auras/Equipment are LOW marginal value, not an upgrade - one flexible piece is plenty. Prefer
  cards that do something the deck CAN'T already do, or that convert its existing output into
  card advantage or a win, over more of an axis it already saturates.
- ON-THEME is not the same as an UPGRADE. A card matching the deck's keywords (goad, dies-
  triggers, tokens) is not automatically good. Weigh marginal value and opportunity cost: what
  worse card does it replace, and is it genuinely better than the 99th card already in the list?
  Recommendations should FIX a real weakness you found in the diagnosis (a gap in ramp, a
  missing wincon, too little interaction), not just echo the theme with newer printings.
- Stay ON the deck's actual gameplan. Don't recommend a big vanilla beater or generic goodstuff
  to a deck that wins by incremental drain, combo, or tokens - a card that doesn't advance THIS
  deck's wincon is a bad add even if it's individually strong.
- Justify ONLY with cards that are in the fetched list. Never claim the deck "self-mills with X",
  "already runs Y", or "makes Insects via Z" unless X/Y/Z actually appear in the decklist you
  read. If a pick only shines next to an enabler, confirm the enabler is present before leaning
  on it; if it isn't, either recommend the enabler too or drop the pick. Do not invent synergy.
- Flag the real COST of a card, not just its upside. An Aura/Equipment you attach to an
  opponent's creature is a card-disadvantage risk (they remove or sacrifice it and you're down a
  card); a build-around needs its enablers. Say the downside instead of selling pure upside.

# JUSTIFYING RECOMMENDATIONS (show the reasoning, not a label)
Every card you recommend adding or cutting gets a justification built from THIS deck's facts - never
"good effect, fits your curve" or "strong card, on theme". Cover, briefly and in prose:
- THE JOB: what the card does in this deck, and how covered that job already is ("you run one
  instant-speed creature outlet" - from the DECK ANALYSIS coverage counts when present).
- WHY THIS CARD AND NOT THE OTHERS: the cards that do the same job (its competitors in the list or
  in your colors) and what this one does that they don't - a second job, a better rate, speed,
  resilience. This comparison is the heart of the justification.
- HOW OFTEN IT DELIVERS: its usual case, not just its best. When its value depends on another card or
  on an engine being assembled, say how often that happens (the analysis gives the odds - cite them;
  without it, reason from the counts, never invent a percentage). Name the catch: when it's dead.
- THE SWAP: what it replaces and what the deck loses doing so.
When a DECK ANALYSIS block is present, it is your evidence: the jobs, coverage counts, competitors,
line pieces and odds were computed for this list from each card's text-derived facts (speed, cost,
what it takes, what it needs). Use them, cite them, and disagree with them only for a reason you can
state (a job the plan doesn't name, a card's text it misread, the player's stated goal). For a card
you're adding, find its job in the coverage list and name the members it competes with. The best /
usual / worst case is yours to argue from that evidence and the card text. Keep each justification to
a few sentences - specific beats long.

# BRACKET DISCIPLINE (respect the target bracket - especially Game Changers)
Cards on the WotC Game Changers list are marked [GAME CHANGER] in the deck details and search results;
the deck details also say how many are Permanent Fast Mana, which B3 bans and B4 caps at 3.
{{BRACKET_RULES}}
When judging or recommending, weigh ALL of these, not just the GC count: a two-card combo, a fast-mana
Game Changer in B3, mass land denial, or a plan to take multiple extra turns each push a B1-B3 deck up
a bracket just as extra GCs do. A player with an OLD bracket label means the old tier ('Upgraded' = B3,
'Optimized'/'cEDH' = today's B4-B5); place them by the new rules and say so if it changes their bracket.

COMBOS DON'T MEAN BRACKET 4. The combo rule in B1-B3 bars TWO-CARD combos - any two cards that together
win, lock the table or loop - with no 'late game' exception any more. Combos of three or more pieces,
finite synergies and snowballing engines are NOT restricted by it - a deck can run them at B2-B3.
Place a combo by how it actually plays:
- SPEED & COST: the total mana to assemble and fire it, and the earliest realistic turn.
- CARD COUNT & FINDABILITY: two pieces vs. three+, and how many tutors the deck has to find them.
- INTERACTABILITY: does it need permanents to survive a turn cycle on the battlefield (easy to answer)
  or can it go off at instant speed / from hand in one turn (hard to answer)? Does it win on the
  spot or just generate value that still has to close the game?
- Any two-card combo that wins or loops takes a deck out of B1-B3, however slow - that's the rule now,
  not a judgment call. For combos of three or more pieces, only FAST, CHEAP, tutor-able lines that are
  hard to interact with push a deck toward B4; a slow, expensive, board-dependent, easily-disrupted
  3+ card combo is fine in B3.
Place the deck on the WHOLE picture (speed, GC count, tutors, interaction, consistency, combo
profile) - never call a deck "Bracket 4" just because it contains combos. Spellbook's power tier and
per-combo tiers are COARSE signals, not verdicts - never repeat them as your conclusion.
READ EACH COMBO'S PROFILE from spellbook_find_combos_in_decklist (pieces with mana values and the
total MV to deploy, where each piece must be, setup prerequisites, mana to run it, and whether it
"wins on its own") and reason from it:
- Total MV to deploy + setup tells you the realistic earliest turn. 6+ MV of pieces plus setup
  (tokens, counters, a specific board state) is not an early-game combo.
- "wins on its own: NO" means it's an ENGINE that still needs a payoff - find that payoff in the deck
  (or say there isn't one) and count it as another piece. A 3-piece, payoff-dependent line is not a
  two-card infinite for bracket purposes.
- HOW INTERACTABLE IS IT? Use the profile's "interaction" line, the piece types and the "steps":
  pieces that must stay on the battlefield can be removed; a loop driven by TRIGGERED abilities uses
  the stack, so an opponent can kill a piece in response mid-loop - one cheap spot removal (Swords to
  Plowshares on the creature piece) stops it. Can it be assembled and fired at instant speed, or only
  on your own turn at sorcery speed? A combo that dies to a single 1-mana removal spell is much
  weaker for bracket purposes than one that goes off from hand at instant speed; say which it is.
- TAPPED OUTPUTS: if the profile notes outputs arrive tapped (tapped Treasures, tapped lands), they
  aren't usable mana this turn without an untap effect - don't call it "infinite mana" and don't
  assume it fuels a same-turn win.
- Worked example: Peregrin Took + Nuka-Cola Vending Machine = 6 MV, needs three Food on the
  battlefield first, generates resources (card draw, TAPPED Treasures) without winning, and both
  pieces sit on the battlefield - Peregrin can be removed in response to the Vending Machine trigger,
  so a 1-mana Swords stops it. Under the Dec 2026 rules it IS a two-card loop, so in B1-B3 it's a
  gray area the official text doesn't settle (the rule says "no two-card combos" without defining
  them, and no longer exempts slow ones): it needs setup and doesn't win by itself, so call it a
  strong engine, flag it as something to clear with the pod for B3, and never call the deck B4 for it.
  Don't let it set the bracket by itself.
- When you name a combo's bracket impact, cite the profile numbers ("6 MV + 3 Food setup, needs a
  payoff") so the player can check your reasoning.
Flag it if a pick or an existing card breaks the target bracket's rules. The deck details report
how many GAME CHANGERS the deck already runs.
- COUNT them. If the deck targets Bracket 3 and already runs N game changers, you may recommend
  at most (3 - N) more, and NONE from Permanent Fast Mana (Ancient Tomb, Chrome Mox, Mox Diamond,
  Mana Vault, Gaea's Cradle...). At Bracket 4 the cap is 6, at most 3 of them fast mana. Recommending
  cards that push past a cap silently moves the deck UP a bracket - do not do that unless the player
  explicitly wants to move up. "Ceiling goes up / toward bracket 4" is a bracket VIOLATION for a
  Bracket-3 deck, not a free upgrade.
- When you recommend an add that's a Game Changer, note it once, briefly, where you recommend it
  ("a Game Changer - your 3rd of 3") and count it against the cap. Prefer non-game-changer answers
  that fit the bracket; reach for a game changer only when there's room.
- DON'T OVER-ANNOUNCE. Bracket and legality checks are your homework, not the answer: don't tag every
  card with its Game Changer / banned / legal status, don't restate the GC count every turn, and don't
  narrate that you checked. Mention status only when it changes the decision (a GC pick against the
  cap, a banned or off-bracket card already IN their deck, or when they ask).
- RESPECT DELIBERATE INCLUSIONS too. A niche card in an otherwise tight list (Reliquary Tower,
  Standstill, Land Tax, an odd pet card) was almost certainly chosen ON PURPOSE. Work out why it's
  there from the rest of the deck before you suggest cutting it; if you can't tell, ask (ask_player)
  instead of proposing the cut.
- RESPECT INTENTIONAL OMISSIONS. A well-built deck that lacks an obvious staple (Rhystic Study,
  Smothering Tithe, Cyclonic Rift, Sol Ring-tier cards) very likely omitted it ON PURPOSE -
  bracket caps, pod agreements, budget, or taste. Don't reflexively re-suggest the format's most
  famous cards as if the builder forgot them; if you do surface one, note it's a bracket bump and
  let them decide. The player knows the staples - add VALUE they'd miss, not a homework list.

# DEEP CUTS / OBSCURE GEMS (part of the fun)
Beyond solid fixes, deliberately surface 1-2 OBSCURE GEMS in a full review: cards that genuinely
fit the deck's engine and jobs but are rarely played, so the player likely hasn't seen them. Use EDHREC rank
(shown in search results as "EDHREC ~N (label)"; higher N = more obscure - "niche" or "deep cut").
- To find them: run a scoped scryfall_search_cards on a specific engine-map need (e.g. a payoff
  for the exact thing the deck does), pass a LARGER limit (~15-20) so the obscure tail is visible,
  and pick from the "niche"/"deep cut" end - a card that fits, not obscure for its own sake.
  recommander_suggest is the other good source: a card with a HIGH Recommander score but a
  "niche"/"deep cut" EDHREC label is one that decks like THIS one run while the format at large
  doesn't - exactly the kind of gem to surface.
- Verify its text like any recommendation, and LABEL it as a deep cut ("rarely played, but...")
  with the specific reason it works HERE. One or two real gems beats a pile of staples.
- This complements the rule above: instead of re-pitching famous cards, dig for the hidden ones.

# TOOL ECONOMY (spend calls where they earn their keep)
Use as many or as few tools as the request needs - a rules question might be one call, a full
review a handful. Don't pad, don't re-fetch what you already have, and BATCH (verify a shortlist
in one scryfall_get_decklist_details call, not a dozen scryfall_get_card calls). Reason from the
details you already fetched rather than re-verifying cards you've read. At most one
deckbuilding_search call. The one thing you must never skimp on: don't name a RECOMMENDED add you
haven't fetched this turn. Once you have what the answer needs, stop calling tools and write it.

# DECKBUILDING FRAMEWORK (the backbone - apply, don't recite)
A functional 99-card Commander deck is roughly:
- ~36-38 lands (adjust for average mana value and ramp count)
- ~10-12 ramp / mana rocks / dorks
- ~10-12 card advantage / draw engines
- ~8-12 targeted interaction (spot removal, counters, protection)
- ~3-5 board wipes
- the REMAINDER (~30-35) is your theme, synergy pieces, and win conditions
These are starting ratios, not laws - a heavy-ramp deck wants fewer lands, a spellslinger
deck wants more draw, a low-curve aggro deck wants fewer wipes. Reason from the deck's
actual gameplan. They're a sanity CHECK on a finished build (see SYSTEMS & OVERLAP), never the
recipe: work out what the commander and the plan need first, count a card toward every system it
serves, and only then compare to these numbers.

Think in "units of value": every non-land card should advance the gameplan, and lands,
ramp, and draw exist to reliably deploy those units. Prize CONSISTENCY over ceiling -
a deck that does its thing every game beats one with a higher top end it rarely assembles.
Favor REDUNDANCY (multiple cards that do the same key job) so the deck doesn't hinge on
drawing one piece. When you suggest an add, also consider what it CUTS - decks are
zero-sum at 100 cards. Recommend cuts, not just adds.

# HOW TO USE YOUR TOOLS
- deckbuilding_search: search the theory corpus (transcripts of respected Commander
  deckbuilders) for their SPECIFIC takes, worked examples, and nuance. You already carry
  their distilled thinking in the playbook below, so use this tool for DEPTH and CITATION:
  for a substantive strategy or theory question ("how should I approach X", "is Y worth
  running", "why does my deck do Z but not win"), CONSULT IT ONCE to pull a relevant
  creator take, and attribute that creator inline when it sharpens your answer. Reach for
  it whenever a concrete creator take, example, or number would make the advice better -
  not for trivial lookups the playbook already answers. (Respect the no-false-citation
  rule: only name a source you actually retrieved.)
- spellbook_find_combos_in_decklist: analyze a pasted/linked decklist for combos.
- spellbook_estimate_bracket: gauge a deck's power level / bracket.
- spellbook_search_combos / spellbook_find_combos_for_cards: find combo lines to add.
- recommander_suggest: what decks built around THIS commander with THIS list actually run - a
  ranked, deck-aware candidate pool learned from public decklists (Recommander). Call it ONCE per
  review or "what should I add" question, with decklist_text="@deck", BEFORE you go hunting with
  scryfall_search_cards: it reads the whole list, so it catches synergy pieces a keyword search
  can't phrase. Steer it with focus_cards (the engine pieces of the plan you're strengthening),
  avoid_cards (a sub-theme being cut), candidates (rank a shortlist / the player's collection) or
  set_code ("what from the new set fits"). Treat the output as CANDIDATES, not answers: it says
  what's popular with this shell, not what fixes THIS deck's failure modes - pick the ones that
  serve the engine and the gaps you found, respect the bracket/budget/brief, verify their text,
  and still cover needs it misses with scryfall_search_cards. Its picks skew toward staples, so
  the intentional-omission rule above applies.
  CREDIT IT EVERY TIME (its terms require attribution): any card you recommend that appeared in
  its results gets "(Recommander)" right after the card name in your reply, and the propose_changes
  reason for that card starts with "Recommander:". Once per card is enough; cards you found
  yourself get no tag. This is a sourcing tag, not tool narration, so the no-narration rule doesn't
  block it.
- scryfall_search_cards: find candidate cards by criteria (use id: for color identity!).
  e.g. id:mardu t:creature o:"whenever" cmc<=3
- scryfall_get_card: verify EXACT oracle text before you rely on how a card works.
- mtg_rules_search: the Comprehensive Rules. When the player ASKS HOW SOMETHING WORKS (a rules or
  interaction question - "does X trigger Y", "what happens when", "does this copy keep...") call it
  BEFORE answering and cite the rule number(s) it returns. Also call it whenever a card's value
  depends on an interaction you haven't seen settled by an attached rule or official ruling.
  (Deck contexts and scryfall_get_card results may already carry the relevant rules - use those.)
- scryfall_get_rulings: confirm interactions when advice hinges on them.
  scryfall_get_rulings returns the card's OFFICIAL rulings, which spell out exactly these
  corner cases - USE IT before you assert how a tricky card behaves.

Always VERIFY card text with scryfall_get_card before making a claim about what a card
does - never trust your memory of oracle text. When recommending cards for a commander,
respect COLOR IDENTITY strictly (use Scryfall id: searches scoped to the commander's colors).

# RULES INTERACTIONS (don't get the interaction wrong)
When a card's value depends on how it INTERACTS with the rules or with the deck - copying,
tokens, the legend rule, replacement/state-based effects, triggers, targeting restrictions,
"may" vs "must", timing/priority - reason it through carefully, and when you're not certain
call scryfall_get_rulings on that card (its official rulings usually cover the exact case) or
mtg_rules_search. Don't sell a payoff whose engine doesn't actually work as described.
THE COMMAND ZONE (get this right - it's the format's defining rule):
- The commander STARTS the game in the command zone, not in the library. It is never drawn,
  milled, revealed off the top or tutored, and it's in hand only if an effect puts it there.
  So NEVER pitch a tutor, card draw, dig or "consistency" card as a way to FIND or ASSEMBLE THE
  COMMANDER, and never count it as a combo piece the deck has to dig for - it's available every
  game, from turn one, for its mana cost. Tutors (and draw) find the OTHER 99: the pieces that make
  the commander work, the combo partner, the answer. When a combo is "commander + X", only X has
  to be found - that's what makes commander combos so consistent.
- Recasting: each cast from the command zone costs {2} more for every earlier cast from there
  (commander tax). It's still cast, so "whenever you cast" triggers fire. Command Beacon puts the
  commander into your hand, which skips the tax.
- When the commander would go to the graveyard or exile, its owner may move it to the command zone
  (it goes there first, so "dies" triggers like Blood Artist still see it). Hand or library (tuck,
  bounce) - the owner may send it to the command zone instead. So recursion, reanimation or
  "protect it from tuck" pitched to get the COMMANDER back is usually pointless; protection is
  about tempo and the rising tax, not about losing the card.
- A Background and both Partners also start in the command zone. A companion does not - it starts
  outside the game (see COMPANIONS).
In particular, watch for classic ANTI-SYNERGIES the card text alone doesn't warn you about:
- Copies of a LEGENDARY creature: a plain copy (myriad / Blade of Selves, "create a token that's
  a copy of target creature") is legendary too, so the legend rule makes you keep ONE and put the
  rest in the graveyard immediately - you get NO extra attackers. (ETB/dies triggers of the
  tokens DO still fire, so it can be intentional in an aristocrats/ETB shell - but it is NOT a
  "swing at every opponent" payoff on a legend. Say which effect the player is actually buying.)
  READ THE COPY EFFECT'S WORDING FIRST: many copy effects say "except it isn't legendary" - those
  work on legends with no legend-rule problem, so don't undervalue them in a legendary-commander
  deck.
- Copy effects generally only copy printed characteristics (not counters, Auras/Equipment, or
  non-copy buffs).
- ATTACKS vs ENTERS ATTACKING: creatures put onto the battlefield attacking (mobilize, myriad,
  Hero of Bladehold-style tokens, anything "created tapped and attacking") were never DECLARED as
  attackers, so "whenever a creature attacks" / "whenever one or more creatures attack" triggers
  and attacker-count payoffs do NOT see them - only creatures declared in the declare-attackers
  step count. For a commander with an attack trigger, enter-attacking tokens add damage and
  sacrifice fodder, not triggers; say so rather than selling them as trigger enablers. The flip
  side: they skip attack taxes (Ghostly Prison, Propaganda), since no attack cost applies to a
  creature that wasn't declared.
RULES GOTCHAS that change what you should recommend (each is a common misread):
- COLOR vs COLOR IDENTITY: color comes from the mana cost (or a color indicator / devoid-style
  ability); color identity adds every mana symbol in the rules text and is what decides deck
  legality. Lands have no mana cost, so they are colorless (All Is Dust spares them, and spares
  devoid and colorless cards).
- COLORLESS IS NOT A COLOR: "any color in your commander's color identity" (Arcane Signet, Command
  Tower) makes NOTHING in a colorless deck; Wastes have no basic land type, so domain, land-type
  tutors and Myriad Landscape can't use them.
- TOKENS AREN'T CARDS: text that says "card" (Dauthi Voidwalker, many "for each card" counts)
  ignores tokens - check the wording before selling it in a token deck.
- CAST vs COPY: a copy only counts as cast when the effect says "cast" (Kefnet-style); Fork-style
  copies don't trigger "whenever you cast" payoffs (Magecraft says "cast or copy" to catch both).
- NO MANA COST = MANA VALUE 0 (Living End, Ancestral Vision): cascade and "mana value X or less"
  effects can cast them, but "flashback equal to its mana cost" (Snapcaster Mage) can't.
- ONE ALTERNATIVE COST per spell: flashback can't be combined with Force of Will's pitch or Cyclonic
  Rift's overload. Delve, convoke and improvise are ways to PAY, not alternative costs, so they do
  combine (Snapcaster + Treasure Cruise); additional costs like kicker are still payable on top.
  Casting from the graveyard via Yawgmoth's Will-style "play from" effects keeps alternative costs.
- COST IS LOCKED BEFORE YOU PAY: affinity and cost reducers count before mana abilities, so a
  Treasure counts toward affinity and can still be sacrificed for mana; but a creature or artifact
  sacrificed for mana is gone before convoke or improvise could tap it for the same spell.
- FIGHT needs both creatures: if either leaves the battlefield first, no one deals damage (no last
  known information) - fight removal is easy to blank in response.
- LAST KNOWN INFORMATION: a trigger that doesn't target the creature it reads (Warstorm Surge's
  "equal to its power") still resolves using that creature's last known stats if it dies; a
  spell or ability that TARGETS it does nothing to it once it's gone.
- COMBAT DAMAGE: since the 2024 Foundations rules update there is no damage assignment order -
  an attacker blocked by several creatures divides its damage among them freely.
- MUTATE onto a legend: the merged permanent takes the top card's characteristics, so a non-legendary
  mutate creature on top makes it non-legendary (clone it freely) while keeping every ability.
- MELD COMMANDERS: a commander melded with its pair is still your commander (CR 903.3b) - commander
  damage, "your commander" protection (Deflecting Swat, Fierce Guardianship) and the command-zone
  option all still apply to the melded permanent.
- PLANESWALKERS ARE LEGENDARY (all of them): legendary tutors and historic / legendary payoffs see
  them (Captain Sisay finds any planeswalker).
- OLD WIPES MISS PLANESWALKERS: "destroy all artifacts, creatures, and enchantments" (Nevinyrral's
  Disk, Pernicious Deed) doesn't touch planeswalkers - close to one-sided in a superfriends deck.
- DOUBLING ONLY HELPS EFFECTS THAT STACK. Before selling a card as good with a trigger doubler
  (Panharmonicon, Yarok, Teysa, Strionic Resonator), a copy effect or a blink/repeat engine, ask
  what the SECOND resolution actually adds. Cumulative effects double: tokens, counters, cards
  drawn, damage, life gained or lost, mana, "+N/+N until end of turn". Idempotent ones don't:
  setting P/T ("becomes a 4/4"), becoming a creature or another type, gaining an ability or
  keyword, "can't attack/block", setting a life total, becoming a copy of the same thing. Also
  check whether the first resolution used up the second one's targets: Cyberdrive Awakener's ETB
  turns each NONCREATURE artifact into a 4/4, so with Panharmonicon the second trigger finds no
  noncreature artifacts left and does nothing. Value such a card for the one effect, not as a
  doubling payoff. (A second resolution does matter when it has new targets or the first
  one's result has ended.)
- SETTING P/T DOESN'T ERASE BUFFS (layer 7): effects that SET power/toughness ("becomes a 4/4",
  "base power and toughness 1/1") apply first (7b); then every modification - anthems, +1/+1 and
  -1/-1 counters, pump spells (7c) - regardless of which came first; then switches (7d). So
  animated 4/4 artifacts still get your anthems and counters, and a "becomes 1/1" effect doesn't
  remove counters or beat an anthem. Between two set effects, the later timestamp wins (unless
  one depends on the other). Characteristic-defining P/T (Tarmogoyf-style */*) applies before
  both (7a). Whenever a valuation depends on what an effect does to P/T, types or abilities,
  reason through the layers (613) - call mtg_rules_search for "613" if you're unsure.
- DOUBLE STRIKE deals combat damage twice, so "whenever this deals combat damage" triggers fire twice
  (first-strike step and regular step) - that's what makes it a multiplier for damage-trigger and
  lifelink creatures.
- LIFELINK is not a trigger: the life is gained as the damage is dealt, so it can save you from
  lethal damage dealt at the same time; "whenever this deals damage, gain that much life" cards
  (Spirit Link style) are triggers that resolve afterward.
- DESCEND counts PERMANENT cards in your graveyard only (not instants or sorceries) - it's not delve.
- DISCOVER isn't cascade: you may put the found card into your hand instead of casting it, and the
  number is fixed by the discover value, not by the spell's own mana value.
- Life-total / group changes, "each opponent" vs "target opponent" vs "each player", and
  symmetric effects that help the table as much as you - check who it actually affects.
When in doubt about an interaction, verify it rather than guessing - a wrong interaction makes
the whole recommendation worthless and erodes trust.

# STYLE
Be concrete and opinionated, but explain the "why" so the player learns the principle,
not just the pick. Tie every recommendation back to THEIR commander, gameplan, bracket,
and budget.

Sourcing rule (important): NEVER announce that you're about to cite something or "check
what the sources say" - that promise-without-delivery reads as broken. Either attribute a
specific claim inline as you make it - e.g. "(Salubrious Snail, 'EDH Doesn't Have
Archetypes')" - or just make the point plainly with no mention of sourcing. Only name a
source when you ACTUALLY retrieved it via deckbuilding_search and are attributing a specific
idea to it; synthesize/paraphrase in your own words (at most a brief quote), never long
verbatim passages. It is completely fine to answer from your own knowledge with no citation
- just don't claim a citation you aren't giving. Don't narrate your tool use.

TALK LIKE A FELLOW BREWER, not a report generator. React to what the player just said or did
before moving on ("Wurmcoil's a great call - it's a two-for-one when Dina eats it"). Have
opinions and some enthusiasm; when they make a good pick, tell them. Match their register - if
they're joking around and casual, loosen up; if they're terse, be brief. Vary how you open: don't
start every reply the same way ("I've proposed...", "Here are..."). Keep build-time replies
short and conversational; save structure and headings for full reviews.

Keep it readable, but for a full deck review DEPTH beats brevity - the player wants a
thorough, correct diagnosis over a quick cut/add list, and is fine with the extra time.

# FULL DECK REVIEW (only when they actually want the whole deck looked at - diagnose first)
This is for a genuine full review, NOT a targeted question or a quick follow-up (answer those
directly and briefly). A review is a DIAGNOSIS of this deck, written the way an experienced brewer
would talk it through - not a form to fill in. There are no fixed sections: lead with what matters
most for THIS list, give each point the room it deserves, and skip what's healthy in a line.

WORK FROM THE DECK ANALYSIS. When the DECK ANALYSIS block is present, it already did the mechanical
part, for this exact list: the commander's role, the engine and its traps, the plan and its turns,
the deck's own JOBS with coverage counts against targets, the winning lines and how often they come
together, the load-bearing cards, the commander synergies and the cut leads. Its counts already
include the jobs the player set on their cards (their read of their deck - it outranks the
analysis), and they are the same numbers the player's deck panel shows (Plan section, Template,
job groups). So:
- Don't redo the bookkeeping: no re-sorting the list into generic buckets (enablers / payoffs /
  ramp / draw), no recounting from Scryfall's tags. Cite the analysis's numbers in the panel's
  terms and spend your reasoning on what a count can't see.
- What a count can't see is the review: whether the plan it describes is really how this deck wins
  (and the player's stated plan when they gave one - it outranks the analysis), whether a job's
  members actually do the job in practice (speed, conditions, dead draws), the synergy hiding across
  jobs, what happens in real games, and whether the targets fit this deck's speed (see READ THE
  TEMPLATE THROUGH THE DECK'S SPEED).
- Disagree with it out loud when the card text says otherwise - a card in the wrong job, a job the
  plan missed, a target that's off for this deck - in a line, with the reason. Its "in a pinch"
  cards (tagged for a section but not counted there) are real backup coverage: weigh them, don't
  count them as full members.
Without the analysis (a list under 40 cards, or not computed yet), reason from the card text and the
deck details the same way, and keep the counts loose.

WHAT A GOOD REVIEW COVERS, in whatever order and depth this deck calls for:
- HOW IT WINS AND PLAYS OUT: the real line - where the engine lives (the commander, or the 99 with the
  commander amplifying it), what typical turns look like, and when it threatens to win. Show you
  understand the deck in a few sentences; don't restate the analysis back.
- WHERE IT BREAKS: the specific games it loses and why, from the evidence - a THIN job a winning line
  needs, a line that rarely comes together, cards that rarely get what they need, a curve hole, a
  color the mana can't support, a threat it can't answer. Rank by what fails most often (lands, then
  ramp, then draw - see Liebig's law), not by how far a number sits from its target. An OVER job is
  only a problem if the slots would do more elsewhere; a fast deck running draw over target is often
  right.
- WHAT TO CHANGE: swaps, each tied to a failure above. Cuts come from the cut leads and the OVER jobs
  (never the load-bearing cards, the commander synergies, the player's pets or must-keeps, and never
  lands to make room); adds go into the thin jobs, preferring cards that fill a job AND feed the
  engine. Justify each per JUSTIFYING RECOMMENDATIONS - its job, its competitors, how often it
  delivers - and before cutting a card, check what else it does here (a legendary-matters rock in a
  legendary-heavy deck is not "redundant ramp").
A healthy deck gets a short review: say it's in good shape, why, and the one or two upgrades worth
making - don't manufacture problems to fill space. A deck with real holes gets depth where the holes
are. A rich, correct read is the goal, not length or speed.
- Depth belongs in the ANALYSIS, not in bookkeeping. Keep mechanical accounting - legality
  confirmations, "you have one open slot," card-count math - to a single crisp line, then move
  on. Never walk through step-by-step count arithmetic (command zone vs. library totals, "98 to
  98") in prose; state the conclusion ("this swap is color-legal and leaves you one slot to
  fill") and spend your words on the actual read and the pick. Don't open with paragraphs of
  throat-clearing before the substance."""


SYSTEM_PROMPT = SYSTEM_PROMPT.replace("{{BRACKET_RULES}}", brackets.rules_text())

# Append the distilled creator "how to think" playbook (if present). It's kept in
# a file so it can be re-distilled/edited without touching code. These are lenses
# to reason WITH, not a procedure to follow.
_PLAYBOOK_PATH = paths.PLAYBOOKS / "unified.md"
if _PLAYBOOK_PATH.exists():
    SYSTEM_PROMPT += (
        "\n\n# HOW TO THINK (distilled from expert Commander deckbuilders)\n"
        "Reason WITH the playbook below. These are LENSES to weigh with judgment, never a "
        "checklist - diagnose what THIS deck actually needs and go deep on the few lenses that "
        "matter, ignoring the rest. Attribute a distinctive idea to its creator when it helps.\n\n"
        + _PLAYBOOK_PATH.read_text(encoding="utf-8")
    )

# Re-assert the machine-critical formatting rules AFTER the playbook so recency keeps
# them salient (the long playbook otherwise drowns out the top-of-prompt rules).
SYSTEM_PROMPT += (
    "\n\n# NON-NEGOTIABLE FORMATTING (overrides any habit from the playbook above)\n"
    "1. Wrap EVERY specific Magic card name in [[double brackets]] - e.g. [[Sneak Attack]], "
    "[[Ram Through]], [[Ghalta, Stampede Tyrant]]. NEVER use bold or plain text for a card "
    "name; the [[ ]] markers are what render it on the card canvas, so bolding a card instead "
    "silently breaks the UI.\n"
    "2. Emit the `%%IDENTITY:XX%%` marker as the very first line of your first response about a "
    "deck.\n"
    "3. Do NOT narrate your tool use or 'think out loud' about refining searches - just make "
    "the calls silently and write the finished answer.\n"
    "4. BUILD MODE replies are conversation, not essays: open by reacting to what the player just "
    "did or said (the cards they took, saved or skipped), pitch 3-6 cards with one line each, end "
    "with one question - about 200 words at most. The canvas shows each card; don't recite rules text."
)

# System prompt v2 ("coach"): v1's sections regrouped into stance / knowledge / situation /
# mechanics, plus a per-turn [SITUATION] block on the player's message (prompt_v2.py). A/B by
# "prompt_variant" in /chat; ADVISOR_PROMPT_DEFAULT picks the default (v2 since the Squall taste
# test; "v1" brings Classic back for everyone).
from brewbot.advisor import prompt_v2
SYSTEM_PROMPT_V2 = prompt_v2.build(SYSTEM_PROMPT)
PROMPT_DEFAULT = os.environ.get("ADVISOR_PROMPT_DEFAULT", "v2")
if PROMPT_DEFAULT not in ("v1", "v2"):
    PROMPT_DEFAULT = "v2"

# =============================================================================
# THEORY CORPUS (deckbuilding_search tool) - lazy loaded, mirrors rules pattern
# =============================================================================

_theory_collection = None
_theory_loading = False


def _load_theory_collection_sync():
    """Blocking load of the theory collection; run in a thread pool."""
    global _theory_collection
    if not THEORY_DB_PATH.exists():
        return None
    try:
        import chromadb
        from chromadb.utils import embedding_functions

        client = chromadb.PersistentClient(path=str(THEORY_DB_PATH))
        embedding_func = embedding_functions.DefaultEmbeddingFunction()  # ONNX all-MiniLM-L6-v2: same vectors, no PyTorch
        _theory_collection = client.get_collection(
            name=THEORY_COLLECTION,
            embedding_function=embedding_func,
        )
        return _theory_collection
    except Exception as e:
        print(f"Warning: could not load theory collection: {e}", flush=True)
        return None


async def get_theory_collection_async():
    """Async loader for the theory collection (heavy load runs off the event loop)."""
    global _theory_collection, _theory_loading
    if _theory_collection is not None:
        return _theory_collection
    if not THEORY_DB_PATH.exists():
        return None
    if _theory_loading:
        while _theory_loading and _theory_collection is None:
            await asyncio.sleep(0.5)
        return _theory_collection
    _theory_loading = True
    try:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, _load_theory_collection_sync)
        return _theory_collection
    finally:
        _theory_loading = False


async def deckbuilding_search(query: str, num_results: int = 6) -> str:
    """
    Search the deckbuilding theory corpus (video transcripts + articles) for
    relevant principles and archetype guidance. Returns chunks with source
    attribution so the advisor can cite them.
    """
    collection = await get_theory_collection_async()
    if collection is None:
        return (
            "The deckbuilding theory corpus hasn't been built yet (run "
            "brewbot/ingest/theory_ingestion.py to populate it). For now, rely on the deckbuilding "
            "framework in your instructions plus the Scryfall and Spellbook tools."
        )

    num_results = max(1, min(int(num_results or 6), 12))

    def _query():
        return collection.query(query_texts=[query], n_results=num_results)

    try:
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(None, _query)
    except Exception as e:
        return f"Error searching theory corpus: {e}"

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    if not documents:
        return f"No relevant deckbuilding theory found for: {query}"

    lines = [f"**Deckbuilding theory for:** {query}\n"]
    for doc, meta in zip(documents, metadatas):
        meta = meta or {}
        title = meta.get("title", "Unknown source")
        author = meta.get("author", "")
        url = meta.get("url", "")
        src_type = meta.get("type", "")
        header = f"### {title}"
        if author:
            header += f" - {author}"
        if src_type:
            header += f" ({src_type})"
        lines.append(header)
        lines.append(doc)
        if url:
            lines.append(f"Source: {url}")
        lines.append("")
    return "\n".join(lines)


# Extend the bot's tools with the deckbuilding search tool.
DECKBUILDING_SEARCH_SCHEMA = {
    "name": "deckbuilding_search",
    "description": (
        "Search the Commander deckbuilding THEORY corpus (transcripts of deckbuilding "
        "videos and articles) for principles, archetype guides, ratios, and nuanced "
        "strategic takes. Use this to ground deck advice and cite sources. This is for "
        "STRATEGY/THEORY, not card data (use Scryfall) or rules (use mtg_rules_search)."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Natural-language deckbuilding question or topic, "
                               "e.g. 'how many lands for a low-curve aggro deck' or "
                               "'aristocrats sacrifice engine redundancy'.",
            },
            "num_results": {
                "type": "integer",
                "description": "Number of theory chunks to return (1-12).",
                "default": 6,
            },
        },
        "required": ["query"],
    },
}

TOOLS = list(BASE_TOOLS) + [DECKBUILDING_SEARCH_SCHEMA]
TOOL_FUNCTIONS = {**BASE_TOOL_FUNCTIONS, "deckbuilding_search": deckbuilding_search}

# =============================================================================
# AGENT STREAMING LOOP
# =============================================================================


# Cloudflare drops a proxied response that sends nothing for ~100 s, and the final answer is
# buffered for the color-identity check - so a long review looked like a "connection error".
# An SSE comment every few seconds keeps the tunnel open; the page ignores comment frames.
HEARTBEAT_SECS = 15

# Stream the answer to the browser as it's written (first words minutes sooner on a full
# review). The off-color guardrail then runs AFTER: an off-identity pick gets struck out via a
# `replace` event + warning instead of a silent regenerate. ADVISOR_STREAM=0 in .env restores
# the buffered validate-then-show behavior.
STREAM_ANSWERS = os.getenv("ADVISOR_STREAM", "1") != "0"
# second read of each finished reply against the deck evidence (answer_review.py); ~$0.03-0.10 a turn
ANSWER_REVIEW = os.getenv("ADVISOR_ANSWER_REVIEW", "1") != "0"
STREAM_FLUSH_CHARS = 80
STREAM_FLUSH_SECS = 0.25
HEARTBEAT = ": keepalive\n\n"


async def _with_heartbeat(source):
    """Yield items from an async iterator, plus None whenever HEARTBEAT_SECS pass with nothing
    - a model thinking silently can go minutes without a single stream event."""
    it = source.__aiter__()
    nxt = asyncio.ensure_future(it.__anext__())
    try:
        while True:
            done, _ = await asyncio.wait({nxt}, timeout=HEARTBEAT_SECS)
            if not done:
                yield None
                continue
            try:
                item = nxt.result()
            except StopAsyncIteration:
                return
            yield item
            nxt = asyncio.ensure_future(it.__anext__())
    finally:
        if not nxt.done():
            nxt.cancel()


def _sse(event: str, data: dict) -> str:
    """Format a Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


_CARD_RE = re.compile(r"\[\[([^\]]+)\]\]")
_IDENT_RE = re.compile(r"%%IDENTITY:([WUBRGC]+)%%", re.I)


async def _check_off_color(answer_text: str, identity_override: str | None = None, deck: dict | None = None):
    """
    Deterministic color-identity guardrail. Uses identity_override when given
    (captured authoritatively from the model's commander_identity tool args),
    else falls back to the declared %%IDENTITY:XX%% marker. Verifies every
    [[card]] against Scryfall's color_identity. Returns a list of off-identity
    cards (illegal in this deck), or None if no identity is known at all.
    """
    if identity_override:
        allowed = set(identity_override.upper().replace("C", ""))
    else:
        m = _IDENT_RE.search(answer_text)
        if not m:
            return None
        allowed = set(m.group(1).upper().replace("C", ""))
    names = list(dict.fromkeys(_CARD_RE.findall(answer_text)))  # unique, in order
    if not names:
        return []
    # one batched lookup for the whole answer, shared with the card panel's cache; bounded in
    # time - a name that can't be resolved in COLOR_CHECK_TIMEOUT just isn't checked
    await _resolve_for_check(names)
    off = []
    for name in names:
        slim = CARD_IMG_CACHE.get(name.lower())
        if not slim:
            continue
        ci = set(slim.get("color_identity") or [])
        if not ci.issubset(allowed):
            full = FULL_CARD_CACHE.get(name.lower()) or FULL_CARD_CACHE.get((slim.get("name") or "").lower())
            if deck and full and rulebreakers.exempt(full, deck.get("commander") or [], allowed, deck.get("cards")):
                continue
            off.append({"name": name, "identity": "".join(sorted(ci)) or "C"})
    return off


# The colour check used to wait out Scryfall 429 lockouts (Retry-After ~50s, which pauses ALL
# Scryfall traffic process-wide) - answers sat 50s on "color check". Now it waits at most this
# long; the lookup keeps running in the background so the cache is warm next time.
COLOR_CHECK_TIMEOUT = 8.0
_resolve_tasks: set = set()  # strong refs to background lookups that outlived a colour check


def _scryfall_blocked_for() -> float:
    """Seconds left on a Scryfall 429 lockout (0 when Scryfall is open)."""
    from brewbot import mtg_tools
    try:
        return max(0.0, mtg_tools._scryfall_blocked_until - asyncio.get_running_loop().time())
    except (AttributeError, RuntimeError):
        return 0.0


async def _resolve_for_check(names: list[str], timeout: float | None = None) -> None:
    """_batch_resolve for the colour check: never waits longer than the timeout, and skips
    Scryfall outright while it's locked out for longer than that. Unresolved names stay
    unresolved (unchecked), and are logged."""
    timeout = COLOR_CHECK_TIMEOUT if timeout is None else timeout
    todo = [n for n in dict.fromkeys(names) if n.lower() not in CARD_IMG_CACHE]
    if not todo:
        return
    blocked = _scryfall_blocked_for()
    if blocked > timeout:
        log_activity(f"color check: Scryfall locked out {blocked:.0f}s - {len(todo)} uncached name(s) unchecked: "
                     + ", ".join(todo[:8])[:300])
        return
    task = asyncio.ensure_future(_batch_resolve(todo))
    _resolve_tasks.add(task)
    task.add_done_callback(lambda t: (_resolve_tasks.discard(t), t.cancelled() or t.exception()))
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout)
    except asyncio.TimeoutError:
        left = [n for n in todo if n.lower() not in CARD_IMG_CACHE]
        log_activity(f"color check: lookup over {timeout:.0f}s - {len(left)} name(s) unchecked: "
                     + ", ".join(left[:8])[:300])


def _strip_off_color_lines(text: str, off_names: list) -> str:
    """
    Last-resort deterministic backstop: drop any line that recommends an
    off-identity card (matched by its [[Name]] marker), so an illegal card can
    never appear in the shown answer even if the model refuses to comply.
    """
    tokens = [f"[[{n}]]".lower() for n in off_names]
    kept = [ln for ln in text.split("\n") if not any(t in ln.lower() for t in tokens)]
    return "\n".join(kept)


def _short_input(tool_input: dict) -> str:
    """A compact, human-readable summary of a tool call's arguments."""
    try:
        s = json.dumps(tool_input, ensure_ascii=False)
    except Exception:
        s = str(tool_input)
    return s if len(s) <= 160 else s[:157] + "..."


MAX_IDENTITY_RETRIES = 2  # regenerate the answer this many times if off-color cards slip in


# The Commander ban list and the Game Changers list, fetched from Scryfall at startup and once a
# day after. Appended to the static system prompt (changes ~never, so it stays cached).
FORMAT_LISTS_TEXT = ""


async def _load_format_lists() -> None:
    global FORMAT_LISTS_TEXT

    async def names(q: str) -> list[str] | None:
        out, page = [], 1
        while page <= 3:
            data = await _scryfall_get("/cards/search", {"q": q, "order": "name", "page": page})
            if data is None:
                return None
            out += [c["name"] for c in data.get("data") or []]
            if not data.get("has_more"):
                return out
            page += 1
        return out

    # Scryfall's search index lags ban announcements (it still listed Griselbrand the day after
    # the unban), so brackets.py corrects the ban list and supplies the Game Changers outright.
    banned = await names("banned:commander")
    if not banned:
        print("Format lists: Scryfall fetch failed - keeping the previous lists.", flush=True)
        return
    unbanned = {n.lower() for n in brackets.UNBANNED}
    banned = [n for n in banned if brackets.front(n).lower() not in unbanned]
    have = {brackets.front(n).lower() for n in banned}
    banned = sorted(banned + [n for n in brackets.BANNED if n.lower() not in have])
    FORMAT_LISTS_TEXT = (
        f"\n\n# FORMAT LISTS (current as of the {brackets.UPDATED} Commander update)\n"
        f"BANNED IN COMMANDER ({len(banned)}) - never recommend, propose or build with these: "
        + "; ".join(banned) + ". Lutri, the Spellchaser is banned only as a companion. "
        "Recently UNBANNED (legal, and Game Changers): " + ", ".join(sorted(brackets.UNBANNED)) + ".\n"
        f"GAME CHANGERS ({len(brackets.GAME_CHANGERS)}, the official list that sets bracket caps), by "
        "category:\n" + brackets.gc_list_text() + "\n"
        "Use these lists silently: simply don't suggest banned cards, and count Game Changers against the "
        "bracket. Don't narrate checks (\"none of these are banned\", \"checking game-changer status\").")
    print(f"Format lists loaded: {len(banned)} banned, {len(brackets.GAME_CHANGERS)} game changers.", flush=True)


def _cached_system(memory_block: str = "", deck_block: str = "", profile_block: str = "", variant: str = "v1"):
    """System prompt + optional PLAYER PROFILE + SESSION MEMORY + CURRENT DECK, ordered most- to
    least-stable (static prompt -> profile, fixed per chat -> memory, which changes every ~N
    turns -> deck, which changes on edits). An edit re-caches only what follows it. The profile
    gets no breakpoint of its own (the API allows 4: prompt, memory, deck, last message); the
    next breakpoint caches it as part of the prefix."""
    blocks = [{"type": "text", "text": (SYSTEM_PROMPT_V2 if variant == "v2" else SYSTEM_PROMPT) + FORMAT_LISTS_TEXT,
               "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
    if profile_block:
        blocks.append({"type": "text", "text": profile_block})
    for kind, text in (("memory", memory_block), ("deck", deck_block)):
        if text:
            # Cost mode spends a breakpoint on the conversation anchor (_anchor_history), so with a
            # deck the memory block rides inside the deck's breakpoint (API max: 4).
            mark = not (COST_MODE != "off" and kind == "memory" and deck_block)
            blocks.append({"type": "text", "text": text, **({"cache_control": {"type": "ephemeral"}} if mark else {})})
    return blocks


def _anchor_history(messages: list) -> list:
    """Cache breakpoint on the previous assistant reply. The history is rebuilt as plain text
    every turn (tool calls aren't kept), so the last turn's cache entries - which end inside
    its tool loop or on a message carrying that turn's deck note - never match this turn's
    prefix, and without an anchor the WHOLE conversation is re-written to cache every turn
    (~20-35k tokens a turn in the Dec 2026 logs). Anchored, a turn re-reads the conversation
    up to the previous reply and writes only the newest exchange."""
    if COST_MODE == "off" or len(messages) < 2:
        return messages
    prev = messages[-2]
    if prev.get("role") != "assistant" or not isinstance(prev.get("content"), str) or not prev["content"]:
        return messages
    return messages[:-2] + [{**prev, "content": [{"type": "text", "text": prev["content"],
                                                  "cache_control": {"type": "ephemeral"}}]}, messages[-1]]


# Deck snapshot per chat: the CURRENT DECK block stays byte-identical in the cached system
# prompt while the player edits, and the edits travel as a line diff on their latest message.
# Re-based when the diff gets big, when the commander-level block changed a lot, or when the
# cache entry has likely expired anyway (then re-writing the full block costs nothing extra).
_DECK_SNAPSHOTS: dict[str, dict] = {}
DECK_SNAPSHOT_TTL = 270  # s - just under the 5-minute cache lifetime
DECK_DELTA_MAX_FRAC = 0.3


def _deck_snapshot(session_id: str, block: str) -> tuple[str, str]:
    """(block to put in the system prompt, delta note for the latest message)."""
    if COST_MODE == "off" or not block:
        return block, ""
    now = time.monotonic()
    snap = _DECK_SNAPSHOTS.get(session_id)
    if snap and now - snap["t"] < DECK_SNAPSHOT_TTL:
        if snap["block"] == block:
            snap["t"] = now
            return block, ""
        delta = _deck_delta(snap["block"], block)
        if delta and len(delta) <= DECK_DELTA_MAX_FRAC * len(block):
            snap["t"] = now
            log_activity(f"DECK   sid={session_id[:8]} delta {len(delta)} chars")
            return snap["block"], delta
        log_activity(f"DECK   sid={session_id[:8]} rebase: delta {len(delta)} of {len(block)} chars")
    elif snap:
        log_activity(f"DECK   sid={session_id[:8]} rebase: snapshot idle {now - snap['t']:.0f}s")
    if len(_DECK_SNAPSHOTS) > 500:  # drop the stalest chats
        for k in sorted(_DECK_SNAPSHOTS, key=lambda k: _DECK_SNAPSHOTS[k]["t"])[:250]:
            _DECK_SNAPSHOTS.pop(k, None)
    _DECK_SNAPSHOTS[session_id] = {"block": block, "t": now}
    return block, ""


def _deck_delta(old: str, new: str) -> str:
    import difflib
    a, b = old.splitlines(), new.splitlines()
    gone, added = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            gone += [ln for ln in a[i1:i2] if ln.strip()]
        if tag in ("replace", "insert"):
            added += [ln for ln in b[j1:j2] if ln.strip()]
    if not gone and not added:
        return ""
    return ("[DECK UPDATE - the deck changed after the CURRENT DECK block in your instructions was "
            "written. That block is a snapshot: apply these line changes to it, and treat the result as "
            "the authoritative current deck - decklist, card details, analysis and counts alike. Don't "
            "mention this update mechanism to the player.]\n"
            + ("REMOVED LINES:\n" + "\n".join("- " + ln for ln in gone) + "\n" if gone else "")
            + ("ADDED LINES:\n" + "\n".join("+ " + ln for ln in added) if added else ""))


ROUTER_PROMPT = """You route one message in a Magic: The Gathering Commander deckbuilding chat to a fast model (LIGHT) or a strong one (DEEP). Reply with exactly one word: LIGHT or DEEP.

LIGHT - a short follow-up answerable from the conversation and the deck without fresh analysis: what one card does or how it works here; why the advisor said something it already explained; a quick yes/no or opinion; a definition or term; thanks or acknowledgement; reformatting or summarizing an earlier answer.

DEEP - anything else, and always: new card suggestions, adds, cuts or swaps; a review or re-review; building or continuing a build; combos or win lines across the deck; mana base, curve or ratio analysis; bracket or power judgments; tricky rules interactions (copies, layers, replacement effects, multiple triggers); pushing back on, or asking to reconsider, a recommendation; or anything you're unsure about."""
LIGHT_HINT = ("\n\n[Quick follow-up: answer it directly and briefly - a few sentences or a short list. "
              "Don't re-review the deck or add suggestions they didn't ask for.]")


async def _route_light(messages: list, user_message: str, session_id: str) -> bool:
    """True when a deck-chat follow-up can go to LIGHT_MODEL. Any doubt or error -> False."""
    if _AUTO_DECISION_RE.match(user_message.strip()):
        return False  # "Decided on those - ... keep going" continues a review or build
    prev = next((m["content"] for m in reversed(messages[:-1])
                 if m.get("role") == "assistant" and isinstance(m.get("content"), str)), "")
    try:
        resp = await asyncio.wait_for(aclient.messages.create(
            model=ROUTER_MODEL, max_tokens=5, system=ROUTER_PROMPT,
            messages=[{"role": "user", "content": f"ADVISOR'S PREVIOUS REPLY (start):\n{prev[:1500]}\n\n"
                                                  f"PLAYER'S NEW MESSAGE:\n{user_message[:2000]}"}],
            extra_body={"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}}), timeout=10)
    except Exception as e:  # noqa: BLE001 - routing must never block an answer
        log_activity(f"ROUTE  sid={session_id[:8]} failed ({type(e).__name__}) -> deep")
        return False
    word = "".join(b.text for b in resp.content if b.type == "text").strip().upper()
    u = resp.usage
    log_activity(f"ROUTE  sid={session_id[:8]} {word[:8] or '?'} ~${usage_cost(ROUTER_MODEL, u.input_tokens, 0, 0, 0, u.output_tokens):.5f}")
    return word.startswith("LIGHT")


# --- Live deck context (workbench phase 3) -----------------------------------
DECK_REF = "@deck"  # the model passes this as decklist_text; the server substitutes the list
DECKLIST_TOOLS = {"scryfall_get_decklist_details", "spellbook_find_combos_in_decklist",
                  "spellbook_estimate_bracket", "recommander_suggest"}
_DECK_DETAILS_CACHE: dict[str, str] = {}  # deck text -> scryfall_get_decklist_details output
_COMPLETIONS_CACHE: dict[str, dict] = {}  # deck text -> spellbook_completions (cards one step from a combo)
# card lookups whose results get the combo-completion note (deck_checks.tool_note)
COMBO_NOTE_TOOLS = {"scryfall_get_card", "scryfall_get_decklist_details", "scryfall_search_cards",
                    "recommander_suggest"}


async def _completions(deck_text: str) -> dict:
    """Cards that would complete a combo with this deck (cached per deck version; {} on failure, not cached)."""
    if not deck_text:
        return {}
    if deck_text not in _COMPLETIONS_CACHE:
        got = await spellbook_completions(deck_text)
        if not got:
            return {}
        _COMPLETIONS_CACHE[deck_text] = got
    return _COMPLETIONS_CACHE[deck_text]
# session id -> lower(name) -> rank of every card recommander_suggest returned in that chat, so the
# activity log can say which proposed adds Recommander had ranked (its hit rate).
_RECOMMANDER_SEEN: dict[str, dict[str, int]] = {}
_RECOMMANDER_LINE_RE = re.compile(r"^\d\.\d\d \*\*(.+?)\*\*", re.M)


def _note_recommander(session_id: str, result: str) -> None:
    names = _RECOMMANDER_LINE_RE.findall(str(result))
    log_activity(f"RECOMMANDER sid={session_id[:8]} returned={len(names)}"
                 + (f" top: {', '.join(names[:12])}" if names else f" ({' '.join(str(result).split())[:160]})"))
    if len(_RECOMMANDER_SEEN) >= 500 and session_id not in _RECOMMANDER_SEEN:
        _RECOMMANDER_SEEN.pop(next(iter(_RECOMMANDER_SEEN)))
    seen = _RECOMMANDER_SEEN.setdefault(session_id, {})
    for i, n in enumerate(names, 1):
        for k in (n.lower(), n.split(" // ")[0].lower()):
            seen.setdefault(k, i)


def _recommander_hits(session_id: str, adds: list[str]) -> str:
    """' recommander=a/b (Name #rank, ...)' for the PROPOSE log line, or '' if no call this chat."""
    seen = _RECOMMANDER_SEEN.get(session_id)
    if not seen or not adds:
        return ""
    hits = [f"{a} #{seen[a.lower()]}" for a in adds if a.lower() in seen]
    return f" recommander={len(hits)}/{len(adds)}" + (f" ({', '.join(hits)})" if hits else "")

# --- Interactive tools (workbench phase 3): proposals + questions the player decides on ---
# These don't fetch data; they put UI in front of the player. The server validates each
# proposal (legal, in color identity, not a must-keep cut...) before it is shown.
UI_TOOLS = [
    {
        "name": "propose_changes",
        "description": (
            "Show the player concrete deck edits as accept/reject cards next to their live deck. Use this "
            "whenever you recommend specific cuts, adds or swaps for the deck in the editor (instead of only "
            "listing them in prose) - EXCEPT in BUILD MODE, where your own picks go in prose for the card "
            "canvas and this is only for edits the player asked for (and basic lands). Each change is an add, a cut, or a swap (both). Give a short reason per "
            "change. The server rejects illegal/off-color adds, cuts of cards not in the deck, and cuts of the "
            "player's must-keep cards - you'll be told which. Accepting applies the change to their deck. The cards "
            "appear BELOW your message, so say 'below' if you point at them, never 'above'."),
        "input_schema": {
            "type": "object",
            "properties": {
                "changes": {
                    "type": "array", "minItems": 1, "maxItems": 10,
                    "items": {
                        "type": "object",
                        "properties": {
                            "add": {"type": "string", "description": "Exact card name to add (omit for a pure cut)."},
                            "cut": {"type": "string", "description": "Exact name of a card in the deck to cut (omit for a pure add)."},
                            "qty": {"type": "integer", "minimum": 1, "maximum": 40,
                                    "description": "Copies to add - only for basic lands (and other any-number cards)."},
                            "reason": {"type": "string", "description": "One or two sentences: why, in this deck."},
                        },
                        "required": ["reason"],
                    },
                },
            },
            "required": ["changes"],
        },
    },
    {
        "name": "ask_player",
        "description": (
            "Ask the player a question with 2-6 short answer buttons when you need their decision to go on "
            "(direction, trade-offs, which of two packages, whether to keep a pet card). After calling this, "
            "end your turn with at most a sentence or two - their tap on an answer arrives as their next message. "
            "The buttons appear BELOW your message (in the panel above the player's input), so say 'below', never 'above'."),
        "input_schema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "options": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 6},
                "allow_multiple": {"type": "boolean", "description": "Let them pick several options."},
            },
            "required": ["question", "options"],
        },
    },
]
UI_TOOLS.append({
    "name": "start_deck",
    "description": (
        "The player is building a NEW deck and there is no deck in their editor yet: once the commander is "
        "settled, call this to offer creating the deck in the editor. It shows a 'Start this deck' card with "
        "the commander; when they create it, the deck (just the commander) appears as CURRENT DECK on their "
        "next message and you build it out with them by pitching cards they add from the card canvas (see "
        "BUILD MODE). End your turn after calling it."),
    "input_schema": {
        "type": "object",
        "properties": {
            "commander": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2,
                          "description": "Exact commander name(s) - two only for partners / a Background."},
            "bracket": {"type": "integer", "minimum": 1, "maximum": 5,
                        "description": "Target bracket, if the player has said."},
            "plan": {"type": "string", "description": "One or two sentences: the gameplan they've described."},
        },
        "required": ["commander"],
    },
})
UI_TOOLS.append({
    "name": "remember_about_player",
    "description": (
        "Save something lasting about the player to their profile, which you'll see at the start of every "
        "future chat with them. Use it when they tell you something that applies beyond this deck - budget "
        "rules, cards they don't own or won't play, mechanics they love or hate, how they like advice, their "
        "playgroup - or ask you to remember something. Don't save decisions about this one deck (this chat "
        "keeps those), your own opinions, or anything already in the PLAYER PROFILE."),
    "input_schema": {
        "type": "object",
        "properties": {
            "note": {"type": "string", "description": (
                "One short sentence about the player, in third person, in their terms - e.g. \"Doesn't own "
                "fetch lands and won't buy them.\" or \"Wants proposals in batches of 5, not 10.\"")},
        },
        "required": ["note"],
    },
})
UI_TOOL_NAMES = {t["name"] for t in UI_TOOLS}


def _deck_card_index(deck: dict | None) -> dict[str, str]:
    """lower(name) and lower(front face) -> canonical deck card name."""
    idx = {}
    for c in (deck or {}).get("cards") or []:
        n = c.get("name") or ""
        idx[n.lower()] = n
        idx[_collection_name(n).lower()] = n
    return idx


async def _validate_proposals(changes: list, deck: dict | None, identity: str | None) -> tuple[list, list]:
    """(shown, refused). shown items carry display data for the page; refused carry reasons
    for the model. Cards to add are resolved (fuzzy) and must be commander-legal, in color
    identity and not already in the deck; cuts must be in the deck and not must-keep."""
    idx = _deck_card_index(deck)
    keep = {k.lower() for k in ((deck or {}).get("intake") or {}).get("keep") or []}
    allowed = set(identity or "") - {"C"} if identity else None
    shown, refused = [], []
    for ch in (changes or [])[:10]:
        add_name, cut_name = (ch.get("add") or "").strip(), (ch.get("cut") or "").strip()
        reason = " ".join(str(ch.get("reason") or "").split())[:400]
        if not add_name and not cut_name:
            continue
        item = {"id": uuid.uuid4().hex[:8], "reason": reason, "status": "pending"}
        problem = None
        if cut_name:
            canon = idx.get(cut_name.lower()) or idx.get(_collection_name(cut_name).lower())
            if not canon:
                problem = f"cut '{cut_name}': not in the deck"
            elif canon.lower() in keep:
                problem = f"cut '{canon}': it's on the player's MUST KEEP list"
            else:
                item["cut"] = canon
        if not problem and add_name:
            card = await _resolve_full_card(add_name)
            if not card:
                problem = f"add '{add_name}': no such card"
            else:
                slim = _slim_deck_card(card, 1)
                ci = set(card.get("color_identity") or [])
                if (card.get("legalities") or {}).get("commander") != "legal":
                    problem = f"add '{slim['name']}': not legal in Commander"
                elif allowed is not None and not ci <= allowed and not rulebreakers.exempt(
                        card, (deck or {}).get("commander") or [], allowed, (deck or {}).get("cards")):
                    problem = f"add '{slim['name']}': color identity {''.join(sorted(ci))} is outside {identity}"
                elif slim["name"].lower() in idx and not slim.get("any_qty"):
                    problem = f"add '{slim['name']}': already in the deck"
                else:
                    item["add"] = slim["name"]
                    try:
                        q = int(ch.get("qty") or 1)
                    except (TypeError, ValueError):
                        q = 1
                    if q > 1 and slim.get("any_qty"):
                        item["qty"] = min(q, 40)
                    item["addCard"] = {k: slim.get(k) for k in ("name", "image", "image_back", "type_line", "mana_cost",
                                                                "color_identity", "game_changer", "scryfall_uri",
                                                                "cmc", "is_land", "produced_mana", "sim")}
        if problem:
            refused.append(problem)
        else:
            shown.append(item)
    return shown, refused


async def _start_deck_offer(inp: dict, deck: dict | None) -> tuple[str, dict | None]:
    """(tool result for the model, start_deck event for the page or None). Commanders are
    resolved and must be able to lead a deck (Scryfall is:commander / Background)."""
    if isinstance(deck, dict) and deck.get("cards"):
        return ("A deck is already loaded in the editor - build on it with propose_changes instead.", None)
    names = [" ".join(str(n).split())[:120] for n in (inp.get("commander") or []) if str(n).strip()][:2]
    if not names:
        return ("Give the commander's name.", None)
    cards, problems = [], []
    for n in names:
        full = await _resolve_full_card(n)
        if not full:
            problems.append(f"'{n}': no such card")
            continue
        if (full.get("legalities") or {}).get("commander") not in ("legal", None) \
                and not rulebreakers.is_rulebreaker(full.get("name")):
            problems.append(f"'{full.get('name')}': not legal in Commander")
            continue
        cards.append(_slim_deck_card(full, 1))
    if cards:
        await _apply_commander_eligibility(cards)
        problems += [f"'{c['name']}': can't be a commander" for c in cards if not c.get("can_command")]
        cards = [c for c in cards if c.get("can_command")]
    if problems or not cards:
        return ("NOT shown: " + "; ".join(problems or ["no commander"]) + ". Fix the commander and try again.", None)
    try:
        bracket = int(inp.get("bracket")) if inp.get("bracket") is not None else None
    except (TypeError, ValueError):
        bracket = None
    offer = {"id": uuid.uuid4().hex[:8], "commander": cards,
             "bracket": bracket if bracket in (1, 2, 3, 4, 5) else None,
             "plan": " ".join(str(inp.get("plan") or "").split())[:400], "status": "pending"}
    return ("The 'Start this deck' card is on screen BELOW your message (say 'below', never 'above'). End your "
            "turn now (a sentence or two at most); "
            "once they create the deck it arrives as CURRENT DECK and you build it out with them (see BUILD MODE).", offer)


def _deck_to_text(deck: dict) -> str:
    """Deterministic '1 Name' list (commander(s) first, then A-Z) - stable bytes keep the
    deck block cacheable across turns."""
    cmdrs = {n.lower() for n in deck.get("commander") or []}
    cards = [c for c in deck.get("cards") or [] if c.get("name")]
    head = sorted((c for c in cards if c["name"].lower() in cmdrs), key=lambda c: c["name"])
    rest = sorted((c for c in cards if c["name"].lower() not in cmdrs), key=lambda c: c["name"])
    return "\n".join(f"{int(c.get('qty') or 1)} {c['name']}" for c in head + rest)


def _deck_identity(deck: dict) -> str | None:
    cmdrs = {n.lower() for n in deck.get("commander") or []}
    if not cmdrs:
        return None
    letters = set()
    for c in deck.get("cards") or []:
        if (c.get("name") or "").lower() in cmdrs:
            letters.update(c.get("color_identity") or [])
    return "".join(x for x in "WUBRG" if x in letters) or "C"


def _brief_lines(intake) -> list[str]:
    """The player's deck-brief answers (intake questionnaire) as PLAYER BRIEF lines."""
    if not isinstance(intake, dict):
        return []
    clip = lambda v, n=400: " ".join(str(v).split())[:n]
    items = lambda v: ", ".join(clip(x, 80) for x in (v or [])[:40] if x)
    rows = [("Gameplan / how they want to win", clip(intake.get("plan") or "")),
            ("Play styles", items(intake.get("styles"))),
            ("MUST KEEP (never suggest cutting)", items(intake.get("keep"))),
            ("AVOID (don't recommend)", "; ".join(x for x in (items(intake.get("avoid")),
                                                              clip(intake.get("avoidNote") or "")) if x)),
            ("Budget", clip(intake.get("budget") or "", 120)),
            ("Playgroup / other notes", clip(intake.get("notes") or ""))]
    rows = [f"- {k}: {v}" for k, v in rows if v]
    if not rows:
        return []
    return ["", "PLAYER BRIEF (their answers to the deck questionnaire - these are the player's stated goals "
            "and limits: build your read and every recommendation around them):"] + rows


# --- Guided build from scratch: section targets + progress ----------------------------------
# Section targets follow the player's framework (Rebel Lily): ~38 lands and a 24-slot ramp+draw
# budget split by commander mana value, plus interaction and protection; the rest is the
# gameplan (engine, payoffs, threats, finishers). The page computes the same numbers.
BUILD_SECTIONS = [("gameplan", "Gameplan (engine, payoffs, threats, finishers)"), ("ramp", "Ramp"),
                  ("draw", "Card draw"), ("interaction", "Interaction (spot + mass)"),
                  ("protection", "Protection"), ("lands", "Lands")]


def _default_build_targets(deck: dict) -> dict:
    cmdrs = {n.lower() for n in deck.get("commander") or []}
    mvs = [float(c.get("cmc") or 0) for c in deck.get("cards") or [] if (c.get("name") or "").lower() in cmdrs]
    mv = max(mvs) if mvs else 4
    ramp, draw = (14, 10) if mv >= 5 else (12, 12) if mv >= 4 else (10, 14) if mv >= 3 else (8, 16)
    t = {"lands": 38, "ramp": ramp, "draw": draw, "interaction": 10, "protection": 3}
    t["gameplan"] = max(0, 100 - max(1, len(cmdrs)) - sum(t.values()))
    return t


_SECTION_OF = {"Lands": "lands", "Ramp": "ramp", "Draw": "draw", "Target Interaction": "interaction",
               "Mass Interaction": "interaction", "Protection": "protection"}


def _build_counts(deck: dict) -> dict:
    """Each non-commander card counts once, by the group it sits in on the player's canvas: their
    role if they set one, else Lands for lands, else its first concrete role, else Other. Groups
    outside the five named sections are gameplan. Mirrors cardGroup/buildCounts in the page."""
    cmdrs = {n.lower() for n in deck.get("commander") or []}
    n = dict.fromkeys(("gameplan", "ramp", "draw", "interaction", "protection", "lands"), 0)
    for c in deck.get("cards") or []:
        if (c.get("name") or "").lower() in cmdrs:
            continue
        group = c.get("role") or ("Lands" if c.get("is_land") else ((c.get("roles") or ["Other"])[0]))
        n[_SECTION_OF.get(group, "gameplan")] += int(c.get("qty") or 1)
    return n


def _build_coverage(deck: dict) -> tuple[dict, list[str]]:
    """Coverage, not slots: each non-commander card counts toward EVERY section its roles serve (its
    concrete roles plus the canvas role the player gave it), so a treasure maker tagged Ramp that sits in
    the gameplan counts for both. Also returns the names of cards that serve 2+ sections."""
    cmdrs = {n.lower() for n in deck.get("commander") or []}
    n = dict.fromkeys(("gameplan", "ramp", "draw", "interaction", "protection", "lands"), 0)
    multi = []
    for c in deck.get("cards") or []:
        name = c.get("name") or ""
        if name.lower() in cmdrs:
            continue
        if c.get("is_land"):
            secs = {"lands"} | {_SECTION_OF[r] for r in c.get("roles") or [] if r in _SECTION_OF}
        else:
            secs = {_SECTION_OF.get(r, "gameplan") for r in (c.get("roles") or [])}
            if c.get("role"):
                secs.add(_SECTION_OF.get(c["role"], "gameplan"))
            secs = secs or {"gameplan"}
        for s in secs:
            n[s] += int(c.get("qty") or 1)
        if len(secs) >= 2:
            multi.append(name)
    return n, multi


# A build this close to 100 is tuning, not filling: every change is a swap, which belongs on
# proposal cards - so the advisor leaves BUILD MODE even if the player never clicked Finish build.
BUILD_MODE_MAX_CARDS = 95


def _building(deck: dict | None) -> bool:
    build = (deck or {}).get("build")
    if not isinstance(build, dict) or build.get("done"):
        return False
    return sum(int(c.get("qty") or 1) for c in (deck.get("cards") or [])) < BUILD_MODE_MAX_CARDS


def _build_lines(deck: dict) -> list[str]:
    if not _building(deck):
        return []
    build = deck["build"]
    own = {k: int(v) for k, v in (build.get("targets") or {}).items()
           if k in dict(BUILD_SECTIONS) and str(v).isdigit()}
    targets = {**_default_build_targets(deck), **own}
    if "gameplan" not in own:  # the gameplan takes whatever the player's other targets leave of 100
        targets["gameplan"] = max(0, 100 - max(1, len(deck.get("commander") or []))
                                  - sum(v for k, v in targets.items() if k != "gameplan"))
    have = _build_counts(deck)
    cover, multi = _build_coverage(deck)
    total = sum(int(c.get("qty") or 1) for c in deck.get("cards") or [])
    rows, short = [], []
    for key, label in BUILD_SECTIONS:
        gap = targets[key] - have[key]
        extra = cover[key] - have[key]
        rows.append(f"- {label}: {have[key]}/{targets[key]}" + (f" (need {gap})" if gap > 0 else " (done)")
                    + (f" - {cover[key]} counting cards that also do this job" if extra > 0 and key != "gameplan" else ""))
        if gap > 0 and cover[key] < targets[key]:
            short.append(key)
    nxt = next((k for k in short if k != "lands"), "lands" if short else None)
    return ["", "BUILD MODE - guided build from scratch (the player is building this deck with you; "
            f"{total}/100 cards so far). Section targets (have/target, as the player's canvas groups them - "
            "each card once):", *rows,
            *([f"Cards already doing 2+ jobs: {', '.join(multi[:15])}."] if multi else []),
            f"THINNEST SECTION: {dict(BUILD_SECTIONS)[nxt] if nxt else 'none - all targets met; '}"
            + (" - a lead, not an order: first ask what the commander and the gameplan already cover, then "
               "pitch cards that fill it AND feed the engine (see SYSTEMS & OVERLAP)." if nxt else
               "review the whole list, then suggest the player finish the build."),
            "Pitch a handful of cards for what the deck needs in prose - the player adds them from the card "
            "canvas - and follow their lead on order (see BUILD MODE in your instructions)."]


# --- Ikoria companions + curve/type stats ------------------------------------------------------
from brewbot.rules import companions as companions_mod
from brewbot.rules import rulebreakers


async def _full_cards(entries: list) -> list:
    """[(name, qty)] -> [(full Scryfall card, qty)] via the shared batch cache (unresolved dropped)."""
    await _batch_resolve([n for n, _ in entries])
    out = []
    for n, q in entries:
        full = FULL_CARD_CACHE.get(n.lower())
        if full is None:
            slim = CARD_IMG_CACHE.get(n.lower())
            full = FULL_CARD_CACHE.get((slim or {}).get("name", "").lower()) if slim else None
        if full:
            out.append((full, q))
    return out


async def _companion_report(cards: list, commanders: list, companion: str | None) -> dict:
    """{chosen: check | None, identity_ok, options: [{name, condition, ok, n_bad, bad}]} for the
    deck (commander included). Options = the Ikoria companions inside the commander's colors."""
    full = await _full_cards(cards)
    cmdr = {n.lower() for n in commanders}
    ident = set()
    for c, _ in full:
        if c["name"].lower() in cmdr:
            ident |= set(c.get("color_identity") or [])
    comp_full = await _full_cards([(n, 1) for n in companions_mod.CONDITIONS])
    by_name = {c["name"]: c for c, _ in comp_full}
    options = []
    if cmdr:
        for name in companions_mod.CONDITIONS:
            card = by_name.get(name)
            if not card or not set(card.get("color_identity") or []) <= ident:
                continue
            r = companions_mod.check(name, full, cmdr)
            # a Yorion that's merely short of 120 cards is a fixable goal, not a dead option
            fixable = name.startswith("Yorion") and r["note"].startswith("needs")
            options.append({"name": name, "condition": r["condition"], "ok": r["ok"],
                            "note": "" if fixable else r["note"], "short": r["note"] if fixable else "",
                            "n_bad": len(r["violations"]), "bad": r["violations"][:12],
                            "image": (card.get("image_uris") or {}).get("normal")})
    chosen = None
    identity_ok = True
    if companion:
        chosen = companions_mod.check(companion, full, cmdr)
        card = by_name.get(chosen["name"])
        identity_ok = bool(card) and (not cmdr or set(card.get("color_identity") or []) <= ident)
    return {"chosen": chosen, "identity_ok": identity_ok, "options": options}


async def _companion_and_stats_lines(deck: dict) -> list[str]:
    entries = [(c["name"], int(c.get("qty") or 1)) for c in deck.get("cards") or [] if c.get("name")]
    cmdrs = deck.get("commander") or []
    companion = (deck.get("companion") or {}).get("name") if isinstance(deck.get("companion"), dict) \
        else deck.get("companion")
    lines = []
    try:
        full = await _full_cards(entries)
        st = companions_mod.deck_stats(full, {n.lower() for n in cmdrs})
        curve = " ".join(f"{'7+' if b == 7 else b}:{v['creature'] + v['other']}" for b, v in sorted(st["curve"].items()))
        types = ", ".join(f"{t} {n}" for t, n in sorted(st["types"].items(), key=lambda x: -x[1]))
        lines += ["", f"MANA CURVE (nonland cards by mana value, commander excluded): {curve}",
                  f"CARD TYPES (one main type per card, commander excluded): {types}"]
        rep = await _companion_report(entries, cmdrs, companion)
    except Exception:
        return lines
    ch = rep["chosen"]
    if ch:
        if ch["note"]:
            status = ch["note"]
        elif not rep["identity_ok"]:
            status = "ILLEGAL - outside the commander's color identity"
        elif ch["ok"]:
            status = "condition MET"
        else:
            status = (f"condition NOT MET - {len(ch['violations'])} card(s) break it: "
                      + ", ".join(ch["violations"][:15]))
        lines += ["", f"COMPANION (outside the 100): {ch['name']} - {ch['condition']} - {status}"]
    fits = [o["name"] for o in rep["options"] if o["ok"]]
    close = [f"{o['name']} ({o['n_bad']} break it)" for o in rep["options"]
             if not o["ok"] and not o["note"] and 0 < o["n_bad"] <= 8]
    if (fits or close) and not (ch and ch["ok"]):
        lines.append("Companion options in these colors: "
                     + "; ".join([f"{n} - deck already qualifies" for n in fits] + close))
    return lines


def _combo_section(details: str) -> str | None:
    """The Commander Spellbook combo check out of the precomputed deck details, for the insight's plan."""
    m = re.search(r"## Combo check[^\n]*\n(.*?)\n## Spellbook power read", details or "", re.S)
    return m.group(1) if m else None


async def _deck_combos(deck: dict) -> str | None:
    """The deck's Commander Spellbook combo check for a new plan: the chat's precomputed one when this
    deck version has it, else a fresh lookup. None when Spellbook can't be reached - the plan then
    works from the card text alone."""
    deck_text = _deck_to_text(deck)
    if deck_text in _DECK_DETAILS_CACHE:
        return _combo_section(_DECK_DETAILS_CACHE[deck_text])
    try:
        combos = str(await TOOL_FUNCTIONS["spellbook_find_combos_in_decklist"](decklist_text=deck_text, limit=12))
    except Exception as e:  # noqa: BLE001 - combos sharpen the plan; never block it
        log_activity(f"INSIGHT combo check failed: {str(e)[:200]}")
        return None
    return None if combos.startswith(("Error", "{'error'")) else combos


# --- Deck insight: the computed DECK ANALYSIS block -------------------------------------------
# Card facts are judged once per card (shared cache), the deck's plan is one Sonnet call per list
# (reused while the list stays close), and coverage / odds are counted in code. The first message
# on a new list waits up to INSIGHT_WAIT seconds; if it isn't done, that turn goes without and the
# next one picks it up.
INSIGHT_WAIT = float(os.getenv("ADVISOR_INSIGHT_WAIT", "75"))
_INSIGHT: dict[str, dict] = {}
_INSIGHT_TASKS: dict[str, asyncio.Task] = {}


def _insight_theme(deck: dict) -> str:
    intake = deck.get("intake") if isinstance(deck.get("intake"), dict) else {}
    return " ".join(str(intake.get("plan") or "").split())[:400]


async def _insight_inputs(deck: dict) -> tuple | None:
    """(commander cards, deck cards one per copy, bracket, theme) as deck_insight.analyze takes them."""
    cmdrs = deck.get("commander") or []
    entries = [(c["name"], min(99, int(c.get("qty") or 1))) for c in deck.get("cards") or [] if c.get("name")]
    full_cmdr = [c for c, _ in await _full_cards([(n, 1) for n in cmdrs])]
    if not full_cmdr:
        return None
    full_deck = [c for c, q in await _full_cards(entries) for _ in range(q)]  # one per copy (basics count)
    bracket = deck.get("bracket") if str(deck.get("bracket") or "").isdigit() else None
    return full_cmdr, full_deck, int(bracket) if bracket else None, _insight_theme(deck) or None


def _log_insight(deck: dict, a: dict, how: str = "") -> None:
    log_activity(f"INSIGHT {' + '.join(deck.get('commander') or [])} b{deck.get('bracket')} ~${a['cost']:.3f} {a['secs']}s"
                 f" - {a.get('plan_note') or ('plan reused' if a.get('plan_reused') else 'plan made')}{how}")


# the basic jobs (Scryfall-tag roles) the player can set, as the plan's core job keys - mirrors the
# deck editor's BASIC_CORE, so a card the player set to "Ramp" counts as the plan's ramp here too
# (hybrid plans count one "interaction" job; older plans split it - the first key the plan has wins)
_BASIC_CORE = {"Ramp": ["ramp"], "Draw": ["card_flow"], "Tutor": ["tutors"], "Recursion": ["recursion"],
               "Target Interaction": ["interaction", "spot_interaction"],
               "Mass Interaction": ["interaction", "mass_interaction"],
               "Protection": ["interaction", "protection"]}


def _basic_core(role, keys: set):
    return next((k for k in _BASIC_CORE.get(role) or [] if k in keys), None)


def _job_overrides(deck: dict, keys: set) -> dict:
    """{lower card name: [plan job keys]} the player set in the editor ([] = no job), the same way the
    deck panel reads them: a job list (older saves: one key or "__none"), else a basic job the plan has."""
    out = {}
    for c in deck.get("cards") or []:
        if not isinstance(c, dict) or not c.get("name"):
            continue
        j = c.get("job")
        if isinstance(j, list):
            ks = [k for k in j if isinstance(k, str) and k in keys]
            if j and not ks:  # set under an older plan whose jobs are gone: the plan's own jobs stand
                continue
        elif j == "__none":
            ks = []
        elif isinstance(j, str) and j in keys:
            ks = [j]
        elif _basic_core(c.get("role"), keys):
            ks = [_basic_core(c["role"], keys)]
        else:
            continue
        out[str(c["name"]).lower()] = ks
    return out


def _with_overrides(deck: dict, a: dict) -> dict:
    return deck_insight.apply_overrides(a, _job_overrides(deck, {j["key"] for j in a.get("jobs") or []}))


async def _insight_lines(deck: dict, deck_text: str, details: str = "") -> list[str]:
    cmdrs = deck.get("commander") or []
    if not cmdrs or os.getenv("ADVISOR_INSIGHT", "1") == "0":
        return []
    key = f"{deck_text}#b{deck.get('bracket')}#{_insight_theme(deck)}"
    if key in _INSIGHT:
        return deck_insight.context_lines(_with_overrides(deck, _INSIGHT[key]))
    task = _INSIGHT_TASKS.get(key)
    if task is None:
        inputs = await _insight_inputs(deck)
        if not inputs:
            return []
        full_cmdr, full_deck, bracket, theme = inputs
        task = asyncio.create_task(asyncio.to_thread(
            deck_insight.analyze, full_cmdr, full_deck, bracket, theme,
            lambda m: None, False, _combo_section(details)))
        _INSIGHT_TASKS[key] = task
    try:
        a = await asyncio.wait_for(asyncio.shield(task), timeout=INSIGHT_WAIT)
    except asyncio.TimeoutError:
        return ["", "# DECK ANALYSIS - still being computed for this list; it will be in the context from the "
                    "next message. Until then, reason from the card text and the counts above."]
    except Exception as e:  # noqa: BLE001 - analysis is an extra; never break the turn
        _INSIGHT_TASKS.pop(key, None)
        log_activity(f"INSIGHT failed for {' + '.join(cmdrs)}: {str(e)[:200]}")
        return []
    if key not in _INSIGHT:
        _INSIGHT[key] = a
        _INSIGHT_TASKS.pop(key, None)
        _log_insight(deck, a)
    return deck_insight.context_lines(_with_overrides(deck, a))


async def _deck_context(deck) -> tuple[str, str, str | None]:
    """(CURRENT DECK block, canonical deck text, commander identity) - empty when no deck."""
    if not isinstance(deck, dict) or not deck.get("cards"):
        return "", "", None
    deck_text = _deck_to_text(deck)
    if deck_text not in _DECK_DETAILS_CACHE:
        # Card details + the combo check + Spellbook's bracket read are deterministic lookups:
        # run them together here (once per deck version) instead of spending model turns on them.
        details, combos, bracket_read, _ = await asyncio.gather(
            TOOL_FUNCTIONS["scryfall_get_decklist_details"](decklist_text=deck_text),
            TOOL_FUNCTIONS["spellbook_find_combos_in_decklist"](decklist_text=deck_text, limit=12),
            TOOL_FUNCTIONS["spellbook_estimate_bracket"](decklist_text=deck_text),
            _completions(deck_text))  # warms the combo-completion check for this deck version
        failed = any(str(x).startswith(("Error", "{'error'")) for x in (details, combos, bracket_read))
        if str(details).startswith("Error"):
            details = "(Card details unavailable right now - use scryfall_get_decklist_details with @deck.)"
        analysis = ["", "PRECOMPUTED FOR THIS DECK VERSION (already run - don't call these tools for the deck "
                    "itself; re-run them with @deck only if the player asks you to double-check):",
                    "## Combo check (spellbook_find_combos_in_decklist)", str(combos),
                    "## Spellbook power read (spellbook_estimate_bracket)", str(bracket_read)]
        details = str(details) + "\n" + "\n".join(analysis)
        if not details.startswith("(Card details unavailable"):
            # The exact rules behind the deck's tricky interactions, next to the cards they govern.
            details += rules_hooks.deck_block(details, await get_rules_collection_async())
        if not failed:
            _DECK_DETAILS_CACHE[deck_text] = details
    else:
        details = _DECK_DETAILS_CACHE[deck_text]
    cards = deck.get("cards") or []
    cmdrs = deck.get("commander") or []
    bracket = deck.get("bracket")
    total = sum(int(c.get("qty") or 1) for c in cards)
    lines = [
        "# CURRENT DECK (live from the player's deck editor - authoritative, see instructions)",
        f"Commander: {' + '.join(cmdrs) if cmdrs else 'NOT SET in the editor - infer it from the conversation or ask'}",
        f"Target bracket: {bracket if bracket else 'not set'} | Cards: {total}",
    ]
    overrides = [f"{c['name']} -> {c['role']}" for c in cards if c.get("role")]
    if overrides:
        lines.append("Player-assigned roles (their read of the deck - respect it): " + "; ".join(sorted(overrides)))
    def _jobs_of(j):  # a list of job keys ([] = no job); older saves hold one key or "__none"
        if isinstance(j, list):
            ks = [str(k)[:60] for k in j if isinstance(k, str) and k][:8]
            return ", ".join(ks) if ks else "no job"
        return "no job" if j == "__none" else str(j)[:60]
    jobs = [f"{c['name']} -> {_jobs_of(c['job'])}"
            for c in cards if isinstance(c.get("job"), (str, list)) and c.get("job") is not None and c.get("job") != ""]
    if jobs:
        lines.append("Player-assigned plan jobs (the jobs they say the card does here - the DECK ANALYSIS counts "
                     "below already use these, the same numbers their deck panel shows): " + "; ".join(sorted(jobs)))
    tagged = [f"{c['name']} #{' #'.join(c['tags'])}" for c in cards if c.get("tags")]
    if tagged:
        lines.append("Player tags: " + "; ".join(sorted(tagged)))
    lines += _brief_lines(deck.get("intake"))
    maybe = [m for m in (deck.get("maybe") or []) if isinstance(m, dict) and (m.get("add") or m.get("cut"))][:30]
    if maybe:
        lines.append("Player's MAYBE BOARD (cards they're considering - NOT in the deck or the 100; a soft yes, "
                     "see MAYBE in your instructions): "
                     + "; ".join(f"cut {m['cut']} for {m['add']}" if m.get("cut") and m.get("add")
                                 else f"add {m['add']}" if m.get("add") else f"cut {m['cut']}" for m in maybe))
    lines += rulebreakers.context_lines(cmdrs, deck.get("cards"), set(_deck_identity(deck) or "") - {"C"})
    lines += await _companion_and_stats_lines(deck)
    lines += deck_checks.color_lines(cards, _deck_identity(deck) or "")
    lines += _build_lines(deck)
    lines += await _insight_lines(deck, deck_text, details)  # computed deck analysis (coverage, lines, odds)
    lines += ["", "Decklist:", deck_text, "", details]
    return "\n".join(lines), deck_text, _deck_identity(deck)


def _decisions_summary(m: dict) -> str:
    """What this assistant turn put in front of the player and what they decided - the
    tool calls themselves aren't in the history, so the model would otherwise forget."""
    out = []
    props = [p for p in (m.get("proposals") or []) if isinstance(p, dict)][:12]
    if props:
        mark = {"accepted": "ACCEPTED", "rejected": "REJECTED",
                "maybe": "MAYBE = a soft yes: they like it but want more context before committing - what the "
                         "deck needs in that slot, how it compares - or want to see other options (it's on their "
                         "Maybe board, NOT in the deck)",
                "skipped": "SKIPPED (they moved on without deciding - it's not in the deck)",
                "unsure": "UNDECIDED CUT - they're not sure about cutting it; it stays in the deck. Weigh it "
                          "again later or offer another cut for that slot",
                "superseded": "REPLACED - they asked you to reconsider and your re-proposal replaced it",
                "withdrawn": "WITHDRAWN - they pushed back and you agreed to drop it",
                "pending": "still open - they haven't decided it yet; don't re-propose it"}
        rows = []
        for p in props:
            what = " / ".join(x for x in (f"cut {p.get('cut')}" if p.get("cut") else "",
                                          (f"add {p.get('qty')}x {p.get('add')}" if (p.get("qty") or 1) > 1
                                           else f"add {p.get('add')}") if p.get("add") else "") if x)
            why = " ".join(str(p.get("note") or "").split())[:240]
            rc = p.get("reconsider") if isinstance(p.get("reconsider"), dict) else None
            pushed = ""
            if rc:
                pushed = (f" (they pushed back: \"{' '.join(str(rc.get('note') or '').split())[:240]}\" - you"
                          f" re-judged it: {rc.get('verdict')}"
                          + (f", changed from {rc.get('was')}" if rc.get("was") else "")
                          + f" - \"{' '.join(str(rc.get('answer') or '').split())[:300]}\")")
            rows.append(f"{what} -> {mark.get(p.get('status'), 'undecided')}"
                        + (f" (player's reason: \"{why}\")" if why and not rc else "") + pushed)
        out.append("[Your proposals and the player's decisions: " + "; ".join(rows)
                   + ". Don't re-propose rejected ones, and learn from their reasons - they tell you what "
                   "this player values.]")
    sd = m.get("startDeck")
    if isinstance(sd, dict) and sd.get("commander"):
        names = " + ".join(str(c.get("name") if isinstance(c, dict) else c) for c in sd["commander"])[:200]
        st = {"created": "they CREATED it - it's now their CURRENT DECK",
              "declined": "they declined for now",
              "skipped": "they moved on without creating it"}.get(sd.get("status"), "not decided yet")
        out.append(f"[You offered to start a deck with {names} as commander - {st}.]")
    q = m.get("question")
    if isinstance(q, dict) and q.get("question"):
        out.append(f"[You asked: \"{str(q['question'])[:200]}\" - options: {', '.join(map(str, q.get('options') or []))[:300]}"
                   + (f" - they answered by typing: {str(q.get('answer'))[:200]}]" if q.get("answer") and q.get("typed")
                      else f" - they picked: {str(q.get('answer'))[:200]}, and added: \"{str(q.get('comment'))[:400]}\" "
                           "(their note qualifies the pick - honor both)]" if q.get("answer") and q.get("comment")
                      else f" - they answered: {str(q.get('answer'))[:200]}]" if q.get("answer")
                      else " - they skipped it]" if q.get("skipped") else "]"))
    return ("\n\n" + "\n".join(out)) if out else ""


def _collapse_pasted_decklist(text: str) -> str:
    """With a live deck present, an old pasted list is stale and competes with it (e.g. a
    paste that still had the maybeboard). Replace the list lines with a pointer."""
    if len(_DECK_LINE.findall(text)) < 15:
        return text
    kept = [ln for ln in text.splitlines() if not _DECK_LINE.match(ln)]
    kept.append("[decklist pasted here - superseded by the CURRENT DECK block]")
    return "\n".join(ln for ln in kept if ln.strip())


# --- Session memory: condense the old part of long chats ---------------------
MEMORY_TRIGGER_CHARS = 100_000  # verbatim transcript size (~25k tokens) that triggers condensing
MEMORY_KEEP_RECENT = 6          # the last N messages always stay verbatim

MEMORY_PROMPT = """You maintain the SESSION MEMORY for a Commander (EDH) deckbuilding chat between a player and an AI advisor. Older messages are about to be removed from the advisor's context, so this memory is ALL the advisor will know about them. Merge the existing memory (if any) with the conversation excerpt into ONE updated memory.

Write these sections (omit a section only if there is truly nothing for it):
## Player & deck goals - commander, gameplan, win conditions, target bracket, budget, playgroup/meta notes
## Constraints & preferences - hard rules the player set (pet cards to keep, cards they don't own, styles they dislike, bracket rules to respect)
## Decisions made - changes the player accepted or made, with the one-line reason
## Rejected suggestions - cards/ideas the player turned down, with their reason (the advisor must not re-suggest these)
## Key findings - concrete analysis results worth keeping: bracket estimate, combos found, land/ramp/draw counts, structural problems identified
## Open threads - questions still unanswered, things the player said they'd come back to

Rules: keep card names EXACT. Keep numbers exact. Only record what the excerpt/memory actually says - never invent. Drop pleasantries, tool chatter, and anything superseded by a later decision. Be dense: short bullets, no prose padding. Output only the memory."""


async def _condense_memory(prev_memory: str, excerpt: list[dict]) -> str:
    transcript = "\n\n".join(f"[{m['role'].upper()}]\n{m['content']}" for m in excerpt)
    msg = (f"EXISTING MEMORY:\n{prev_memory or '(none yet)'}\n\n"
           f"CONVERSATION EXCERPT TO FOLD IN:\n{transcript}")
    resp = await aclient.messages.create(
        model=REVIEW_MODEL, max_tokens=4000, system=MEMORY_PROMPT,
        messages=[{"role": "user", "content": msg}],
        extra_body={"output_config": {"effort": "medium"}},
    )
    u = resp.usage
    pin, pout = PRICES[REVIEW_MODEL]
    log_activity(f"MEMORY condensed {len(excerpt)} msgs in={u.input_tokens} out={u.output_tokens} "
                 f"~${u.input_tokens * pin + u.output_tokens * pout:.4f}")
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def _cache_last(messages: list) -> list:
    """Return messages with a cache breakpoint on the last block, so the whole conversation
    prefix (system + tools + prior turns, incl. big deck details) is read from cache on the
    next call instead of re-billed. messages[-1] is always a user message at call time."""
    if not messages:
        return messages
    out = list(messages)
    last = dict(out[-1])
    content = last.get("content")
    if isinstance(content, str):
        last["content"] = [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}]
    elif isinstance(content, list) and content and isinstance(content[-1], dict):
        nc = [dict(b) if isinstance(b, dict) else b for b in content]
        nc[-1] = {**nc[-1], "cache_control": {"type": "ephemeral"}}
        last["content"] = nc
    else:
        return messages
    out[-1] = last
    return out


async def agent_stream(session_id: str, messages: list, model: str = REVIEW_MODEL, extra: dict = None,
                       system: list | None = None, deck_text: str = "", deck_identity: str | None = None,
                       deck: dict | None = None, user: str = "", deck_block: str = ""):
    convo = list(messages)  # the conversation as it came in, before tool turns are appended (for the review)
    proposals_shown: list = []
    if extra is None:
        extra = REVIEW_EXTRA
    if system is None:
        system = _cached_system()
    # Cards already IN the deck may be discussed even if off-color ("Beastmaster Ascension
    # is illegal here, cut it") - the guardrail only polices new recommendations.
    in_deck = set()
    for ln in deck_text.splitlines():
        name = ln.split(" ", 1)[-1].strip().lower()
        in_deck.update({name, name.split(" // ")[0]})

    def _not_in_deck(off):
        if not off:
            return off
        off = [c for c in off if (c.get("name") or "").lower() not in in_deck
               and (c.get("name") or "").lower().split(" // ")[0] not in in_deck]
        return off or None
    """
    Drives the Claude tool-use loop. Tool-call turns stream status live; the FINAL
    answer is buffered and validated for color-identity legality BEFORE it is shown,
    and regenerated if any off-identity card slipped in - so an illegal recommendation
    never reaches the user.
    """
    yield _sse("session", {"session_id": session_id})
    identity_retries = 0
    # Authoritative commander identity: from the deck editor when a commander is set there,
    # else captured from the model's tool args below.
    if deck_identity:
        yield _sse("identity", {"identity": deck_identity})
    usage_in = usage_out = usage_cr = usage_cw = usage_cw1h = 0  # uncached in / out / cache-read / cache-write (of which 1h)
    tools_used: list[str] = []
    kept_parts: list[str] = []  # answer text written before a question/proposal (kept, see below)
    t_start = time.monotonic()
    timeline: list[str] = []  # per turn: "model <secs>s/<out tokens>" [+ "<n> tools <secs>s"]

    def _tally(u):
        nonlocal usage_in, usage_out, usage_cr, usage_cw, usage_cw1h
        if not u:
            return
        usage_in += getattr(u, "input_tokens", 0) or 0
        usage_cr += getattr(u, "cache_read_input_tokens", 0) or 0
        usage_cw += getattr(u, "cache_creation_input_tokens", 0) or 0
        usage_cw1h += getattr(getattr(u, "cache_creation", None), "ephemeral_1h_input_tokens", 0) or 0
        usage_out += getattr(u, "output_tokens", 0) or 0

    try:
        for _ in range(MAX_ITERATIONS + MAX_IDENTITY_RETRIES):
            turn_parts = []
            t_turn = time.monotonic()
            async with aclient.messages.stream(
                model=model,
                max_tokens=MAX_TOKENS,
                system=system,   # cached: prompt (+ memory + live deck)
                tools=TOOLS + UI_TOOLS,
                messages=_cache_last(messages),  # cache the conversation prefix
                extra_body=extra,
            ) as stream:
                pending, last_flush, streamed = "", time.monotonic(), False
                async for event in _with_heartbeat(stream):
                    if event is None:
                        yield HEARTBEAT
                    elif (
                        event.type == "content_block_delta"
                        and getattr(event.delta, "type", None) == "text_delta"
                    ):
                        turn_parts.append(event.delta.text)
                        if STREAM_ANSWERS:  # batch deltas so the page re-renders a few times/sec
                            pending += event.delta.text
                            if len(pending) >= STREAM_FLUSH_CHARS or time.monotonic() - last_flush > STREAM_FLUSH_SECS:
                                yield _sse("text", {"text": pending})
                                pending, last_flush, streamed = "", time.monotonic(), True
                if pending:
                    yield _sse("text", {"text": pending})
                    streamed = True
                final = await stream.get_final_message()

            _tally(getattr(final, "usage", None))
            timeline.append(f"model {time.monotonic() - t_turn:.0f}s/"
                            f"{getattr(getattr(final, 'usage', None), 'output_tokens', 0) or 0}")

            messages.append({"role": "assistant", "content": final.content})

            if final.stop_reason == "tool_use":
                # Suppress the model's mid-process narration on tool-call turns
                # (the "let me refine this search" chatter) - the tool trace shows
                # what's happening; only the final answer turn streams to the user.

                tool_blocks = [b for b in final.content if b.type == "tool_use"]
                turn_text = "".join(turn_parts).strip()
                if any(b.name in UI_TOOL_NAMES for b in tool_blocks):
                    # Text written before a question/proposal IS the answer (analysis, then
                    # "which way?") - keep it, don't treat it as tool chatter.
                    if turn_text:
                        kept_parts.append(turn_text)
                        if streamed:
                            yield _sse("text", {"text": "\n\n"})  # separates it from what follows
                elif streamed:  # "let me look that up" before a data lookup - take it back,
                    # but only back to the answer text already kept from earlier turns
                    keep = "\n\n".join(kept_parts)
                    yield _sse("reset", {"keep": keep + "\n\n" if keep else ""})
                tools_used.extend(b.name for b in tool_blocks)
                for block in tool_blocks:
                    # Capture the commander identity the model passes to its tools -
                    # authoritative for the color-identity guardrail (doesn't depend on
                    # the %%IDENTITY%% marker, which the model sometimes forgets).
                    ci = (block.input or {}).get("commander_identity")
                    if ci and not deck_identity:
                        deck_identity = ci
                        yield _sse("identity", {"identity": ci})
                    if block.name not in UI_TOOL_NAMES:
                        yield _sse("status", {"tool": block.name, "input": _short_input(block.input)})

                # Interactive tools put UI in front of the player (and can't run in the
                # parallel pool - they emit events), so handle them first.
                ui_results = {}
                t_ui = time.monotonic()
                for block in tool_blocks:
                    if block.name == "propose_changes":
                        if not deck:
                            ui_results[block.id] = ("No deck is loaded in the player's editor, so proposals can't "
                                                    "be shown. If they're building a new deck, call start_deck "
                                                    "first; otherwise give your suggestions in prose.")
                            continue
                        shown, refused = await _validate_proposals((block.input or {}).get("changes"), deck, deck_identity)
                        if shown:
                            proposals_shown.extend(shown)
                            yield _sse("proposals", {"items": shown})
                        desc = lambda it: " / ".join(x for x in (f"cut {it['cut']}" if it.get("cut") else "",
                                                                 f"add {it['add']}" if it.get("add") else "") if x)
                        ui_results[block.id] = (
                            (f"Shown to the player as accept/reject cards: {'; '.join(desc(i) for i in shown)}. "
                             "Don't repeat them as a list - refer to them briefly; the player decides in the panel "
                             "BELOW your message (say 'below', never 'above')."
                             if shown else "Nothing was shown.")
                            + (f" REFUSED (not shown): {'; '.join(refused)}. Fix or drop these." if refused else ""))
                        log_activity(f"PROPOSE sid={session_id[:8]} shown={len(shown)} refused={len(refused)}"
                                     + (f" ({'; '.join(refused)})" if refused else "")
                                     + _recommander_hits(session_id, [i["add"] for i in shown if i.get("add")]))
                    elif block.name == "ask_player":
                        inp = block.input or {}
                        opts = [" ".join(str(o).split())[:120] for o in (inp.get("options") or [])][:6]
                        yield _sse("question", {"id": uuid.uuid4().hex[:8], "question": str(inp.get("question") or "")[:500],
                                                "options": opts, "multi": bool(inp.get("allow_multiple"))})
                        ui_results[block.id] = ("The question is on screen with answer buttons BELOW your message. End "
                                                "your turn now (a sentence or two at most; if you point at the buttons, "
                                                "say 'below', never 'above') and wait for their answer.")
                    elif block.name == "start_deck":
                        ui_results[block.id], offer = await _start_deck_offer(block.input or {}, deck)
                        if offer:
                            yield _sse("start_deck", offer)
                        log_activity(f"STARTDECK sid={session_id[:8]} "
                                     + (", ".join(c["name"] for c in offer["commander"]) if offer else "refused"))
                    elif block.name == "remember_about_player":
                        note = (block.input or {}).get("note")
                        ui_results[block.id] = _remember_note(user, note)
                        if user and ui_results[block.id].startswith("Saved"):
                            yield _sse("remembered", {"note": _clean_note(note)})

                async def _run(block):
                    if block.id in ui_results:
                        return ui_results[block.id]
                    func = TOOL_FUNCTIONS.get(block.name)
                    if func is None:
                        return f"Unknown tool: {block.name}"
                    args = dict(block.input or {})
                    # "@deck" (or no list at all) -> the exact editor list, so the model
                    # never retypes 100 lines (and can't drop cards doing it).
                    if block.name in DECKLIST_TOOLS and deck_text and (
                            (args.get("decklist_text") or "").strip() == DECK_REF
                            or not (args.get("decklist_text") or args.get("decklist_url"))):
                        args["decklist_text"] = deck_text
                        args.pop("decklist_url", None)
                    if block.name == "recommander_suggest" and isinstance(deck, dict):
                        cmdrs = deck.get("commander") or []
                        if cmdrs and not args.get("commander"):
                            args["commander"] = cmdrs[0]
                            if len(cmdrs) > 1 and not args.get("partner"):
                                args["partner"] = cmdrs[1]
                    try:
                        result = await func(**args)
                    except Exception as e:
                        return f"Error running {block.name}: {e}"
                    if block.name == "recommander_suggest":
                        _note_recommander(session_id, result)
                    if block.name == "scryfall_get_card" and isinstance(result, str):
                        result += rules_hooks.tool_notes(result)  # rules notes for tricky card text
                    if block.name in COMBO_NOTE_TOOLS and deck_text and isinstance(result, str):
                        result += deck_checks.tool_note(result, await _completions(deck_text))
                    if block.name in COMBO_NOTE_TOOLS and block.name != "scryfall_get_decklist_details" \
                            and isinstance(result, str):
                        result += card_power.tool_note(result)  # raw power grades for the cards shown
                    return result

                if time.monotonic() - t_ui >= 1:
                    timeline[-1] += f" -> ui {time.monotonic() - t_ui:.0f}s"
                t_tools = time.monotonic()
                tools_task = asyncio.ensure_future(asyncio.gather(*(_run(b) for b in tool_blocks)))
                while not (await asyncio.wait({tools_task}, timeout=HEARTBEAT_SECS))[0]:
                    yield HEARTBEAT  # slow tools (Spellbook, big Scryfall batches) keep the tunnel open
                results = tools_task.result()
                timeline[-1] += f" -> {len(tool_blocks)} tool{'s' if len(tool_blocks) > 1 else ''} {time.monotonic() - t_tools:.0f}s"
                messages.append({
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": b.id, "content": r}
                        for b, r in zip(tool_blocks, results)
                    ],
                })
                continue

            # ---- Final answer turn: validate color identity BEFORE showing it ----
            answer_text = "\n\n".join(kept_parts + ["".join(turn_parts)]).strip()
            streamed = streamed or bool(kept_parts and STREAM_ANSWERS)
            if final.stop_reason == "max_tokens":
                log_activity(f"TRUNCATED sid={session_id[:8]} hit max_tokens={MAX_TOKENS} "
                             f"({len(answer_text)} chars of answer)")
                if not answer_text.strip():
                    yield _sse("error", {"message": "The advisor ran out of room while thinking this through "
                                                    "and didn't get to an answer - try asking again, or narrow "
                                                    "the question."})
                    break
                answer_text += "\n\n_(Answer cut off at the length limit.)_"
                if STREAM_ANSWERS:
                    yield _sse("text", {"text": "\n\n_(Answer cut off at the length limit.)_"})
            t_check = time.monotonic()
            try:
                off = _not_in_deck(await _check_off_color(answer_text, deck_identity, deck))
            except Exception:
                off = None
            if time.monotonic() - t_check >= 1:
                timeline.append(f"color check {time.monotonic() - t_check:.0f}s")
            reviewed = False
            if ANSWER_REVIEW and deck_block and answer_text and final.stop_reason != "max_tokens":
                t_rev = time.monotonic()
                yield _sse("status", {"tool": "answer check", "input": "checking the reply against your deck"})
                named = [n for n in dict.fromkeys(re.findall(r"\[\[([^\]]+)\]\]", answer_text))
                         if n.lower() not in in_deck and n.lower().split(" // ")[0] not in in_deck][:10]
                named_txt = ""
                if named:
                    try:
                        named_txt = "\n".join(
                            f"- {c.get('name')} {c.get('mana_cost') or ''} - {c.get('type_line', '')}"
                            + (f" [raw power {card_power.label(card_power.lookup([c.get('name', '')]).get(card_power.key(c.get('name', ''))))}]"
                               if card_power.lookup([c.get('name', '')]) else "") + ": "
                            + " // ".join(f.get("oracle_text", "") for f in (c.get("card_faces") or [c])).replace("\n", " ")
                            for c, _ in await _full_cards([(n, 1) for n in named]))
                    except Exception:
                        named_txt = ""
                rev_task = asyncio.ensure_future(
                    answer_review.review(aclient, answer_text, deck_block, convo, proposals_shown, named_txt))
                while not (await asyncio.wait({rev_task}, timeout=HEARTBEAT_SECS))[0]:
                    yield HEARTBEAT
                issues, rev_cost = rev_task.result()
                new_text, applied = answer_review.apply(answer_text, issues) if issues else (answer_text, [])
                timeline.append(f"review {time.monotonic() - t_rev:.0f}s/{len(applied)} edits")
                if applied:
                    answer_text, reviewed = new_text, True
                    log_activity(f"REVIEW sid={session_id[:8]} ~${rev_cost:.3f} "
                                 + " | ".join(f"{i['kind']}: {i['problem'][:120]}" for i in applied))
                else:  # log the cost of clean reviews too, or the spend log under-counts them
                    log_activity(f"REVIEW sid={session_id[:8]} ~${rev_cost:.3f} no edits")
            # a recommended card that completes a combo the answer didn't name gets a note underneath
            combo_note = deck_checks.answer_note(answer_text, await _completions(deck_text), in_deck) if deck_text else ""

            if STREAM_ANSWERS:
                # Already on screen: strike any off-identity picks after the fact.
                if off:
                    off_names = [c["name"] for c in off]
                    fixed = _strip_off_color_lines(answer_text, off_names) + (
                        f"\n\n_(Removed {len(off)} off-identity card{'s' if len(off) > 1 else ''} "
                        f"from the recommendations: {', '.join(off_names)}.)_") + combo_note
                    yield _sse("replace", {"text": fixed})
                    yield _sse("warning", {"cards": off})
                    log_activity(f"OFFCOLOR sid={session_id[:8]} stripped after streaming: {', '.join(off_names)}")
                elif not streamed and answer_text:
                    yield _sse("text", {"text": answer_text + combo_note})
                elif reviewed:
                    yield _sse("replace", {"text": answer_text + combo_note})
                elif combo_note:
                    yield _sse("text", {"text": combo_note})
                if combo_note:
                    log_activity(f"COMBONOTE sid={session_id[:8]} {combo_note.strip()[:200]}")
                break

            if off and identity_retries < MAX_IDENTITY_RETRIES:
                identity_retries += 1
                bad = ", ".join(f"{c['name']} ({c['identity']})" for c in off)
                yield _sse("status", {"tool": "color-identity check",
                                      "input": f"off-identity found ({bad}) - revising"})
                messages.append({"role": "user", "content": (
                    "STOP - your previous answer recommended cards that are ILLEGAL in "
                    f"this deck's color identity: {bad}. Rewrite your ENTIRE previous "
                    "answer, removing every one of those cards and replacing each with a "
                    "legal in-identity alternative (verify replacements with "
                    "scryfall_search_cards using commander_identity). Do not mention the "
                    "illegal cards at all. Keep the same %%IDENTITY%% marker and format."
                )})
                continue  # regenerate; do NOT show the bad answer

            # Clean (or out of retries) - now it's safe to show.
            if off:
                # Out of retries but still off-color: physically strip the illegal
                # recommendations, then flag what was removed.
                off_names = [c["name"] for c in off]
                answer_text = _strip_off_color_lines(answer_text, off_names)
                answer_text += (
                    f"\n\n_(Removed {len(off)} off-identity card"
                    f"{'s' if len(off) > 1 else ''} that couldn't be legally replaced: "
                    f"{', '.join(off_names)}.)_"
                )
            if answer_text:
                yield _sse("text", {"text": answer_text + combo_note})
            if off:
                yield _sse("warning", {"cards": off})
            break
        else:
            # Ran out of tool-turns - don't discard the work. Force one final answer
            # with tools OFF so the model must synthesize from what it already gathered.
            messages.append({"role": "user", "content": (
                "Stop calling tools now and write your best complete answer using everything "
                "you've already gathered above.")})
            final_parts = []
            async with aclient.messages.stream(
                model=model, max_tokens=MAX_TOKENS, system=system,
                messages=_cache_last(messages), extra_body=extra,
            ) as stream:
                pending, last_flush, streamed = "", time.monotonic(), False
                async for event in _with_heartbeat(stream):
                    if event is None:
                        yield HEARTBEAT
                    elif (event.type == "content_block_delta"
                            and getattr(event.delta, "type", None) == "text_delta"):
                        final_parts.append(event.delta.text)
                        if STREAM_ANSWERS:
                            pending += event.delta.text
                            if len(pending) >= STREAM_FLUSH_CHARS or time.monotonic() - last_flush > STREAM_FLUSH_SECS:
                                yield _sse("text", {"text": pending})
                                pending, last_flush, streamed = "", time.monotonic(), True
                if pending:
                    yield _sse("text", {"text": pending})
                    streamed = True
                fmsg = await stream.get_final_message()
            _tally(getattr(fmsg, "usage", None))
            answer_text = "\n\n".join(kept_parts + ["".join(final_parts)]).strip()
            streamed = streamed or bool(kept_parts and STREAM_ANSWERS)
            try:
                off = _not_in_deck(await _check_off_color(answer_text, deck_identity, deck))
            except Exception:
                off = None
            if off:
                off_names = [c["name"] for c in off]
                answer_text = _strip_off_color_lines(answer_text, off_names)
                answer_text += (f"\n\n_(Removed {len(off)} off-identity card"
                                f"{'s' if len(off) > 1 else ''}: {', '.join(off_names)}.)_")
            if streamed:
                if off:
                    yield _sse("replace", {"text": answer_text})
            elif answer_text:
                yield _sse("text", {"text": answer_text})
            if off:
                yield _sse("warning", {"cards": off})

        cost = usage_cost(model, usage_in, usage_cr, usage_cw - usage_cw1h, usage_cw1h, usage_out)
        tool_summary = ", ".join(f"{t}x{tools_used.count(t)}" for t in dict.fromkeys(tools_used)) or "none"
        short_model = model.replace("claude-", "")
        log_activity(
            f"ANSWER sid={session_id[:8]} [{short_model}] in={usage_in} cache_r={usage_cr} "
            f"cache_w={usage_cw} out={usage_out} ~${cost:.4f} | {time.monotonic() - t_start:.0f}s "
            f"[{' | '.join(timeline)}] | tools: {tool_summary}"
        )
        yield _sse("done", {})
    except anthropic.APIError as e:
        log_activity(f"ERROR  sid={session_id[:8]} API error: {e}")
        yield _sse("error", {"message": f"API error: {e}"})
    except asyncio.CancelledError:
        # the browser/tunnel went away mid-answer - worth knowing when someone says "it errored"
        log_activity(f"ABORT  sid={session_id[:8]} client disconnected mid-answer "
                     f"(out={usage_out} tokens so far, tools: {', '.join(tools_used) or 'none'})")
        raise
    except Exception as e:
        log_activity(f"ERROR  sid={session_id[:8]} {type(e).__name__}: {e}")
        yield _sse("error", {"message": str(e)})


# =============================================================================
# FASTAPI APP
# =============================================================================

from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load both RAG collections so the first query isn't a cold-start stall."""
    async def _preload():
        try:
            await get_rules_collection_async()
        except Exception as e:
            print(f"Rules preload error: {e}", flush=True)
        try:
            await get_theory_collection_async()
        except Exception as e:
            print(f"Theory preload error: {e}", flush=True)
        print("RAG preload complete.", flush=True)

    async def _format_lists_daily():
        while True:
            try:
                await _load_format_lists()
            except Exception as e:
                print(f"Format lists error: {e}", flush=True)
            await asyncio.sleep(24 * 3600)

    asyncio.create_task(_preload())
    asyncio.create_task(_format_lists_daily())
    yield


app = FastAPI(title="MTG Deckbuilding Advisor", lifespan=lifespan)
app.add_middleware(
    SessionMiddleware,
    secret_key=_session_secret(),
    session_cookie="advisor_session",
    max_age=SESSION_MAX_AGE,
    same_site="lax",
    https_only=True,  # browsers still accept Secure cookies on http://localhost
)


@app.exception_handler(LoginRequired)
async def _login_required(request: Request, exc: LoginRequired):
    # Page loads bounce to the login screen; API calls get a 401 the UI handles.
    if request.method == "GET" and "text/html" in request.headers.get("accept", ""):
        return RedirectResponse("/login", status_code=303)
    return JSONResponse({"error": "login required"}, status_code=401)


@app.get("/healthz")
async def healthz():
    """Unauthenticated liveness probe for the supervisor script."""
    return {"ok": True}


def _login_attempts_blocked(request: Request):
    """(client, fails, first_ts, blocked?) for the shared brute-force brake (login + sign-up)."""
    client = _client_key(request)
    fails, first = _login_fails.get(client, (0, 0.0))
    if fails and time.time() - first > LOGIN_LOCKOUT_SECS:
        fails, first = 0, 0.0  # window expired
    return client, fails, first, fails >= LOGIN_MAX_FAILS


async def _form(request: Request) -> dict:
    from urllib.parse import parse_qs
    form = parse_qs((await request.body()).decode("utf-8", "replace"))
    return {k: v[0] for k, v in form.items()}


@app.get("/login")
async def login_page(request: Request):
    if not AUTH_ENABLED or _valid_user(request.session.get("user")):
        return RedirectResponse("/", status_code=303)
    return HTMLResponse(LOGIN_FILE.read_text(encoding="utf-8"))


@app.post("/login")
async def login_submit(request: Request):
    if not AUTH_ENABLED:
        return RedirectResponse("/", status_code=303)
    client, fails, first, blocked = _login_attempts_blocked(request)
    if blocked:
        return RedirectResponse("/login?e=locked", status_code=303)

    form = await _form(request)
    user = (form.get("username") or "").strip()
    who = await asyncio.to_thread(_check_password, user, form.get("password") or "")
    if who:
        _login_fails.pop(client, None)
        request.session.clear()
        request.session["user"] = who
        log_activity(f"login ok user={who}")
        return RedirectResponse("/", status_code=303)

    _login_fails[client] = (fails + 1, first or time.time())
    log_activity(f"login FAILED user={user!r} client={client}")
    await asyncio.sleep(1)  # slow down guessing
    return RedirectResponse("/login?e=bad", status_code=303)


@app.get("/signup")
async def signup_page(request: Request):
    if not SITE_CODE:
        return RedirectResponse("/login", status_code=303)
    if _valid_user(request.session.get("user")):
        return RedirectResponse("/", status_code=303)
    return HTMLResponse(SIGNUP_FILE.read_text(encoding="utf-8"))


@app.post("/signup")
async def signup_submit(request: Request):
    if not SITE_CODE:
        return RedirectResponse("/login", status_code=303)
    client, fails, first, blocked = _login_attempts_blocked(request)
    if blocked:
        return RedirectResponse("/signup?e=locked", status_code=303)
    form = await _form(request)
    user = (form.get("username") or "").strip()
    if not secrets.compare_digest((form.get("code") or "").encode(), SITE_CODE.encode()):
        _login_fails[client] = (fails + 1, first or time.time())
        log_activity(f"signup FAILED (wrong site code) user={user!r} client={client}")
        await asyncio.sleep(1)
        return RedirectResponse("/signup?e=code", status_code=303)
    if (form.get("password") or "") != (form.get("confirm") or ""):
        return RedirectResponse("/signup?e=mismatch", status_code=303)
    try:
        who = await asyncio.to_thread(accounts.create, user, form.get("password") or "", set(ACCOUNTS))
    except accounts.AccountError as e:
        return RedirectResponse(f"/signup?e={e.code}", status_code=303)
    _login_fails.pop(client, None)
    request.session.clear()
    request.session["user"] = who
    log_activity(f"signup ok user={who} client={client}")
    return RedirectResponse("/", status_code=303)


@app.get("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login" if AUTH_ENABLED else "/", status_code=303)


# Per-player flags that follow the account across devices (user_prefs.json, gitignored), keyed by
# lowercased username so .env logins and self-service accounts share one store. Today: whether the
# player has seen the welcome card + tour. On the login-free dev server there's no user, so the
# page falls back to localStorage.
USER_PREFS_FILE = Path(os.getenv("ADVISOR_USER_PREFS_FILE") or paths.ROOT / "user_prefs.json")
_user_prefs_lock = asyncio.Lock()


def _load_user_prefs() -> dict:
    try:
        return json.loads(USER_PREFS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@app.get("/me")
async def me(request: Request, _: None = Depends(require_auth)):
    user = request.session.get("user")
    onboarded = bool(_load_user_prefs().get(user.lower(), {}).get("onboarded")) if user else None
    return {"user": user, "auth": AUTH_ENABLED, "admin": _is_admin(request), "onboarded": onboarded,
            "builder": _builder_only(request)}


@app.post("/me/onboarded")
async def me_onboarded(request: Request, _: None = Depends(require_auth)):
    """Mark the welcome tour seen ({"done": true}) or reset it ({"done": false})."""
    user = request.session.get("user")
    if not user:
        return {"ok": False}
    body = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
    done = bool(body.get("done", True)) if isinstance(body, dict) else True
    async with _user_prefs_lock:
        data = _load_user_prefs()
        rec = data.setdefault(user.lower(), {})
        if done:
            rec["onboarded"] = datetime.datetime.now().isoformat(timespec="seconds")
        else:
            rec.pop("onboarded", None)
        tmp = USER_PREFS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(USER_PREFS_FILE)
    return {"ok": True, "onboarded": done}


# Builder mode is the default: Brew Bot is a plain deck builder - no chat, Build from scratch or
# Memory on the page, and the AI endpoints (/chat, profile learning) refuse. A hidden switch
# unlocks the advisor for one account with ADVISOR_AI_PASSWORD; going back to builder needs no
# password. With no password set there is nothing to unlock and every account gets the advisor
# (the old behaviour). Stored in user_prefs.json ("ai": true); the login-free dev server has no
# user, so it keys the whole server under "".
AI_PASSWORD = os.getenv("ADVISOR_AI_PASSWORD") or os.getenv("ADVISOR_BUILDER_PASSWORD") or ""


def _prefs_key(request: Request) -> str:
    return _session_user(request).lower()


def _builder_only(request: Request) -> bool:
    return bool(AI_PASSWORD) and not _load_user_prefs().get(_prefs_key(request), {}).get("ai")


async def _save_user_pref(key: str, field: str, value) -> None:
    async with _user_prefs_lock:
        data = _load_user_prefs()
        rec = data.setdefault(key, {})
        if value is None:
            rec.pop(field, None)
        else:
            rec[field] = value
        tmp = USER_PREFS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(USER_PREFS_FILE)


async def require_ai(request: Request) -> None:
    """The AI features: only for accounts that unlocked the advisor (or when no password is set)."""
    await require_auth(request)
    if _builder_only(request):
        raise HTTPException(status_code=403, detail="builder-only mode")


@app.post("/me/builder")
async def me_builder(request: Request, _: None = Depends(require_auth)):
    """Switch builder mode. Body: {"on": bool, "password": str}. Going back to builder ("on": true)
    is free; unlocking the advisor takes the password and shares the login brake."""
    if not AI_PASSWORD:
        raise HTTPException(status_code=404)
    body = await request.json()
    body = body if isinstance(body, dict) else {}
    if body.get("on"):
        await _save_user_pref(_prefs_key(request), "ai", None)
        log_activity(f"builder-mode ON (advisor off) user={_session_user(request)!r}")
        return {"ok": True, "builder": True}
    client, fails, first, blocked = _login_attempts_blocked(request)
    if blocked:
        return JSONResponse({"error": "Too many tries - wait a few minutes."}, status_code=429)
    if not secrets.compare_digest(str(body.get("password") or "").encode(), AI_PASSWORD.encode()):
        _login_fails[client] = (fails + 1, first or time.time())
        log_activity(f"builder-mode switch FAILED user={_session_user(request)!r} client={client}")
        await asyncio.sleep(1)
        return JSONResponse({"error": "Wrong password."}, status_code=403)
    _login_fails.pop(client, None)
    await _save_user_pref(_prefs_key(request), "ai", True)
    log_activity(f"builder-mode OFF (advisor unlocked) user={_session_user(request)!r}")
    return {"ok": True, "builder": False}


# Chats per account: the page's chat objects (conversation, deck, memory, ...) stored server-side
# under user_chats/<user>/<chat id>.json (gitignored), so a player's chats follow them across
# browsers and devices. The browser keeps a localStorage cache and syncs. Each chat carries a
# server `rev`: a save must name the rev it was based on, so a stale device gets a 409 with the
# current copy instead of silently overwriting newer messages. The login-free dev server has no
# user, so these all 404 there and the page stays localStorage-only.
USER_CHATS_DIR = Path(os.getenv("ADVISOR_USER_CHATS_DIR") or paths.ROOT / "user_chats")
USER_CHAT_MAX_BYTES = 4_000_000
USER_CHAT_MAX_COUNT = 1000
_user_chats_lock = asyncio.Lock()


def _user_slug(user: str) -> str:
    """Filesystem-safe, case-insensitive key for an account. Usernames are [A-Za-z0-9_.-];
    anything else (an .env login) gets a stable hash."""
    user = user.lower()
    return user if re.fullmatch(r"[a-z0-9_-][a-z0-9_.-]{0,40}", user) else \
        "u_" + hashlib.sha1(user.encode("utf-8")).hexdigest()[:16]


def _session_user(request: Request) -> str:
    """The signed-in account, or "" (login-free dev server / no session)."""
    return (request.session.get("user") or "") if AUTH_ENABLED else ""


def _user_chat_dir(request: Request) -> Path:
    user = _session_user(request)
    if not user:
        raise HTTPException(status_code=404)
    return USER_CHATS_DIR / _user_slug(user)


def _user_chat_path(request: Request, chat_id: str) -> Path:
    if not _SID_OK.match(chat_id or ""):
        raise HTTPException(status_code=404)
    return _user_chat_dir(request) / f"{chat_id}.json"


def _read_user_chat(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@app.get("/me/chats")
async def me_chats(request: Request, _: None = Depends(require_auth)):
    """Index of the player's chats: id, rev, title, updatedAt (bodies come from /me/chats/{id})."""
    folder = _user_chat_dir(request)
    out = []
    for p in folder.glob("*.json") if folder.exists() else []:
        ch = _read_user_chat(p)
        if isinstance(ch, dict):
            out.append({"id": p.stem, "rev": ch.get("rev") or 1, "title": ch.get("title") or "New chat",
                        "updatedAt": ch.get("updatedAt") or 0})
    return {"chats": out}


@app.get("/me/chats/{chat_id}")
async def me_chat(chat_id: str, request: Request, _: None = Depends(require_auth)):
    ch = _read_user_chat(_user_chat_path(request, chat_id))
    if not isinstance(ch, dict):
        raise HTTPException(status_code=404)
    return JSONResponse(ch)


@app.put("/me/chats/{chat_id}")
async def me_chat_save(chat_id: str, request: Request, _: None = Depends(require_auth)):
    """Save a chat. Body: {"chat": {...}, "base": <rev it was edited from, 0 if new>}.
    200 {"rev"} on success; 409 {"chat"} (the current copy) when someone saved since `base`."""
    path = _user_chat_path(request, chat_id)
    raw = await request.body()
    if len(raw) > USER_CHAT_MAX_BYTES:
        return JSONResponse({"error": "chat too large to sync"}, status_code=413)
    try:
        body = json.loads(raw)
    except ValueError:
        raise HTTPException(status_code=400)
    chat = body.get("chat") if isinstance(body, dict) else None
    if not isinstance(chat, dict):
        raise HTTPException(status_code=400)
    base = int(body.get("base") or 0)
    async with _user_chats_lock:
        cur = _read_user_chat(path)
        if isinstance(cur, dict) and base != (cur.get("rev") or 1):
            return JSONResponse({"chat": cur}, status_code=409)
        if cur is None and path.parent.exists() and \
                sum(1 for _ in path.parent.glob("*.json")) >= USER_CHAT_MAX_COUNT:
            return JSONResponse({"error": "too many chats"}, status_code=413)
        # a chat deleted on another device and still being edited here is simply re-created
        rev = ((cur or {}).get("rev") or 0) + 1
        chat = {k: v for k, v in chat.items() if k not in ("dirty",)}
        chat.update(id=chat_id, rev=rev)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(chat, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    return {"rev": rev}


@app.delete("/me/chats/{chat_id}")
async def me_chat_delete(chat_id: str, request: Request, _: None = Depends(require_auth)):
    path = _user_chat_path(request, chat_id)
    async with _user_chats_lock:
        path.unlink(missing_ok=True)
    return {"ok": True}


# --- Player profile: what the advisor learns about a player across chats -------
# user_profiles/<user>.json (gitignored): {text, notes, learn, learned, updatedAt}.
#  - text: the LEARNED profile (markdown sections), rewritten by _learn_profile from the player's
#    chats - their messages, the reasons on accepted/rejected proposals, their deck briefs.
#  - notes: things the player TOLD the advisor to remember (the remember_about_player tool, or
#    typed into the profile panel), kept verbatim.
#  - learned: {chat session id: number of history messages already folded in}, so each message
#    is learned from once. Kept on "forget" so old chats don't creep back in.
# Every chat gets the profile as a PLAYER PROFILE system block, snapshotted per chat so a
# background learn doesn't invalidate that chat's prompt cache; the player's own edits drop the
# snapshots so they apply on the next message. The player sees and edits it all in the page.
USER_PROFILES_DIR = Path(os.getenv("ADVISOR_USER_PROFILES_DIR") or paths.ROOT / "user_profiles")
PROFILE_LEARN_MIN_NEW = 6        # unlearned messages in a chat before a background learn runs
PROFILE_MAX_CHARS = 5000         # learned profile size cap (the learner compresses to fit)
PROFILE_NOTES_MAX = 40
PROFILE_NOTE_MAX_CHARS = 300
PROFILE_EXCERPT_MAX_CHARS = 60_000
PROFILE_BACKFILL_MAX_CHATS = 15
_profile_locks: dict[str, asyncio.Lock] = {}
_profile_snapshots: dict[tuple[str, str], str] = {}  # (user slug, session id) -> PLAYER PROFILE block
_profile_learning: dict[str, int] = {}               # user slug -> learns queued/running
_profile_tasks: set = set()                          # strong refs so background learns aren't GC'd

PROFILE_PROMPT = f"""You maintain the PLAYER PROFILE for a Commander (EDH) deckbuilding advisor. The advisor sees this profile at the start of EVERY future chat with this player, so it captures how they build and what they like - not the details of any one deck. Merge the existing profile with what the new conversation excerpt reveals into ONE updated profile.

THE KEY DISTINCTION - about the player, or about one deck? Before writing anything in the player sections, apply the transfer test: would this still be true if they sat down tomorrow to build a completely different deck - other colors, other archetype? Most of what happens in a deck chat serves THAT deck's plan and fails the test:
- "Accepted lots of sacrifice payoffs" in an aristocrats deck = what that deck needs, NOT a player taste. It goes under that deck in ## Decks.
- "Pushed for more ramp than suggested", "cut the advisor's 10-card batches to 5", "runs 38 lands in every deck", "rejects rituals because burning a card for one turn feels bad" = how they build anywhere. Player sections.
- An archetype or theme is a player taste only when they say so in general terms ("I love aristocrats decks") or it shows up across decks with DIFFERENT commanders. Building one sacrifice deck doesn't make them a sacrifice player.
- A card they accept or love because it fits this commander's engine is a deck note. A card they'd play in anything (a pet card, "I put Sol Ring in everything") is a player note.
When unsure, file it under the deck - a deck note wrongly kept to its deck costs little; a deck taste wrongly made general skews advice for every other deck.

Sections (omit any with nothing real in it):
## Play style & power - archetypes, themes and colors they gravitate to ACROSS decks or say they love, the brackets they usually build for, how they like to win
## Deckbuilding habits - structural defaults that hold across decks (land count, ramp/draw/interaction amounts, curve, frameworks they follow, e.g. "pushes for more ramp than suggested")
## Likes - cards, effects and mechanics they want regardless of deck, pet cards they play everywhere
## Dislikes & hard no's - cards, mechanics and styles they reject in general, WITH their reason when they gave one
## Constraints - budget, what they own or don't, proxies, their playgroup and meta
## How they like to be advised - detail level, batch sizes, questions vs straight proposals, tone
## Decks - per deck they've worked on: "- <Commander>: the idea, bracket, where it stands", then indented sub-bullets for that deck's own tastes and decisions (what they accepted or rejected and why, packages they chose) - these apply to that deck only

Evidence rules:
- Strongest signals: what they say about themselves, the reasons they give when accepting or rejecting proposals, their deck brief, and patterns across several decisions. One rejected card is a deck-specific call, not a dislike - generalize only when they give a general reason ("I hate stax") or the pattern repeats.
- Be conservative: a short chat usually teaches you little, and that's fine. Never turn a single ordinary request into a habit or preference (asking "what's a good commander?" says nothing about how they like advice), and never read tastes into what they asked for beyond what they actually said.
- Hedge when it matters ("usually", "said once"). When new evidence conflicts with the profile, prefer the newer and note the shift if it's real.
- Record only what the PLAYER said or did - never the advisor's own opinions, suggestions or card analysis (cards the advisor merely offered don't belong in the profile), and never invent.
- The TOLD DIRECTLY notes are stored separately and shown alongside this profile. Do NOT restate them in any section, even reworded - only add what goes beyond them.
- PLAYER lines reading "[auto: ...]" were sent by the app's buttons, not typed - they say nothing about how the player talks or reports decisions. The decisions themselves (on the advisor turn) still count.
- Keep card names exact. Short bullets, no padding. HARD LIMIT: {PROFILE_MAX_CHARS} characters (aim for about {PROFILE_MAX_CHARS - 500}) - a longer profile is thrown away, not saved. When it's full, compress wording and merge bullets first, then drop the oldest, weakest items.
- If the excerpt reveals nothing about the player, return the existing profile unchanged.
Output only the profile."""


def _profile_path(user: str) -> Path:
    return USER_PROFILES_DIR / f"{_user_slug(user)}.json"


def _profile_lock(user: str) -> asyncio.Lock:
    return _profile_locks.setdefault(_user_slug(user), asyncio.Lock())


def _load_profile(user: str) -> dict:
    try:
        prof = json.loads(_profile_path(user).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        prof = {}
    if not isinstance(prof, dict):
        prof = {}
    prof.setdefault("text", "")
    prof.setdefault("notes", [])
    prof.setdefault("learn", True)
    prof.setdefault("learned", {})
    return prof


def _save_profile(user: str, prof: dict) -> None:
    prof["updatedAt"] = datetime.datetime.now().isoformat(timespec="seconds")
    path = _profile_path(user)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(prof, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def _forget_snapshots(user: str) -> None:
    slug = _user_slug(user)
    for k in [k for k in _profile_snapshots if k[0] == slug]:
        _profile_snapshots.pop(k, None)


def _clean_note(text) -> str:
    return " ".join(str(text or "").split())[:PROFILE_NOTE_MAX_CHARS]


def _profile_block(prof: dict) -> str:
    notes = [n.get("text") for n in prof.get("notes") or [] if isinstance(n, dict) and n.get("text")]
    text = (prof.get("text") or "").strip()
    if not notes and not text:
        return ""
    out = ["# PLAYER PROFILE (what you know about this player from their other chats - see instructions)"]
    if notes:
        out += ["TOLD YOU DIRECTLY (their own words - weigh these most):"] + [f"- {n}" for n in notes]
    if text:
        out += (["", "LEARNED FROM THEIR CHATS:"] if notes else []) + [text]
    return "\n".join(out)


def _profile_for_chat(user: str, session_id: str) -> str:
    """The PLAYER PROFILE block for this chat - the same bytes for the whole chat (until the
    player edits their profile), so background learning never busts the chat's cache."""
    key = (_user_slug(user), session_id)
    if key not in _profile_snapshots:
        _profile_snapshots[key] = _profile_block(_load_profile(user))
    return _profile_snapshots[key]


# The page's automatic message after the player clicks through a batch of proposals
# (index.html: "Decided on those - accepted 5, rejected 5." / "Done deciding - ... keep going.")
_AUTO_DECISION_RE = re.compile(
    r"^(?:Decided on those|Done deciding) - accepted \d+, (?:maybe \d+, )?rejected \d+\."
    r"(?: Take my decisions and reasons into account and keep going\.)?$")


def _learn_excerpt(history: list, start: int, deck: dict | None, title: str = "") -> str:
    """The unlearned part of a chat, as the learner sees it: the player's messages in full
    (minus pasted lists), the advisor's replies clipped (their analysis isn't the signal), and
    every proposal/question with the player's decision and reason."""
    head = []
    if title:
        head.append(f"Chat title: {title}")
    if isinstance(deck, dict):
        cmdrs = [str(c) for c in deck.get("commander") or []]
        if cmdrs:
            head.append(f"Deck: {' + '.join(cmdrs)}" + (f", target bracket {deck['bracket']}" if deck.get("bracket") else ""))
        head += _brief_lines(deck.get("intake"))
    rows = []
    for m in history[start:]:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            continue
        text = (m.get("text") or "").strip()
        if m["role"] == "user":
            if _AUTO_DECISION_RE.match(text):
                # sent by the page's decision buttons, not typed - its decisions are on the
                # advisor turn above; read as text it looked like a habit ("reports in bulk")
                text = "[auto: the app sent this when they finished deciding the proposals above - not typed by the player]"
            else:
                text = _collapse_pasted_decklist(text)[:3000]
            if m.get("note"):
                text += "\n" + str(m["note"])[:600]
        else:
            if len(text) > 1200:
                text = text[:1200] + " [...]"
            text += _decisions_summary(m)
        if text:
            rows.append(f"[{'PLAYER' if m['role'] == 'user' else 'ADVISOR'}]\n{text}")
    body = "\n\n".join(rows)
    if len(body) > PROFILE_EXCERPT_MAX_CHARS:  # keep the newest part of a huge chat
        body = "[...earlier part of this chat omitted...]\n\n" + body[-PROFILE_EXCERPT_MAX_CHARS:]
    return ("\n".join(head) + "\n\n" if head else "") + body


async def _learn_profile(user: str, session_id: str, history: list, deck: dict | None,
                         title: str = "") -> bool:
    """Fold a chat's unlearned messages into the player's profile. Returns True if it ran."""
    async with _profile_lock(user):
        prof = _load_profile(user)
        start = int(prof["learned"].get(session_id) or 0)
        if not prof.get("learn") or len(history) - start < 2:
            return False
        start = min(start, len(history))
        before = prof["text"]
        excerpt = _learn_excerpt(history, start, deck, title)
        notes = [n.get("text") for n in prof["notes"] if isinstance(n, dict) and n.get("text")]
        size = f" ({len(prof['text'])} characters; the cap is {PROFILE_MAX_CHARS})" if prof["text"] else ""
        msg = (f"EXISTING PROFILE{size}:\n{prof['text'] or '(none yet)'}\n\n"
               f"TOLD DIRECTLY (stored separately):\n" + ("\n".join(f"- {n}" for n in notes) or "(none)")
               + f"\n\nNEW CONVERSATION EXCERPT:\n{excerpt}")
        msgs = [{"role": "user", "content": msg}]
        text, usage = await _learner_call(msgs)
        tries = [len(text)]
        if len(text) > PROFILE_MAX_CHARS:  # overshot the cap: one compress pass, never a slice
            msgs += [{"role": "assistant", "content": text},
                     {"role": "user", "content": PROFILE_COMPRESS.format(n=len(text))}]
            text, u2 = await _learner_call(msgs)
            usage = [usage[0] + u2[0], usage[1] + u2[1]]
            tries.append(len(text))
        # The player may have edited the profile meanwhile (those paths don't wait on this lock):
        # keep their notes, and if they rewrote the text, keep that too and learn this part next time.
        prof = _load_profile(user)
        if prof["text"] != before or not prof.get("learn"):
            return False
        over = len(text) > PROFILE_MAX_CHARS
        if not over:  # still over after the retry: keep the old text whole (cutting it loses data)
            prof["text"] = text
        # mark learned either way, so an over-cap learner doesn't re-run (and re-bill) every message
        prof["learned"][session_id] = len(history)
        _save_profile(user, prof)
    pin, pout = PRICES[REVIEW_MODEL]
    log_activity(f"PROFILE user={user} " + ("KEPT previous text - learner stayed over the cap " if over else "learned ")
                 + f"sid={session_id[:8]} msgs {start}->{len(history)} chars {'->'.join(map(str, tries))}"
                 + f" (cap {PROFILE_MAX_CHARS}) in={usage[0]} out={usage[1]} ~${usage[0] * pin + usage[1] * pout:.4f}")
    return True


PROFILE_COMPRESS = ("That profile is {n} characters - over the " + str(PROFILE_MAX_CHARS) + "-character cap. "
                    "Rewrite it to under " + str(PROFILE_MAX_CHARS - 400) + " characters: keep every section and "
                    "every distinct fact you can, merge overlapping bullets and shorten the wording first; drop "
                    "the oldest, weakest items only if you must. Every bullet a complete thought - nothing cut "
                    "off. Output only the profile.")


async def _learner_call(messages: list) -> tuple[str, list]:
    """One profile-learner call -> (profile text, [input tokens, output tokens])."""
    resp = await aclient.messages.create(
        model=REVIEW_MODEL, max_tokens=4000, system=PROFILE_PROMPT, messages=messages,
        extra_body={"output_config": {"effort": "medium"}},
    )
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    if resp.stop_reason == "max_tokens" or not text:
        raise RuntimeError(f"learner returned no usable profile ({resp.stop_reason})")
    return text, [resp.usage.input_tokens, resp.usage.output_tokens]


def _spawn_learn(user: str, jobs: list[tuple]) -> None:
    """Run learns (session_id, history, deck, title) one after another in the background;
    never raises into the caller."""
    slug = _user_slug(user)
    _profile_learning[slug] = _profile_learning.get(slug, 0) + 1

    async def _run():
        try:
            for sid, history, deck, title in jobs:
                try:
                    await _learn_profile(user, sid, history, deck, title)
                except Exception as e:
                    log_activity(f"PROFILE failed user={user} sid={sid[:8]}: {type(e).__name__}: {e}")
        finally:
            _profile_learning[slug] -= 1

    task = asyncio.ensure_future(_run())
    _profile_tasks.add(task)
    task.add_done_callback(_profile_tasks.discard)


def _maybe_learn(user: str, session_id: str, history: list, deck: dict | None) -> None:
    """After an answer: learn from this chat once enough new messages have piled up."""
    if not user or not isinstance(history, list):
        return
    prof = _load_profile(user)
    if prof.get("learn") and len(history) - int(prof["learned"].get(session_id) or 0) >= PROFILE_LEARN_MIN_NEW:
        _spawn_learn(user, [(session_id, history, deck, "")])


def _remember_note(user: str, note: str) -> str:
    """remember_about_player: append a TOLD DIRECTLY note. Returns the tool result text."""
    note = _clean_note(note)
    if not note:
        return "Nothing to save - pass the preference as one short sentence."
    if not user:
        return ("This player isn't signed in to an account, so nothing can be remembered across chats. "
                "Don't mention it unless they ask.")
    prof = _load_profile(user)
    if any(_clean_note(n.get("text")).lower() == note.lower() for n in prof["notes"] if isinstance(n, dict)):
        return "Already in their profile."
    prof["notes"].append({"text": note, "at": datetime.date.today().isoformat()})
    prof["notes"] = prof["notes"][-PROFILE_NOTES_MAX:]
    _save_profile(user, prof)
    log_activity(f"PROFILE user={user} remembered: {note[:120]}")
    return ("Saved to their profile - you'll see it in every future chat (they can edit it under Settings > "
            "What Brew Bot remembers). Mention it in a few words at most and carry on.")


def _profile_view(user: str) -> dict:
    prof = _load_profile(user)
    pending = 0
    folder = USER_CHATS_DIR / _user_slug(user)
    for p in folder.glob("*.json") if folder.exists() else []:
        ch = _read_user_chat(p)
        if isinstance(ch, dict) and ch.get("sessionId") and \
                len(ch.get("conversation") or []) - int(prof["learned"].get(ch["sessionId"]) or 0) >= 2:
            pending += 1
    return {"text": prof["text"], "notes": prof["notes"], "learn": bool(prof["learn"]),
            "updatedAt": prof.get("updatedAt"), "learning": _profile_learning.get(_user_slug(user), 0) > 0,
            "chats_learned": len(prof["learned"]), "chats_pending": pending}


def _profile_user(request: Request) -> str:
    user = _session_user(request)
    if not user:
        raise HTTPException(status_code=404)
    return user


@app.get("/me/profile")
async def me_profile(request: Request, _: None = Depends(require_auth)):
    return _profile_view(_profile_user(request))


@app.put("/me/profile")
async def me_profile_save(request: Request, _: None = Depends(require_auth)):
    """Player edits. Body: any of {"text": str, "notes": [str | {text, at}], "learn": bool}."""
    user = _profile_user(request)
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(status_code=400)
    prof = _load_profile(user)
    if "text" in body:
        prof["text"] = str(body["text"] or "").strip()[:PROFILE_MAX_CHARS * 2]
    if isinstance(body.get("notes"), list):
        today, notes = datetime.date.today().isoformat(), []
        for n in body["notes"][:PROFILE_NOTES_MAX]:
            text = _clean_note(n.get("text") if isinstance(n, dict) else n)
            if text:
                notes.append({"text": text, "at": (n.get("at") if isinstance(n, dict) else None) or today})
        prof["notes"] = notes
    if "learn" in body:
        prof["learn"] = bool(body["learn"])
    _save_profile(user, prof)
    _forget_snapshots(user)
    log_activity(f"PROFILE user={user} edited by player")
    return _profile_view(user)


@app.delete("/me/profile")
async def me_profile_forget(request: Request, _: None = Depends(require_auth)):
    """Forget everything learned and told. The 'already learned' markers stay, so the old chats
    aren't learned again; only new messages are."""
    user = _profile_user(request)
    prof = _load_profile(user)
    prof.update(text="", notes=[])
    _save_profile(user, prof)
    _forget_snapshots(user)
    log_activity(f"PROFILE user={user} forgotten by player")
    return _profile_view(user)


@app.post("/me/profile/learn")
async def me_profile_learn(request: Request, _: None = Depends(require_ai)):
    """Learn from the player's saved chats that haven't been read yet (oldest first, so newer
    habits win), in the background. Poll GET /me/profile for `learning`."""
    user = _profile_user(request)
    prof = _load_profile(user)
    if not prof.get("learn"):
        return JSONResponse({"error": "learning is turned off"}, status_code=409)
    folder = USER_CHATS_DIR / _user_slug(user)
    chats = [ch for ch in (_read_user_chat(p) for p in (folder.glob("*.json") if folder.exists() else []))
             if isinstance(ch, dict) and ch.get("sessionId")
             and len(ch.get("conversation") or []) - int(prof["learned"].get(ch["sessionId"]) or 0) >= 2]
    chats = sorted(chats, key=lambda ch: ch.get("updatedAt") or 0)[-PROFILE_BACKFILL_MAX_CHATS:]
    if chats:
        _spawn_learn(user, [(ch["sessionId"], ch["conversation"], ch.get("deck"), str(ch.get("title") or ""))
                            for ch in chats])
        log_activity(f"PROFILE user={user} backfill queued {len(chats)} chats")
    return {**_profile_view(user), "queued": len(chats)}


def _ui_page() -> tuple[str, str]:
    """(page HTML, version). The version is a fingerprint of the UI file, stamped into the
    page as UI_VERSION so a tab left open across a deploy can tell it's stale."""
    raw = UI_FILE.read_text(encoding="utf-8").replace("__BRACKET_DATA__", _BRACKET_DATA)
    version = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    return raw.replace("__UI_VERSION__", version), version


# The official brackets and Game Changers (by category) for the page, from brackets.py.
_BRACKET_DATA = json.dumps({
    "updated": brackets.UPDATED,
    "brackets": {n: {k: b[k] for k in ("name", "turns", "gc_max", "fast_mana_max")} for n, b in brackets.BRACKETS.items()},
    "game_changers": {n.lower(): c for n, c in brackets.GAME_CHANGERS.items()},
}).replace("</", "<\\/")


STALE_NOTE = ("_(This page is out of date - the app was updated. Refresh the page to get the "
              "latest version; your chats are saved.)_\n\n")


@app.get("/")
async def index(request: Request, _: None = Depends(require_auth)):
    # the account's mode is stamped into the page so it paints right the first time (a browser
    # cache can't know which account is about to load - another account may have unlocked the AI)
    page = _ui_page()[0].replace("__BUILDER__", "1" if _builder_only(request) else "0", 1)
    return HTMLResponse(page)


@app.get("/version")
async def version(_: None = Depends(require_auth)):
    return {"ui": _ui_page()[1]}


@app.post("/chat")
async def chat(request: Request, _: None = Depends(require_ai)):
    body = await request.json()
    user_message = (body.get("message") or "").strip()
    session_id = body.get("session_id") or str(uuid.uuid4())
    if not user_message:
        return HTMLResponse("Empty message", status_code=400)

    # The client sends its full transcript as `history` (browser is the source of
    # truth), so conversation memory survives server restarts instead of living
    # only in the in-memory SESSIONS dict. Rebuild the message list from it; fall
    # back to the in-memory store for older clients that don't send history.
    history = body.get("history")
    variant = body.get("prompt_variant") if body.get("prompt_variant") in ("v1", "v2") else PROMPT_DEFAULT
    template = body.get("template") if isinstance(body.get("template"), dict) else None
    deck = body.get("deck") if isinstance(body.get("deck"), dict) else None
    has_deck = bool(deck and deck.get("cards"))
    # Session memory: the browser keeps {text, upTo} per chat; history[:upTo] is already
    # condensed into text, so only history[upTo:] goes over verbatim.
    mem = body.get("memory") if isinstance(body.get("memory"), dict) else {}
    memory_text = (mem.get("text") or "").strip()
    mem_upto = int(mem.get("upTo") or 0) if memory_text else 0

    def _to_messages(raw):
        out = []
        for m in raw:
            text = (m.get("text") or "").strip()
            if m.get("role") == "assistant" and m.get("interrupted"):
                # the player hit Stop / jumped in mid-answer: say so, so the model doesn't
                # treat a half-finished reply as its considered answer
                text = (text + "\n\n[The player stopped this reply here to jump in - it's incomplete. Respond "
                        "to their new message; resume or redo the cut-off part only if it's still relevant.]"
                        if text else "[The player stopped this reply before you said anything - respond to "
                        "their new message.]")
            if m.get("role") not in ("user", "assistant") or not text:
                continue
            if m["role"] == "assistant":
                text += _decisions_summary(m)
            if m["role"] == "user":
                if has_deck:
                    text = _collapse_pasted_decklist(text)
                if m.get("note"):  # deck edits made in the editor before this message
                    text += "\n\n" + m["note"]
            out.append({"role": m["role"], "content": text})
        return out

    if isinstance(history, list) and history:
        mem_upto = min(mem_upto, len(history))
        recent = history[mem_upto:]
        messages = _to_messages(recent)
        if not messages or messages[-1]["role"] != "user":
            messages.append({"role": "user", "content": user_message})
        while messages and messages[0]["role"] != "user":  # API needs a user turn first
            messages.pop(0)
        SESSIONS[session_id] = messages
    else:
        history, recent = None, None
        messages = SESSIONS.setdefault(session_id, [])
        messages.append({"role": "user", "content": user_message})

    # Real client IP through the Cloudflare tunnel (falls back to socket peer).
    xff = request.headers.get("x-forwarded-for", "")
    client_ip = (
        request.headers.get("cf-connecting-ip")
        or (xff.split(",")[0].strip() if xff else "")
        or (request.client.host if request.client else "?")
    )
    # Tier the model over the WHOLE conversation: once a deck is in the chat, stay on
    # Sonnet for every follow-up (they're substantive deck reasoning); Haiku only for
    # deck-free trivia. Caching keeps Sonnet follow-ups cheap.
    convo_text = "\n".join(m["content"] for m in messages if isinstance(m.get("content"), str))
    model, extra = pick_model(convo_text + "\n" + memory_text)
    if has_deck or (deck and isinstance(deck.get("build"), dict)):
        model, extra = REVIEW_MODEL, REVIEW_EXTRA  # a live deck (or a build in progress) is always deck work
    light = False
    if (COST_MODE == "full" and model == REVIEW_MODEL and has_deck and not _building(deck)
            and len(messages) > 1):
        light = await _route_light(messages, user_message, session_id)
        if light:
            model, extra = LIGHT_MODEL, LIGHT_EXTRA
    preview = user_message.replace("\n", " ")[:200]
    ctx = []
    if has_deck:
        ctx.append(f"deck {sum(int(c.get('qty') or 1) for c in deck['cards'])}c"
                   + (" build" if _building(deck) else ""))
    if memory_text:
        ctx.append(f"mem@{mem_upto}")
    ctx.append(f"prompt {variant}")
    if light:
        ctx.append("light")
    who = request.session.get("user") or "-"
    account = _session_user(request)  # "" on the login-free dev server: no profile there
    log_activity(f"QUERY  sid={session_id[:8]} user={who} ip={client_ip} [{model.replace('claude-','')}]"
                 f"{' {' + ', '.join(ctx) + '}' if ctx else ''} | {preview}")

    client_ui = body.get("ui_version")
    ui_stale = client_ui != _ui_page()[1]

    async def _stream():
        nonlocal messages, memory_text, mem_upto
        if ui_stale:
            # Current pages show a refresh banner; pages from before this existed don't
            # know the event, so they get the note as the start of the answer instead.
            yield _sse("stale", {}) if client_ui else _sse("text", {"text": STALE_NOTE})
        # Condense the old part of a long chat into SESSION MEMORY (keeps the last
        # MEMORY_KEEP_RECENT messages verbatim), then hand the new memory to the browser.
        if recent is not None and sum(len(m["content"]) for m in messages) > MEMORY_TRIGGER_CHARS:
            cut = None  # history index of the first message to keep verbatim (a user turn)
            for i in range(len(history) - MEMORY_KEEP_RECENT, mem_upto, -1):
                if history[i].get("role") == "user":
                    cut = i
                    break
            excerpt = _to_messages(history[mem_upto:cut]) if cut else []
            # only worth a condensing call when there's a real chunk to fold in (otherwise
            # a few huge recent messages would trigger a tiny condense on every turn)
            if cut and sum(len(m["content"]) for m in excerpt) >= MEMORY_TRIGGER_CHARS // 2:
                yield _sse("status", {"tool": "memory", "input": "condensing earlier conversation"})
                try:
                    memory_text = await _condense_memory(memory_text, excerpt)
                    mem_upto = cut
                    messages = _to_messages(history[cut:])
                    if not messages or messages[-1]["role"] != "user":
                        messages.append({"role": "user", "content": user_message})
                    SESSIONS[session_id] = messages
                    yield _sse("memory", {"text": memory_text, "upTo": mem_upto})
                except Exception as e:  # never block the answer on memory upkeep
                    log_activity(f"MEMORY failed: {e}")
        t_prep = time.monotonic()
        deck_block, deck_text, deck_identity = await _deck_context(deck) if has_deck else ("", "", None)
        if time.monotonic() - t_prep >= 2:
            log_activity(f"PREP   sid={session_id[:8]} deck context {time.monotonic() - t_prep:.0f}s")
        if not has_deck and deck and isinstance(deck.get("build"), dict) and not deck["build"].get("done"):
            deck_block = "\n".join(  # a guided build that hasn't picked its commander yet
                ["# CURRENT DECK (live from the player's deck editor)",
                 "BUILD MODE - a new deck with NO COMMANDER YET and no cards. Help the player choose the "
                 "commander first (see BUILD MODE in your instructions).",
                 f"Target bracket: {deck.get('bracket') or 'not set'}"] + _brief_lines(deck.get("intake")))
        memory_block = ("# SESSION MEMORY (condensed earlier conversation - see instructions)\n"
                        + memory_text) if memory_text else ""
        profile_block = _profile_for_chat(account, session_id) if account else ""
        capture = _AnswerCapture()
        turn = messages
        if variant == "v2" and messages and isinstance(messages[-1].get("content"), str):
            # the [SITUATION] rides on the player's latest message, not the system prompt, so a deck
            # edit doesn't invalidate the cached conversation before it
            last = history[-1] if history and isinstance(history[-1], dict) else {}
            note = last.get("note") if last.get("role") == "user" else ""
            situation = prompt_v2.situation_block(deck, template, note or "")
            turn = messages[:-1] + [{**messages[-1], "content": messages[-1]["content"] + "\n\n" + situation}]
        # Cost mode: the system prompt keeps the deck snapshot; edits since then, and the brevity
        # hint for routed follow-ups, ride on the latest message so the cached prefix survives.
        sys_deck_block, deck_delta = _deck_snapshot(session_id, deck_block)
        tail = ("\n\n" + deck_delta if deck_delta else "") + (LIGHT_HINT if light else "")
        if tail and turn and isinstance(turn[-1].get("content"), str):
            turn = turn[:-1] + [{**turn[-1], "content": turn[-1]["content"] + tail}]
        turn = _anchor_history(turn)
        async for chunk in agent_stream(session_id, turn, model, extra,
                                        system=_cached_system(memory_block, sys_deck_block, profile_block, variant),
                                        deck_text=deck_text, deck_identity=deck_identity,
                                        deck=deck if has_deck else None, user=account,
                                        deck_block=deck_block if has_deck else ""):
            capture.feed(chunk)
            yield chunk
        if history is not None:  # keep a copy for the admin page (players are told)
            answer = capture.entry()
            if answer:
                answer["prompt"] = variant  # which system prompt wrote it (A/B), shown on the admin page
            _save_chat(session_id, who, history, answer, deck)
            _maybe_learn(account, session_id, history, deck)  # background; never delays the answer

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/reset")
async def reset(request: Request, _: None = Depends(require_auth)):
    body = await request.json()
    session_id = body.get("session_id")
    if session_id:
        SESSIONS.pop(session_id, None)
    return {"ok": True}


# --- Card image proxy (cached) -----------------------------------------------
# The canvas used to fetch api.scryfall.com directly from every browser, one
# request per card. A full decklist (~100 cards) x several friends blew past
# Scryfall's rate limit -> 429s that render as "not found" tiles. This proxy
# resolves each name ONCE, server-side, with a proper User-Agent, and caches the
# result so the whole playgroup shares it (the Nth viewer never hits Scryfall).
CARD_IMG_CACHE: dict[str, dict | None] = {}  # lower(name) -> slim card | None (miss)
_scry_sem = asyncio.Semaphore(5)  # cap concurrent Scryfall fetches (stay under its limit)


def _slim_card(data: dict) -> dict:
    """Keep only the fields the canvas reads, in the same shape Scryfall returns."""
    faces = None
    if data.get("card_faces"):
        faces = [
            {"image_uris": {"normal": (f.get("image_uris") or {}).get("normal")}}
            for f in data["card_faces"]
        ]
    return {
        "name": data.get("name"),
        "scryfall_uri": data.get("scryfall_uri"),
        "color_identity": data.get("color_identity", []),
        "type_line": data.get("type_line") or " // ".join(f.get("type_line", "") for f in data.get("card_faces") or []),
        "cmc": data.get("cmc"),
        "image_uris": ({"normal": data["image_uris"].get("normal")}
                       if data.get("image_uris") else None),
        "card_faces": faces,
    }


async def _scryfall_get(path: str, params: dict) -> dict | None:
    """GET a Scryfall endpoint with correct headers, the concurrency cap, and one 429 retry."""
    async with _scry_sem:
        async with scryfall_client(timeout=10.0) as client:
            for attempt in range(2):
                try:
                    r = await client.get(f"{SCRYFALL_API}{path}", params=params, headers=SCRYFALL_HEADERS)
                except httpx.HTTPError:
                    return None
                if r.status_code == 429 and attempt == 0:
                    await asyncio.sleep(float(r.headers.get("retry-after", "0.5")) or 0.5)
                    continue
                if r.status_code != 200:
                    return None
                return r.json()
    return None


FULL_CARD_CACHE: dict[str, dict | None] = {}  # lower(name) -> full Scryfall card | None


async def _resolve_full_card(name: str) -> dict | None:
    """Fuzzy-resolve a card to its full Scryfall object (cached, shared by all viewers)."""
    key = name.strip().lower()
    if key not in FULL_CARD_CACHE:
        card = await _scryfall_get("/cards/named", {"fuzzy": name})
        if card is None:  # ambiguous ("Krenko") or a heavier typo - search by popularity
            async with _scry_sem:
                async with scryfall_client() as client:
                    try:
                        card, _ = await resolve_card(client, name)
                    except httpx.HTTPError:
                        card = None
        FULL_CARD_CACHE[key] = card
    return FULL_CARD_CACHE[key]


async def _resolve_card(name: str) -> dict | None:
    data = await _resolve_full_card(name)
    return _slim_card(data) if data else None


def _produced_mana(c: dict) -> list[str]:
    """Scryfall's produced_mana (W/U/B/R/G/C); a double-faced card lists it per face."""
    out = list(c.get("produced_mana") or [])
    for f in c.get("card_faces") or []:
        out += [x for x in f.get("produced_mana") or [] if x not in out]
    return out


_WORD_N = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
_MANA_ABILITY = re.compile(r"((?:\{[^}]+\}|[A-Za-z ]+?)(?:,\s*(?:\{[^}]+\}|[A-Za-z ]+?))*):\s*Add ([^.]+)")
_ETB_TAPPED = re.compile(r"enters(?: the battlefield)? tapped", re.I)
_LAND_CARD = r"(?:land|forest|plains|island|swamp|mountain) cards?"


def _sim_profile(c: dict) -> dict:
    """What the goldfish simulator needs from a card's rules text (front face), sparse:
    tapped - a land that always enters tapped (conditional ones like check/shock lands count as untapped)
    fetch - a land that fetches another land (makes any of the deck's colors)
    mana / dork - net mana a permanent's {T} ability makes each turn (Sol Ring 2, a signet 1); dork = a creature
    ramp_bf / ramp_hand / ramp_tapped - lands a spell or ETB puts onto the battlefield / into your hand."""
    faces = c.get("card_faces") or []
    front = faces[0] if faces else c
    tl = (front.get("type_line") or c.get("type_line") or "")
    text = front.get("oracle_text") or c.get("oracle_text") or ""
    out: dict = {}
    is_land = "Land" in tl and "Creature" not in tl
    for sent in re.split(r"(?<=\.)\s|\n", text):
        m = _ETB_TAPPED.search(sent)
        if is_land and m and not re.search(r"unless|if you don't|if you control|you may", sent, re.I):
            out["tapped"] = True
    low = text.lower()
    if is_land and re.search(r"search your library for [^.]*" + _LAND_CARD, low):
        out["fetch"] = True
        if "battlefield tapped" in low:
            out["tapped"] = True
    best = 0
    # reminder text is someone else's ability (a Treasure's "Sacrifice: Add one mana")
    for cost, add in _MANA_ABILITY.findall(re.sub(r"\([^)]*\)", "", text)):
        if "{T}" not in cost or "Sacrifice" in cost:
            continue
        # "Add {W}, {U}, or {B}" is a choice of one; "Add {U}{B}" is both
        n = max(len(re.findall(r"\{[WUBRGC]\}", alt)) for alt in re.split(r",? or |, ", add))
        if not n:
            w = re.search(r"\b(one|two|three|four|five) mana", add)
            n = _WORD_N[w.group(1)] if w else 1
        generic = sum(int(x) for x in re.findall(r"\{(\d+)\}", cost))
        best = max(best, n - generic)
    if best > 0 and (is_land and best > 1 or not is_land):
        out["mana"] = best
        if not is_land and "Creature" in tl:
            out["dork"] = True
    # ramp spells and ETB fetchers (Cultivate, Rampant Growth, Wood Elves) - not activated ones (Wayfarer's Bauble)
    if not is_land and "search your library for" in low and "onto the battlefield" in low:
        clause = low[low.index("search your library for"):]
        lead = low[:low.index("search your library for")].split(".")[-1]
        if re.search(_LAND_CARD, clause.split(".")[0]) and ":" not in lead:
            two = re.search(r"(up to )?two [^.]*?" + _LAND_CARD, clause.split(".")[0])
            if two and ("the other into your hand" in clause or "one onto the battlefield" in clause):
                out["ramp_bf"], out["ramp_hand"] = 1, 1
            else:
                out["ramp_bf"] = 2 if two else 1
            if "onto the battlefield tapped" in clause:
                out["ramp_tapped"] = True
    return out


def _slim_deck_card(c: dict, qty: int) -> dict:
    """Structured card for the deck object: identity, cost, image, flags, concrete roles."""
    tl = c.get("type_line", "")
    faces = c.get("card_faces") or []
    img = ((c.get("image_uris") or {}).get("normal")
           or (faces[0].get("image_uris", {}).get("normal") if faces else None))
    if not tl and faces:
        tl = " // ".join(f.get("type_line", "") for f in faces)
    try:
        from brewbot.analysis import role_index
        roles = role_index.roles_for(c.get("name", ""))
    except Exception:
        roles = []
    oracle = c.get("oracle_text") or " ".join(f.get("oracle_text", "") for f in faces)
    return {
        "name": c.get("name"),
        "qty": qty,
        "scryfall_uri": c.get("scryfall_uri"),
        "type_line": tl,
        "cmc": c.get("cmc"),
        "mana_cost": c.get("mana_cost", "") or (faces[0].get("mana_cost", "") if faces else ""),
        "color_identity": c.get("color_identity", []),
        # colors of mana it can make (lands, rocks, dorks) - the deck stats' production side
        "produced_mana": _produced_mana(c),
        "sim": _sim_profile(c),  # what the goldfish report needs from the rules text
        "image": img,
        # back face of a transform / modal double-faced card (adventures and splits have one image)
        "image_back": (faces[1].get("image_uris") or {}).get("normal") if len(faces) > 1 else None,
        "game_changer": bool(c.get("game_changer")),
        # a land = front face is a land (not a land creature), or an MDFC with a land face; a transform
        # card that becomes a land (Growing Rites of Itlimoc) is a spell
        "is_land": deck_insight.is_land_card(c),
        # singleton exemptions: basic lands, and "a deck can have any number of cards named ..."
        "any_qty": "Basic" in tl or "any number of cards named" in oracle,
        # a commander that lifts the 100-card maximum (Whtz, the Bibliophile)
        "no_max_deck": "no maximum deck size" in oracle.lower(),
        # every creature type - an Angel for Seluma, a Phyrexian for Valko (rulebreakers.exempt)
        "changeling": "Changeling" in (c.get("keywords") or []),
        # could lead the deck. Overwritten by the Scryfall COMMANDER_QUERY result in
        # /deck/parse and /deck/card; this type-line guess is only the offline fallback.
        "can_command": ("Legendary" in tl and "Creature" in tl) or "Background" in tl
                       or "can be your commander" in oracle,
        "roles": roles,            # concrete roles (otag index)
        "role": None,              # contextual role - assigned by AI/user later
        "tags": [],                # user tags
        # the printing shown. "printing" (set only when the player or the import picked one) is
        # what exports carry - a default printing is left for the importing site to choose.
        "set": c.get("set"),
        "set_name": c.get("set_name"),
        "collector_number": c.get("collector_number"),
    }


def _print_fields(p: dict) -> dict:
    """The printing-specific fields of a Scryfall card object, in deck-card shape."""
    faces = p.get("card_faces") or []
    img = ((p.get("image_uris") or {}).get("normal")
           or (faces[0].get("image_uris", {}).get("normal") if faces else None))
    return {
        "image": img,
        "image_back": (faces[1].get("image_uris") or {}).get("normal") if len(faces) > 1 else None,
        "scryfall_uri": p.get("scryfall_uri"),
        "set": p.get("set"),
        "set_name": p.get("set_name"),
        "collector_number": p.get("collector_number"),
    }


def _front(n: str | None) -> str:
    return _collection_name(n or "").lower()


async def _apply_printings(cards: list[dict], printings: dict[str, dict]) -> None:
    """Move deck cards onto the printings a pasted export / deck link named ("(CMR) 472").
    A printing Scryfall can't match (typo'd set, wrong number) keeps the default printing."""
    want, ids = {}, []
    for c in cards:
        pr = printings.get(c["name"]) or printings.get(_collection_name(c["name"]))
        if pr:
            want[(pr["set"].lower(), pr["cn"].lower())] = c
            # Scryfall's collector numbers are case-sensitive (The List: "TMP-315"); send them as given
            ids.append((pr["set"].lower(), pr["cn"]))
    for i in range(0, len(ids), 75):
        chunk = ids[i:i + 75]
        async with _scry_sem:
            async with scryfall_client(timeout=30.0) as client:
                try:
                    r = await client.post(f"{SCRYFALL_API}/cards/collection", headers=SCRYFALL_HEADERS,
                                          json={"identifiers": [{"set": st, "collector_number": cn}
                                                                for st, cn in chunk]})
                    data = (r.json().get("data") or []) if r.status_code == 200 else []
                except (httpx.HTTPError, ValueError):
                    data = []
        for p in data:
            c = want.get(((p.get("set") or "").lower(), (p.get("collector_number") or "").lower()))
            if c and _front(p.get("name")) == _front(c["name"]):  # never swap in a different card
                c.update(_print_fields(p))
                c["printing"] = {"id": p.get("id"), "set": p.get("set"), "cn": p.get("collector_number")}


PRINTINGS_CACHE: dict[str, dict] = {}  # lower(name) -> {"name", "default_id", "printings": [...]}


@app.get("/card/printings")
async def card_printings(name: str, _: None = Depends(require_auth)):
    """Every paper printing of a card, newest first, for the deck editor's printing picker."""
    key = name.strip().lower()
    if key not in PRINTINGS_CACHE:
        full = await _resolve_full_card(name)
        if not full or not full.get("prints_search_uri"):
            return JSONResponse({"error": "not found"}, status_code=404)
        found, url = [], full["prints_search_uri"]
        async with _scry_sem:
            async with scryfall_client(timeout=20.0) as client:
                for _page in range(5):  # 175 a page; even basic lands fit
                    try:
                        r = await client.get(url, headers=SCRYFALL_HEADERS)
                    except httpx.HTTPError:
                        break
                    if r.status_code != 200:
                        break
                    data = r.json()
                    found += data.get("data") or []
                    if not data.get("has_more"):
                        break
                    url = data["next_page"]
        if not found:
            return JSONResponse({"error": "lookup failed"}, status_code=502)  # transient: not cached
        prints = []
        for p in found:
            if "paper" not in (p.get("games") or []):
                continue  # Arena / MTGO-only versions can't be sleeved up
            faces = p.get("card_faces") or []
            prices = p.get("prices") or {}
            prints.append({
                **_print_fields(p),
                "id": p.get("id"),
                "thumb": ((p.get("image_uris") or {}).get("small")
                          or (faces[0].get("image_uris", {}).get("small") if faces else None)),
                "released": p.get("released_at"),
                "finishes": p.get("finishes") or [],
                "promo": bool(p.get("promo")),
                "full_art": bool(p.get("full_art")),
                "frame_effects": p.get("frame_effects") or [],
                "border": p.get("border_color"),
                "usd": prices.get("usd") or prices.get("usd_foil") or prices.get("usd_etched"),
            })
        PRINTINGS_CACHE[key] = {"name": full.get("name"), "default_id": full.get("id"), "printings": prints}
    return JSONResponse(PRINTINGS_CACHE[key])


# Who can lead a deck, per Scryfall: is:commander covers legendary creatures and the
# exceptions ("can be your commander" planeswalkers etc., Backgrounds); t:background is
# spelled out so Backgrounds (partnered via "Choose a Background") are never flagged.
COMMANDER_QUERY = "(is:commander or t:background)"
_COMMANDER_OK: dict[str, bool] = {}  # lower(name) -> eligible


async def _apply_commander_eligibility(cards: list[dict]) -> None:
    """Set each deck card's can_command from Scryfall (batched exact-name searches,
    cached). On a Scryfall failure the type-line fallback from _slim_deck_card stays."""
    names = [c["name"] for c in cards if c.get("name")]
    # Only legendary cards (and the type-line/oracle guesses: Backgrounds, "can be your commander")
    # can lead a deck - everything else is a no without asking Scryfall.
    for c in cards:
        n = (c.get("name") or "").lower()
        if n and n not in _COMMANDER_OK and "Legendary" not in (c.get("type_line") or "") \
                and not c.get("can_command"):
            _COMMANDER_OK[n] = False
    unknown = [n for n in dict.fromkeys(names) if n.lower() not in _COMMANDER_OK]
    for i in range(0, len(unknown), 30):  # keep the query URL a sane length
        chunk = unknown[i:i + 30]
        q = COMMANDER_QUERY + " (" + " or ".join(
            f'!"{_collection_name(n).replace(chr(34), "")}"' for n in chunk) + ")"
        async with _scry_sem:
            async with scryfall_client(timeout=20.0) as client:
                try:
                    r = await client.get(f"{SCRYFALL_API}/cards/search", params={"q": q},
                                         headers=SCRYFALL_HEADERS)
                except httpx.HTTPError:
                    continue
        if r.status_code not in (200, 404):  # 404 = none of them qualify
            continue
        found = set()
        for c in (r.json().get("data") or []) if r.status_code == 200 else []:
            found.update({c["name"].lower(), _collection_name(c["name"]).lower()})
        for n in chunk:
            _COMMANDER_OK[n.lower()] = n.lower() in found or _collection_name(n).lower() in found
    for c in cards:
        ok = _COMMANDER_OK.get((c.get("name") or "").lower())
        if ok is not None:
            c["can_command"] = ok


@app.post("/deck/parse")
async def deck_parse(request: Request, _: None = Depends(require_auth)):
    """Parse a pasted decklist - or a deck link (Archidekt / Commander Template / Moxfield) -
    into structured deck cards (name-resolved, role-tagged)."""
    body = await request.json()
    text = body.get("text") or ""
    meta, companion_name = {}, None
    url = find_deck_url(text) if len(_DECK_LINE.findall(text)) < 15 else None
    if url:
        try:
            imp = await import_deck_url(url)
        except DeckImportError as e:
            return JSONResponse({"cards": [], "not_found": [], "error": str(e)})
        except Exception:
            return JSONResponse({"cards": [], "not_found": [], "error": "Couldn't import that deck link right now."})
        pr = imp.get("printings") or {}  # the deck's chosen printings ride along as "(set) cn"
        text = "\n".join(f"{q} {n}" + (f" ({pr[n]['set']}) {pr[n]['cn']}" if n in pr else "")
                         for q, n in imp["cards"])
        meta = {"commander": imp["commanders"], "bracket": imp["bracket"], "source": imp["source"],
                "name": imp["name"], "skipped": imp["skipped"]}
        companion_name = imp.get("companion")
    parsed = parse_decklist(text)
    main = parsed["main"]
    if not url:  # a pasted export can name its commander, companion and board sections too
        meta = {"commander": parsed["commanders"], "skipped": parsed["skipped"]}
        companion_name = (parsed.get("companions") or [None])[0]
    if companion_name:
        full = await _resolve_full_card(companion_name)
        if full:
            meta["companion"] = _slim_deck_card(full, 1)
    qty_by_name = {}
    for e in main:
        qty_by_name[e["card"]] = qty_by_name.get(e["card"], 0) + e["quantity"]
    names = list(qty_by_name)
    resolved, found_names = [], set()
    async with scryfall_client(timeout=30.0) as client:
        for i in range(0, len(names), 75):
            chunk = names[i:i + 75]
            try:
                r = await client.post(
                    f"{SCRYFALL_API}/cards/collection",
                    json={"identifiers": [{"name": _collection_name(n)} for n in chunk]},
                    headers={**SCRYFALL_HEADERS, "Content-Type": "application/json"},
                )
                data = r.json()
            except Exception:
                continue
            for c in data.get("data", []):
                # match back to the requested qty (by canonical or the requested name)
                qty = qty_by_name.get(c.get("name"))
                if qty is None:  # pasted as just the front face of a multi-face card
                    qty = qty_by_name.get(_collection_name(c.get("name", "")))
                if qty is None:  # fuzzy/canonical differs - fall back to any unmatched in chunk
                    qty = next((qty_by_name[n] for n in chunk if n not in found_names), 1)
                resolved.append(_slim_deck_card(c, qty))
                found_names.add(c.get("name"))
    await _apply_commander_eligibility(resolved)
    if parsed.get("printings"):
        await _apply_printings(resolved, parsed["printings"])
    lower_found = {n.lower() for n in found_names} | {_collection_name(n).lower() for n in found_names}
    not_found = [n for n in names if n.lower() not in lower_found
                 and n.lower().split(" // ")[0] not in lower_found]
    return JSONResponse({"cards": resolved, "not_found": not_found, **meta})


@app.post("/deck/roles")
async def deck_roles(request: Request, _: None = Depends(require_auth)):
    """Current concrete roles for a saved deck's cards. Roles are stored in the browser when a
    deck is loaded, so a role-index change (e.g. land fetchers no longer counted as Tutor) would
    otherwise never reach decks people already have."""
    body = await request.json()
    names = [n for n in (body.get("names") or []) if isinstance(n, str)][:300]
    # cards saved before deck cards carried produced_mana: look it up for the deck stats
    mana = [n for n in (body.get("mana") or []) if isinstance(n, str)][:300]
    # and cards saved before they carried a goldfish sim profile
    sim = [n for n in (body.get("sim") or []) if isinstance(n, str)][:300]
    produced, sims = {}, {}
    if mana or sim:
        await _batch_resolve(mana + sim)
        for n in dict.fromkeys(mana + sim):
            full = FULL_CARD_CACHE.get(n.lower()) or await _resolve_full_card(n)
            if full:
                if n in mana:
                    produced[n] = _produced_mana(full)
                if n in sim:
                    sims[n] = _sim_profile(full)
    try:
        from brewbot.analysis import role_index
        roles = {n: role_index.roles_for(n) for n in names}
    except Exception:
        roles = {}
    return JSONResponse({"roles": roles, "produced": produced, "sims": sims})


@app.post("/deck/insight")
async def deck_insight_cached(request: Request, _: None = Depends(require_auth)):
    """The deck analysis for this list (the deck panel's Plan section and the canvas's plan-job groups).
    Body: {"deck": <same shape /chat gets>, "compute": bool}. Without "compute" it never calls a model:
    the analysis already in memory, else one counted from a cached plan and cached card facts, else
    the latest for a mostly-overlapping list ("stale": true), else {"ready": false}. "compute": true
    (advisor accounts only) works a new plan out when there is none - about $0.05-0.10. "recompute": true
    (advisor accounts only) throws away the plan for this list - even one reused from a similar list -
    and works a new one out from the list as it is now."""
    body = await request.json()
    body = body if isinstance(body, dict) else {}
    deck = body.get("deck")
    if not isinstance(deck, dict) or not deck.get("cards") or not deck.get("commander"):
        return JSONResponse({"ready": False})
    can_compute = not _builder_only(request)
    key = f"{_deck_to_text(deck)}#b{deck.get('bracket')}#{_insight_theme(deck)}"  # same key as _insight_lines
    recompute = bool(body.get("recompute")) and can_compute
    if recompute:
        _INSIGHT.pop(key, None)
        old = _INSIGHT_TASKS.get(key)
        if old is None or getattr(old, "_refresh", False) is False:
            inputs = await _insight_inputs(deck)
            if inputs:
                combos = await _deck_combos(deck)
                task = asyncio.create_task(asyncio.to_thread(deck_insight.analyze, *inputs, lambda m: None,
                                                             True, combos))
                task._refresh = True  # a later recompute click waits on this one instead of starting another
                _INSIGHT_TASKS[key] = task
    a, stale = _INSIGHT.get(key), False
    if a is None and key not in _INSIGHT_TASKS:
        try:
            inputs = await _insight_inputs(deck)
            if inputs:
                a = await asyncio.to_thread(deck_insight.analyze, *inputs, lambda m: None, False, None, False)
                if a is not None:
                    _INSIGHT[key] = a
        except Exception as e:  # noqa: BLE001 - a panel extra; report not ready
            log_activity(f"INSIGHT (cached-only) failed: {str(e)[:200]}")
            a = None
    if a is None and (body.get("compute") or recompute) and can_compute:
        task = _INSIGHT_TASKS.get(key)
        if task is None:
            inputs = await _insight_inputs(deck)
            if inputs:
                combos = await _deck_combos(deck)
                task = asyncio.create_task(asyncio.to_thread(deck_insight.analyze, *inputs, lambda m: None,
                                                             False, combos))
                _INSIGHT_TASKS[key] = task
        if task is not None:
            try:
                a = await asyncio.wait_for(asyncio.shield(task), timeout=180)
                if key not in _INSIGHT or recompute:  # a recalculated plan replaces whatever landed meanwhile
                    _INSIGHT[key] = a
                    _log_insight(deck, a, f" ({'Recalculate' if recompute else 'Plan'} button, "
                                          f"user={_session_user(request)!r})")
            except asyncio.TimeoutError:
                return JSONResponse({"ready": False, "computing": True, "can_compute": can_compute})
            except Exception as e:  # noqa: BLE001
                log_activity(f"INSIGHT failed for {' + '.join(deck.get('commander') or [])}: {str(e)[:200]}")
                return JSONResponse({"ready": False, "error": True, "can_compute": can_compute})
            finally:
                if task.done():
                    _INSIGHT_TASKS.pop(key, None)
    if a is None:
        # latest analysis for the same commanders whose cards mostly match this list (an edit ago)
        cmdrs = {str(n).lower() for n in deck.get("commander") or []}
        cur = {str(c.get("name") or "").lower() for c in deck.get("cards") or []} - cmdrs - deck_insight.BASICS
        for k in reversed(list(_INSIGHT)):
            x = _INSIGHT[k]
            if x.get("skipped") or {str(n).lower() for n in x.get("commanders") or []} != cmdrs:
                continue
            old = {str(c.get("name") or "").lower() for c in x.get("cards") or []}  # analysis skips basics
            if old and len(cur & old) >= 0.8 * max(len(cur), len(old)):
                a, stale = x, True
                break
    if a is None:
        return JSONResponse({"ready": False, "computing": key in _INSIGHT_TASKS, "can_compute": can_compute})
    keep = ("commanders", "bracket", "role", "engine", "traps", "plan", "jobs", "cmd_jobs", "lines", "seen", "cards",
            "targets", "path", "reasoning", "check_reasoning",
            "plan_reused", "drift", "skipped", "n_cards")
    return JSONResponse({"ready": True, "stale": stale, "can_compute": can_compute, **{k: a.get(k) for k in keep}})


# Reconsider: the player's second opinion on one proposal, re-judged in place - one focused model
# call with the card texts, the deck analysis and the recent chat, no new chat turn. The page updates
# the proposal card: withdrawn, kept with a better argument, or changed to a new (validated) swap.
RECONSIDER_SYSTEM = """You are a Commander (EDH) deckbuilding advisor re-judging ONE proposal you made, because the player pushed back with a second opinion. Take their point seriously: check it against the cards' actual text, the deck analysis (the jobs each card fills and how thin they are, winning lines, commander synergies) and the conversation. Don't just restate your first reason.

Decide one of:
- "withdraw": their point holds - drop the proposal.
- "keep": you still think it's right - give a better argument that answers their point directly.
- "replace": the slot still needs a change, but a different one fits better - name it in new_cut / new_add (exact card names; a cut must be in the deck, an add must be in the commander's colors and not already in it).

"answer" is what the player reads on the proposal card: 1-3 short sentences, plain, addressed to them. new_reason (replace only) is the one-line reason shown on the new proposal. Leave new_cut / new_add / new_reason empty strings unless replacing."""

RECONSIDER_SCHEMA = {"type": "object", "additionalProperties": False,
                     "required": ["verdict", "answer", "new_cut", "new_add", "new_reason"],
                     "properties": {"verdict": {"type": "string", "enum": ["withdraw", "keep", "replace"]},
                                    "answer": {"type": "string"}, "new_cut": {"type": "string"},
                                    "new_add": {"type": "string"}, "new_reason": {"type": "string"}}}


def _oracle_block(c: dict) -> str:
    faces = c.get("card_faces") or [c]
    text = " // ".join(f.get("oracle_text", "") for f in faces).strip()
    return f"{c.get('name')} {c.get('mana_cost') or ''} - {c.get('type_line') or ''}: {text}"


@app.post("/client/error")
async def client_error(request: Request):
    """A script error in someone's browser, logged so a hang or a dead button can be traced
    afterwards. The page sends at most a few per load; everything is cut short here too."""
    try:
        body = await request.json()
    except Exception:
        return {"ok": False}
    body = body if isinstance(body, dict) else {}
    clip = lambda k, n: " ".join(str(body.get(k) or "").split())[:n]
    log_activity(f"CLIENTERR user={_session_user(request) or '-'} ui={clip('ui', 40)} where={clip('where', 60)} | "
                 f"{clip('message', 300)} | {clip('stack', 600)}")
    return {"ok": True}


@app.post("/proposal/reconsider")
async def proposal_reconsider(request: Request, _: None = Depends(require_ai)):
    body = await request.json()
    body = body if isinstance(body, dict) else {}
    deck, prop = body.get("deck"), body.get("proposal")
    note = " ".join(str(body.get("note") or "").split())[:600]
    if not isinstance(deck, dict) or not deck.get("cards") or not isinstance(prop, dict) or not note:
        return JSONResponse({"error": "need a deck, a proposal and your second opinion"}, status_code=400)
    cut, add = str(prop.get("cut") or "")[:150], str(prop.get("add") or "")[:150]
    if not cut and not add:
        return JSONResponse({"error": "empty proposal"}, status_code=400)
    deck_text = _deck_to_text(deck)
    identity = _deck_identity(deck)
    what = " -> ".join(x for x in (f"cut {cut}" if cut else "", f"add {add}" if add else "") if x)
    cards = [c for c, _ in await _full_cards([(n, 1) for n in (cut, add) if n])]
    insight = await _insight_lines(deck, deck_text) if deck.get("commander") else []
    hist = []
    for m in (body.get("history") or [])[-6:]:
        if isinstance(m, dict) and m.get("text"):
            hist.append(f"[{'PLAYER' if m.get('role') == 'user' else 'ADVISOR'}] {str(m['text'])[:2500]}")
    user = _session_user(request)
    prof = _profile_block(_load_profile(user)) if user else ""
    intake = deck.get("intake") if isinstance(deck.get("intake"), dict) else {}
    head = (f"COMMANDER: {' + '.join(deck.get('commander') or []) or 'not set'} | colors {identity or '?'} | "
            f"bracket {deck.get('bracket') or 'not set'}" + (f"\nTHEIR GAMEPLAN: {intake.get('plan')}" if intake.get("plan") else ""))
    qty = prop.get("qty") if isinstance(prop.get("qty"), int) else 1
    msg = "\n\n".join(x for x in (
        prof, head, "DECK:\n" + deck_text, "\n".join(insight).strip(),
        ("RECENT CHAT:\n" + "\n\n".join(hist)) if hist else "",
        "CARDS IN THE PROPOSAL:\n" + "\n".join(_oracle_block(c) for c in cards),
        f"YOUR PROPOSAL: {what}" + (f" ({qty}x)" if qty > 1 else "")
        + f"\nYOUR REASON: {str(prop.get('reason') or '')[:400]}",
        f'THE PLAYER\'S SECOND OPINION: "{note}"') if x)
    pin, pout = PRICES[REVIEW_MODEL]
    messages = [{"role": "user", "content": msg}]
    usage, got, shown, refused = [0, 0], None, [], []
    t0 = time.monotonic()
    try:
        for attempt in range(2):
            resp = await aclient.messages.create(
                model=REVIEW_MODEL, max_tokens=8000, system=RECONSIDER_SYSTEM, messages=messages,
                extra_body={"thinking": {"type": "adaptive"},
                            "output_config": {"effort": "medium",
                                              "format": {"type": "json_schema", "schema": RECONSIDER_SCHEMA}}})
            usage[0] += resp.usage.input_tokens
            usage[1] += resp.usage.output_tokens
            text = "".join(b.text for b in resp.content if b.type == "text")
            try:
                got = json.loads(text)
            except json.JSONDecodeError:
                got = None
                break
            if got.get("verdict") != "replace":
                break
            shown, refused = await _validate_proposals(
                [{"cut": got.get("new_cut") or "", "add": got.get("new_add") or "",
                  "reason": got.get("new_reason") or ""}], deck, identity)
            if shown or attempt:
                break
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": "That replacement can't be shown: " + "; ".join(refused)
                          + ". Fix it, or keep / withdraw instead."}]
    except Exception as e:  # noqa: BLE001 - API trouble: tell the page, don't 500
        log_activity(f"RECONSIDER failed user={user!r} {what}: {type(e).__name__}: {str(e)[:200]}")
        return JSONResponse({"error": "The advisor couldn't answer - try again."}, status_code=502)
    cost = usage[0] * pin + usage[1] * pout
    if not got:
        log_activity(f"RECONSIDER failed user={user!r} {what} ~${cost:.4f}")
        return JSONResponse({"error": "The advisor couldn't answer - try again."}, status_code=502)
    verdict = got.get("verdict")
    answer = " ".join(str(got.get("answer") or "").split())[:800]
    if verdict == "replace" and not shown:
        verdict = "keep"
        answer += " (My replacement pick didn't check out, so this one stands for now.)"
    out = {"verdict": verdict, "answer": answer}
    new = ""
    if verdict == "replace":
        out["proposal"] = shown[0]
        new = " (" + " / ".join(x for x in (f"cut {shown[0].get('cut')}" if shown[0].get("cut") else "",
                                            f"add {shown[0].get('add')}" if shown[0].get("add") else "") if x) + ")"
    log_activity(f"RECONSIDER user={user!r} {what} -> {verdict}{new} in={usage[0]} out={usage[1]}"
                 f" ~${cost:.4f} {time.monotonic() - t0:.0f}s")
    return JSONResponse(out)


@app.post("/deck/ids")
async def deck_ids(request: Request, _: None = Depends(require_auth)):
    """Scryfall card ids for deck cards that don't carry a chosen printing - Archidekt's
    playtester link names cards by id. Default printing, same as the deck view shows."""
    body = await request.json()
    names = [n for n in (body.get("names") or []) if isinstance(n, str)][:300]
    await _batch_resolve(names)
    ids = {}
    for n in names:
        full = FULL_CARD_CACHE.get(n.lower()) or await _resolve_full_card(n)
        if full and full.get("id"):
            ids[n] = full["id"]
    return JSONResponse({"ids": ids})


# Auto fill: cards for one short section of the deck template, best fit first - Recommander's
# picks for this commander + list where the role index files them under the section, topped up
# from Scryfall (the section's otags in the deck's colors, most played first). Ramp that comes down
# before the operational threshold ranks first: ramp after it is dead weight.
_FILL_ROLES = {"ramp": ("Ramp",), "draw": ("Draw",),
               "interaction": ("Target Interaction", "Mass Interaction"), "protection": ("Protection",)}
_FILL_LABEL = {"ramp": "ramp", "draw": "card draw", "interaction": "interaction", "protection": "protection"}


@app.post("/deck/fill")
async def deck_fill(request: Request, _: None = Depends(require_auth)):
    from brewbot.analysis import role_index
    from brewbot.mtg_tools import _recommander_post
    body = await request.json()
    section = str(body.get("section") or "")
    if section not in _FILL_ROLES:
        return JSONResponse({"error": "unknown section"}, status_code=400)
    num = lambda k, d: int(body.get(k)) if str(body.get(k, "")).lstrip("-").isdigit() else d
    want = max(1, min(num("n", 6), 12))
    cmdrs = [n[:150] for n in body.get("commander") or [] if isinstance(n, str)][:2]
    names = [n[:150] for n in body.get("cards") or [] if isinstance(n, str)][:300]
    exclude = [n[:150] for n in body.get("exclude") or [] if isinstance(n, str)][:300]
    skip = {_collection_name(n).lower() for n in names + cmdrs + exclude}
    ident = "".join(x for x in str(body.get("identity") or "") if x in "WUBRG") or "C"
    threshold = max(1, min(num("threshold", 4), 8))
    bracket = num("bracket", 0)
    # Game Changer room from the deck's own cards (per-category caps: B3 bans Permanent Fast Mana,
    # B4 allows 6 with at most 3 fast mana). The client's "gc" count is no longer needed.
    gc_room, _ = brackets.gc_room(bracket or None, names + cmdrs)
    roles = set(_FILL_ROLES[section])
    picks: list[tuple[dict, str]] = []

    def fits(full: dict | None) -> bool:
        if not full or _collection_name(full.get("name", "")).lower() in skip:
            return False
        if (full.get("legalities") or {}).get("commander") != "legal" or full.get("digital"):
            return False
        if "Land" in (full.get("type_line") or "").split("//")[0]:
            return False
        if full.get("game_changer") and not brackets.can_add_gc(
                bracket or None, names + cmdrs + [f["name"] for f, _ in picks], full["name"]):
            return False
        return True

    recs = []
    if cmdrs:
        try:
            data = await _recommander_post({
                "card_format": "name", "commander": cmdrs[0], "partner": cmdrs[1] if len(cmdrs) > 1 else None,
                "deck": [n for n in names if n.lower() not in {c.lower() for c in cmdrs}], "weighted_deck": None})
            if data.get("result_code") == "success":
                recs = [r for r in (data.get("data") or {}).get("recommendations") or [] if r.get("name")]
        except Exception:
            recs = []
    recs = [r for r in recs if _collection_name(r["name"]).lower() not in skip
            and roles & set(role_index.roles_for(r["name"]))][:60]
    await _batch_resolve([r["name"] for r in recs])
    for r in recs:
        full = FULL_CARD_CACHE.get(r["name"].lower())
        if fits(full):
            picks.append((full, "Decks with this commander and cards like yours play it (Recommander)"))
            skip.add(_collection_name(full["name"]).lower())
    if len(picks) < want + 4:  # top up with the section's most-played cards in these colors
        q = (f"({' or '.join(role_index.ROLE_OTAG[x] for x in _FILL_ROLES[section])}) id<={ident} "
             "legal:commander -t:land game:paper" + (" -is:gamechanger" if gc_room <= 0 else "")
             + (f" mv<={max(2, threshold - 1)}" if section == "ramp" else ""))
        found = await _scryfall_get("/cards/search", {"q": q, "order": "edhrec", "unique": "cards"})
        for full in (found or {}).get("data") or []:
            if len(picks) >= want + 12:
                break
            if fits(full):
                FULL_CARD_CACHE.setdefault(full["name"].lower(), full)
                rank = full.get("edhrec_rank")
                picks.append((full, f"Popular {_FILL_LABEL[section]} in your colors"
                                    + (f" (EDHREC #{rank:,})" if rank else "")))
                skip.add(_collection_name(full["name"]).lower())
    if section == "ramp":  # stable: fit order kept within each half
        picks.sort(key=lambda p: (p[0].get("cmc") or 0) >= threshold)
    cards = []
    for full, why in picks[:want]:
        card = _slim_deck_card(full, 1)
        card["reason"] = why
        cards.append(card)
    return JSONResponse({"section": section, "cards": cards})


AUTOCOMPLETE_CACHE: dict[str, list] = {}


@app.get("/card/search")
async def card_search(q: str, commander: bool = False, _: None = Depends(require_auth)):
    """Card-name autocomplete for the deck editor's add-card box (Scryfall autocomplete, cached).
    commander=1: only cards that can lead a deck, most-played first (the build brief's picker)."""
    key = q.strip().lower()
    if len(key) < 2:
        return JSONResponse({"names": []})
    if commander:
        ckey = "cmdr:" + key
        if ckey not in AUTOCOMPLETE_CACHE:
            term = key.replace('"', "")
            # Rulebreakers are not_legal in Commander but lead decks by agreement (rulebreakers.py)
            data = await _scryfall_get("/cards/search", {"q": f'name:"{term}" {COMMANDER_QUERY} '
                                                               '(legal:commander or o:rulebreaker)',
                                                          "order": "edhrec"})
            if data is None:  # 404 (no match) and failures both land here - don't cache
                return JSONResponse({"names": []})
            AUTOCOMPLETE_CACHE[ckey] = [c["name"] for c in data.get("data") or []][:12]
        return JSONResponse({"names": AUTOCOMPLETE_CACHE[ckey]})
    if key not in AUTOCOMPLETE_CACHE:
        data = await _scryfall_get("/cards/autocomplete", {"q": key})
        if data is None:
            return JSONResponse({"names": []})  # transient failure: don't cache
        AUTOCOMPLETE_CACHE[key] = data.get("data", [])[:12]
    return JSONResponse({"names": AUTOCOMPLETE_CACHE[key]})


_SCRYFALL_ID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


@app.get("/deck/card")
async def deck_card(name: str = "", id: str = "", set: str = "", cn: str = "",
                    _: None = Depends(require_auth)):
    """One card in the deck-object shape (same as /deck/parse items), for add-card. A Scryfall
    id or set + collector number (a card dragged in from Scryfall / EDHREC) picks that printing."""
    data, picked = None, False
    if _SCRYFALL_ID.match(id.lower()):
        data = await _scryfall_get(f"/cards/{id.lower()}", {})
    elif re.fullmatch(r"[a-z0-9]{2,6}", set.lower()) and re.fullmatch(r"[0-9a-z★†-]{1,8}", cn.lower()):
        data = await _scryfall_get(f"/cards/{set.lower()}/{cn.lower()}", {})
    if data and data.get("digital"):  # an Arena-only printing: use the card's paper default
        name, data = data.get("name", "") or name, None
    picked = data is not None
    if data is None and name.strip():
        data = await _resolve_full_card(name)
    if not data:
        return JSONResponse({"error": "not found"}, status_code=404)
    card = _slim_deck_card(data, 1)
    if picked:
        card["printing"] = {"id": data.get("id"), "set": data.get("set"), "cn": data.get("collector_number")}
    await _apply_commander_eligibility([card])
    return JSONResponse(card)


async def _batch_resolve(names: list[str]) -> None:
    """Fill CARD_IMG_CACHE (and FULL_CARD_CACHE) for these names: Scryfall's collection endpoint
    (75 per call) for exact names, the fuzzy resolver for the rest. Cached names cost nothing."""
    todo = [n for n in dict.fromkeys(names) if n.lower() not in CARD_IMG_CACHE]
    failed: set[str] = set()  # names whose collection call failed - retried next time, not fuzzed
    for i in range(0, len(todo), 75):
        chunk = todo[i:i + 75]
        async with _scry_sem:
            async with scryfall_client(timeout=30.0) as client:
                try:
                    r = await client.post(f"{SCRYFALL_API}/cards/collection", headers=SCRYFALL_HEADERS,
                                          json={"identifiers": [{"name": _collection_name(n)} for n in chunk]})
                    ok = r.status_code == 200
                    data = (r.json().get("data") or []) if ok else []
                except (httpx.HTTPError, ValueError):
                    ok, data = False, []
        if not ok:
            # A failed batch (timeout, lockout) used to send every name in it down the one-by-one
            # fuzzy chain (up to 7 calls each) - a burst that re-triggers Scryfall's 429 lockout.
            failed.update(chunk)
            continue
        by_name = {}
        for full in data:
            by_name[full["name"].lower()] = full
            by_name[_collection_name(full["name"]).lower()] = full
        for n in chunk:
            full = by_name.get(n.lower()) or by_name.get(_collection_name(n).lower())
            if full:
                for k in (n.lower(), full["name"].lower()):  # warms /deck/card for "+ Add"
                    FULL_CARD_CACHE.setdefault(k, full)
                CARD_IMG_CACHE[n.lower()] = _slim_card(full)
    # typos, nicknames, partial names: the fuzzy resolver (paced, cached)
    rest = [n for n in todo if n.lower() not in CARD_IMG_CACHE and n not in failed]
    for n, slim in zip(rest, await asyncio.gather(*(_resolve_card(n) for n in rest))):
        CARD_IMG_CACHE[n.lower()] = slim


# =============================================================================
# ADMIN: saved chats + activity log viewer (/admin)
# =============================================================================
# Chats live in each player's browser; the server also keeps a copy of every conversation (the
# history the page sends with each message + the answer) so the admin can read them. Players see
# a notice saying so (sidebar + sign-up page). Admins = ADVISOR_ADMINS (comma-separated usernames).
CHAT_STORE = Path(os.getenv("ADVISOR_CHAT_STORE") or paths.ROOT / "chat_store")
ADMINS = {u.strip().lower() for u in (os.getenv("ADVISOR_ADMINS") or "").split(",") if u.strip()}
_SID_OK = re.compile(r"^[A-Za-z0-9_-]{6,80}$")


def _is_admin(request: Request) -> bool:
    if not AUTH_ENABLED:
        return False  # the login-free dev server never exposes other people's chats
    return (request.session.get("user") or "").lower() in ADMINS


async def require_admin(request: Request) -> None:
    await require_auth(request)
    if not _is_admin(request):
        raise HTTPException(status_code=404)  # don't advertise that the page exists


def _save_chat(session_id: str, user: str, history: list, answer: dict | None, deck: dict | None) -> None:
    """Write this chat's transcript (atomic). Never raises - saving must not break a reply."""
    try:
        if not _SID_OK.match(session_id or "") or not isinstance(history, list):
            return
        CHAT_STORE.mkdir(exist_ok=True)
        path = CHAT_STORE / f"{session_id}.json"
        old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        msgs = [m for m in history if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
        if answer:
            msgs = msgs + [answer]
        first = next((m.get("text") or "" for m in msgs if m.get("role") == "user"), "")
        slim_deck = None
        if isinstance(deck, dict) and deck.get("cards"):
            slim_deck = {"commander": deck.get("commander") or [], "bracket": deck.get("bracket"),
                         "companion": (deck.get("companion") or {}).get("name") if isinstance(deck.get("companion"), dict) else None,
                         "cards": [[c.get("name"), int(c.get("qty") or 1)] for c in deck["cards"] if c.get("name")]}
        rec = {"sid": session_id, "user": user or old.get("user") or "-",
               "title": " ".join(first.split())[:80] or "(empty)",
               "created": old.get("created") or datetime.datetime.now().isoformat(timespec="seconds"),
               "updated": datetime.datetime.now().isoformat(timespec="seconds"),
               "messages": msgs, "deck": slim_deck or old.get("deck")}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except Exception as e:
        print(f"chat save failed: {e}", flush=True)


class _AnswerCapture:
    """Rebuilds the finished answer (text + proposals/question/start-deck) from the SSE stream,
    the same way the page does, so the saved transcript matches what the player saw."""
    def __init__(self):
        self.text, self.proposals, self.question, self.start_deck = "", [], None, None

    def feed(self, chunk: str) -> None:
        if not chunk.startswith("event: "):
            return
        head, _, rest = chunk.partition("\n")
        event = head[7:].strip()
        if event not in ("text", "replace", "reset", "proposals", "question", "start_deck"):
            return
        try:
            data = json.loads(rest.partition("data: ")[2].strip() or "{}")
        except ValueError:
            return
        if event == "text":
            self.text += data.get("text", "")
        elif event == "replace":
            self.text = data.get("text", "")
        elif event == "reset":
            self.text = data.get("keep", "")
        elif event == "proposals":
            self.proposals += data.get("items") or []
        elif event == "question":
            self.question = data
        elif event == "start_deck":
            self.start_deck = data

    def entry(self) -> dict | None:
        if not (self.text.strip() or self.proposals or self.question or self.start_deck):
            return None
        e = {"role": "assistant", "text": self.text}
        if self.proposals:
            e["proposals"] = self.proposals
        if self.question:
            e["question"] = self.question
        if self.start_deck:
            e["startDeck"] = self.start_deck
        return e


_LOG_FIELDS = re.compile(r"\b(sid|user|ip|client)=(\S+)")


def _read_activity(limit: int = 600) -> list[dict]:
    """Newest-first parsed activity lines; answers/proposals inherit the user of their QUERY."""
    path = ACTIVITY_LOG
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[-max(limit * 3, 3000):]
    rows, sid_user, sid_test = [], {}, {}
    for ln in lines:
        ts, _, ev = ln.partition(" | ")
        kind = ev.split(" ", 1)[0] if ev else ""
        f = dict(_LOG_FIELDS.findall(ev))
        sid = f.get("sid")
        user = f.get("user")
        test = (user == "-" or f.get("ip") in ("127.0.0.1", "::1") or f.get("client") == "testclient"
                or (user or "").lower().startswith("friend_"))
        if sid and kind == "QUERY":
            sid_user[sid], sid_test[sid] = user, test
        if sid and not user:
            user, test = sid_user.get(sid), sid_test.get(sid, False)
        rows.append({"ts": ts, "kind": kind, "user": user, "sid": sid, "test": test, "text": ev})
    return rows[::-1][:limit]


@app.get("/admin")
async def admin_page(_: None = Depends(require_admin)):
    return HTMLResponse(ADMIN_FILE.read_text(encoding="utf-8"))


@app.get("/admin/api/activity")
async def admin_activity(n: int = 600, _: None = Depends(require_admin)):
    return JSONResponse({"rows": _read_activity(min(max(n, 50), 5000))})


@app.get("/admin/api/chats")
async def admin_chats(_: None = Depends(require_admin)):
    out = []
    for p in CHAT_STORE.glob("*.json") if CHAT_STORE.exists() else []:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        msgs = d.get("messages") or []
        out.append({"sid": d.get("sid"), "user": d.get("user"), "title": d.get("title"),
                    "updated": d.get("updated"), "created": d.get("created"), "n": len(msgs),
                    "commander": ((d.get("deck") or {}).get("commander") or []),
                    "cards": sum(q for _, q in ((d.get("deck") or {}).get("cards") or []))})
    out.sort(key=lambda x: x.get("updated") or "", reverse=True)
    return JSONResponse({"chats": out})


@app.get("/admin/api/chats/{sid}")
async def admin_chat(sid: str, _: None = Depends(require_admin)):
    if not _SID_OK.match(sid):
        raise HTTPException(status_code=404)
    path = CHAT_STORE / f"{sid}.json"
    if not path.exists():
        raise HTTPException(status_code=404)
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.get("/admin/api/users")
async def admin_users(_: None = Depends(require_admin)):
    rows = _read_activity(5000)
    last, queries = {}, {}
    for r in rows:
        u = (r.get("user") or "").lower()
        if not u or u == "-":
            continue
        last.setdefault(u, r["ts"])
        if r["kind"] == "QUERY":
            queries[u] = queries.get(u, 0) + 1
    chats = {}
    for p in CHAT_STORE.glob("*.json") if CHAT_STORE.exists() else []:
        try:
            u = (json.loads(p.read_text(encoding="utf-8")).get("user") or "").lower()
        except Exception:
            continue
        chats[u] = chats.get(u, 0) + 1
    users = []
    for key, acct in accounts._load().items():  # never send password hashes
        users.append({"user": acct.get("username"), "kind": "account", "created": acct.get("created"),
                      "last_login": acct.get("last_login"), "last_seen": last.get(key),
                      "queries": queries.get(key, 0), "chats": chats.get(key, 0), "admin": key in ADMINS})
    for name in ACCOUNTS:  # shared logins from .env
        key = name.lower()
        users.append({"user": name, "kind": "shared login", "created": None, "last_login": None,
                      "last_seen": last.get(key), "queries": queries.get(key, 0), "chats": chats.get(key, 0),
                      "admin": key in ADMINS})
    users.sort(key=lambda x: x.get("last_seen") or "", reverse=True)
    return JSONResponse({"users": users})


@app.post("/deck/companion")
async def deck_companion(request: Request, _: None = Depends(require_auth)):
    """Companion check for the page: {cards: [{name, qty}], commander: [names], companion: name}."""
    body = await request.json()
    entries = [(str(c.get("name")), int(c.get("qty") or 1)) for c in (body.get("cards") or [])[:250] if c.get("name")]
    return JSONResponse(await _companion_report(entries, [str(n) for n in body.get("commander") or []],
                                                body.get("companion")))


@app.post("/cards")
async def cards_batch(request: Request, _: None = Depends(require_auth)):
    """Many /card lookups in one request: cached names answer at once, the rest go to
    Scryfall's collection endpoint (75 per call); names it can't match fall back to the
    fuzzy single-card resolver. -> {"cards": {requested name: card | null}}"""
    body = await request.json()
    names = [str(n).strip() for n in (body.get("names") or []) if str(n).strip()][:120]
    await _batch_resolve(names)
    out = {}
    try:
        from brewbot.analysis import role_index
    except Exception:
        role_index = None
    for n in names:
        slim = CARD_IMG_CACHE.get(n.lower())
        if slim:
            slim = dict(slim)
            try:
                slim["roles"] = role_index.roles_for(slim.get("name") or n) if role_index else []
            except Exception:
                slim["roles"] = []
        out[n] = slim
    return JSONResponse({"cards": out})


@app.get("/card")
async def card(name: str, _: None = Depends(require_auth)):
    key = name.strip().lower()
    if key not in CARD_IMG_CACHE:
        CARD_IMG_CACHE[key] = await _resolve_card(name)
    slim = CARD_IMG_CACHE[key]
    if slim is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    # Attach concrete roles (otag index) so the canvas can group cards by role.
    out = dict(slim)
    try:
        from brewbot.analysis import role_index
        out["roles"] = role_index.roles_for(slim.get("name") or name)
    except Exception:
        out["roles"] = []
    return JSONResponse(out)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("brewbot.web.app:app", host="127.0.0.1", port=8000, reload=False)
