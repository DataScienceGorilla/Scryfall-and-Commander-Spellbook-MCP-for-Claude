# Deckbuilding Advisor — Architecture & Handoff

A local, self-hosted web app that gives **tailored MTG Commander deckbuilding advice** with a
Scryfall card canvas. It's built on the same tool layer as the MCP server / Discord bot in this
repo. This doc is the single source of truth for how it works and how to keep building it.

> **Status (2026-09-30):** the advisor is fully working, behind a login page, and kept alive on the
> user's PC by a supervisor + logon task. The current build-out is the **Deck Workbench** (turning it
> into an agentic deckbuilder) — see [Deck Workbench](#8-deck-workbench-roadmap). Phases 1–2
> (deck object + full manual editor) are done; phases 3–4 are next. Pending: switching the tunnel to
> the user's domain **brewbot.link** (needs their Cloudflare tunnel token in `.env`).

### Open TODOs
- [ ] **Run the app at boot, signed in or not** (on hold — user said don't do it yet). Today the "MTG
  Advisor" task starts at *logon*, so signing out or rebooting without signing in takes brewbot.link
  down (502) even though the Cloudflared service tunnel stays up. Plan: re-register the task with an
  `-AtStartup` trigger + `S4U` principal ("run whether user is logged on or not", no stored password —
  fine since the app only needs local files + internet). Needs a one-time elevated run of
  `install_autostart.ps1` (UAC prompt); update the script first.
- [x] **Commit today's work** — committed and pushed (9bc96b0 … 6b58659), `feat/deckbuilding-advisor` synced.
- [x] **Phase 3 step 1:** the editor's deck is sent to `/chat` (see [Live deck + memory](#live-deck--session-memory)).
- [x] **Phase 3 step 2 - proposals + questions** (2026-09-30): two advisor-only tools (`UI_TOOLS`).
  `propose_changes` (cuts/adds/swaps + reason) -> server-validated by `_validate_proposals` (add must
  resolve, be Commander-legal, in the commander's identity and not already in the deck; cut must be in
  the deck and not a must-keep; refusals go back to the model) -> SSE `proposals` -> accept/reject cards
  under the message (Accept all / Reject all; one undo per batch) that apply to the deck panel.
  `ask_player` (question + 2-6 options, optional multi) -> SSE `question` -> answer buttons; a tap sends
  the answer as the player's message. Statuses/answers live on the conversation entry
  (`entry.proposals[].status`, `entry.question.answer`) and `_decisions_summary` appends them to that
  assistant turn in the history, so the model knows what was accepted/rejected/answered. Tested live:
  3 swaps in 12 s; a direction question in 4 s; the follow-up built on the answer and didn't re-propose
  a rejected swap or touch a must-keep.
- [x] **Guided build from scratch** (user idea, 2026-09-30; built 2026-10-02): start with no list - the agent runs the
  brief (commander, bracket, gameplan, budget), then builds the 99 with the player section by section
  (ramp, draw, interaction, engine, payoffs, lands), proposing packages the player accepts/rejects
  into the empty deck. Builds on the Phase 3 proposal + question tools.
  - [x] First step (2026-10-02): `start_deck` UI tool - with no deck, once the commander is settled the
    advisor offers a "Start a deck with X" card; Create deck makes the deck object (commander, bracket,
    plan) and auto-continues, then the advisor fills it with propose_changes batches.
  - [x] Build mode (2026-10-02): "Build from scratch" button -> New build brief (commander-only search via
    `/card/search?commander=1`) -> `deck.build` turns on BUILD MODE. Section targets (Rebel Lily: 38 lands,
    24 ramp+draw split by commander MV, 10 interaction, 3 protection, gameplan = the rest; editable,
    gameplan absorbs edits) with a progress panel; each card counts once (lands > ramp > draw >
    interaction > protection > gameplan) - same rule in `_build_counts` and `buildCounts`. The CURRENT
    DECK block carries the targets + next section; the advisor fills one section per proposal batch,
    auto-continuing after decisions. "Fill N basics" splits by pips (smoothed). Proposals take `qty` for
    basics. "Finish build" sets `build.done`. Scryfall calls are paced (~9/s) and 429s retried
    (`mtg_tools._PacedTransport`).
  - Ideas next: curve view while building, nonbasic land suggestions before basics fill, contextual
    roles (Enabler/Payoff) feeding the Gameplan count.
- [x] **Phase 4 - deck brief (commander picker + intake questionnaire)** (2026-09-30): a modal
  (`openIntake`) that opens when a pasted/linked deck arrives - *before* the advisor answers (`send()`
  awaits it) - and from the toolbar's 📝 Brief button. Commander: tiles of the deck's
  Scryfall-eligible commanders (`can_command`), up to 2, or add by name. Then target bracket, gameplan
  text + style chips, must-keep cards, avoid chips + text, budget, playgroup notes. Saved on
  `deck.intake`; sent with the deck; `_brief_lines()` renders it as a PLAYER BRIEF in the CURRENT DECK
  block, which the prompt treats as authoritative (never cut must-keeps, never recommend avoids).
  Changing it later adds "player updated their deck brief" to the next edit note. Auto-opens only for
  a fresh paste without a brief, or while the commander is missing (unless skipped).
- [x] **Deck link import** (2026-09-30): `mtg_tools.import_deck_url` — used by `/deck/parse` (fills the
  panel incl. commander + bracket, skips maybe/side boards) and by the Spellbook tools' `decklist_url`
  (advisor, Discord bot, MCP server). **Archidekt works** (public API: `isPremier` category =
  commander, primary category's `includedInDeck` = board, `edhBracket`). **Moxfield** (invite-only
  API, Cloudflare 403) and **Commander Template** (Cloudflare challenge on its pages) return a clear
  "paste the exported list instead" message — we deliberately don't work around their bot protection.
  Options: apply to Moxfield for an API user-agent; ask Rebel Lily's team about an export/API. The
  Commander Template parser (Next.js flight data: `selectedCommanders`, `deckInstances`,
  `maybeboardInstances`, `deckBracket`) is written and works on the page HTML if access is granted.
- [x] **Bracket tool fixed** (2026-09-30): Spellbook's `estimate-bracket` returns EVERY card in
  `cards` with per-card `gameChanger`/`massLandDenial`/`extraTurn`/`banned` flags; the tool listed all
  of them as "game changers" (friend's deck: "100"). Its tags are Spellbook's own tiers (E Exhibition,
  C Core, O Oddball, P Powerful, S Spicy, R Ruthless, B Banned — from its OpenAPI schema), not
  official brackets; the old E/C/U/O→1–4 map was wrong. Fixed in `mtg_tools` and `mtg_mcp`.
- [x] **Stale tabs** (2026-09-30): a tab opened before a deploy kept running old JS (e.g. no deck sent
  to the AI). The server stamps the page with `UI_VERSION` (sha1 of the UI file, `_ui_page()`); the
  page sends it with `/chat` and re-checks `GET /version` on tab focus → refresh banner. Pages older
  than this get `STALE_NOTE` prepended to the answer instead.
- [x] **Near-miss combos ≠ combos** (2026-09-30): `spellbook_find_combos_in_decklist` now prints
  "COMBOS IN THE DECK" vs "NOT COMBOS - near-misses", each near-miss as "ADD <missing card> (with
  <pieces already in deck>) -> result [Spellbook combo tier]"; the prompt forbids counting near-misses
  toward power/bracket and frames the ADD card as a bracket-checked recommendation.
- [x] **Cost reducers = Ramp** (2026-09-30): `ROLE_OTAG["Ramp"] = (otag:ramp or otag:cost-reducer)`
  (+331 cards: Medallions, Herald's Horn, Urza's Incubator, Goreclaw…); `otag:cost-reducer-self`
  deliberately excluded. Index rebuilt (writes are now atomic).
- [x] `scryfall_get_decklist_details` accepts `decklist_url` too (it was text-only, so the AI told the
  player it "only works off a pasted list").
- [x] **Fuzzy card names** (2026-09-30): `mtg_tools.resolve_card` — Scryfall `fuzzy` handles typos
  but refuses AMBIGUOUS names ("Morcant", "Krenko"); fallback = `name:"…"` search ordered by EDHREC
  (best match + up to 7 alternates, which `scryfall_get_card` lists so the model can correct itself),
  then autocomplete with the query trimmed back up to 3 chars for mid-word typos ("craterhof").
  Used by the AI's `scryfall_get_card`, the MCP server, and the app's `/card` + `/deck/card`.
- [x] **Multi-face cards dropped from batch lookups** (2026-09-30): Scryfall `/cards/collection`
  rejects "Front // Back" names → `_collection_name()` sends the front face (tool + `/deck/parse`).
- [x] **Export-aware paste parsing** (2026-09-30): `mtg_tools.parse_decklist` handles "1x" quantities,
  set/collector suffixes, `*F*` markers, section headers (Commander / Deck / Sideboard / Maybeboard,
  "// X (n)", "X:"), and Archidekt's per-line `[Categories{top}] ^tags^` - commander from a Commander
  header/category, maybe/side boards dropped (the old parser kept them!). Bare names count only in
  names-only lists or under a Commander header. `/deck/parse` returns `commander` + `skipped` for pastes.
  **Root cause of a live regression:** Archidekt's "1x" lines didn't match the deck-line regex, so the
  paste was treated as no deck -> routed to **Haiku** (misread cards, missed synergies) and never
  loaded into the editor. `pick_model` now also sends any conversation over 1,500 chars to Sonnet.
  Still open: a commander-picker prompt when a paste has no Commander section (Moxfield plain text).
- [x] **Commander eligibility from Scryfall** (2026-09-30): `can_command` now comes from
  `COMMANDER_QUERY = (is:commander or t:background)` (batched exact-name searches, cached per card)
  in `/deck/parse` + `/deck/card`; the type-line guess is only an offline fallback. Fixes Backgrounds
  (Agent of the Iron Throne) being flagged "can't normally be a commander".
- [x] **Companions + deck stats** (2026-10-03): `companions.py` checks the 10 Ikoria companions against the
  whole deck incl. the commander (front faces; Zirda approximate). Companion lives on `deck.companion`
  (outside the 100): Brief picker (`/deck/companion` options in the commander's colors), panel slot with
  status, exports, paste "Companion" section / Archidekt "Companion" category. Lutri = banned as a
  companion; Yorion only under a "no maximum deck size" commander (Whtz) with 120+ cards. Curve (nonland,
  commander excluded, creature vs other) + one-main-type breakdown in the panel and the CURRENT DECK block.
- [x] **Rulebreaker commanders** (2026-10-03): `rulebreakers.py` (+ `rbExempt` in the page) - the 8
  Mystery Booster Commander Edition "Rulebreaker" commanders' color-identity exceptions are honored by the
  panel's off-color flags, proposal validation and the reply color check; Whtz lifts the 100 max.
  (2026-10-27) Scryfall has them `not_legal` in Commander, so the brief's commander search uses
  `(legal:commander or o:rulebreaker)` and start_deck lets them through (`rulebreakers.is_rulebreaker`);
  Changeling cards count as Angels (Seluma) and Phyrexians (Valko) via the slim card's `changeling` flag.
- [x] **Printing selection** (2026-10-08): the card editor's Printing row opens a picker of every paper
  printing (`GET /card/printings`, newest first, filterable, hover to preview); the choice sets the card's
  art and `printing` `{id, set, cn}` (undoable). Pasted `(SET) 123` suffixes and Archidekt links keep their
  printings on import (`_apply_printings`; an unmatched printing falls back to the default). Archidekt and
  Arena/Moxfield exports carry chosen printings; the plain export stays bare. Picking the default clears it.
- [x] **Admin page** (2026-10-05): `/admin` (`advisor_admin.html`) for usernames in `ADVISOR_ADMINS`
  (.env; currently AtlasAndromeda) - 404 for everyone else. Every `/chat` saves the chat's transcript
  (the page's history + the captured answer incl. proposals/questions/start-deck, plus a deck summary)
  to `chat_store/<session>.json` (gitignored). Tabs: Chats (by user, transcript + deck), Activity (log
  with user/event filters, "hide test traffic" = user `-`, localhost, testclient, Friend_*), Users
  (accounts + shared logins, last seen, message/chat counts; never password hashes). Players are told:
  a note under the chat list and on the sign-up page. No retention limit yet.
- [x] **Chats per account** (2026-10-08): `/me/chats` GET/PUT/DELETE keep each account's chats in
  `user_chats/<user>/<id>.json` (gitignored) with a `rev`; a save from a stale `rev` gets 409 + the
  current copy and the page keeps whichever copy has more messages. The page caches per account in
  localStorage (`mtg_advisor_chats_v1:<user>`) and syncs on load / tab focus / ~1.5 s after edits.
  A browser's old browser-wide chats move once into the first account that signs in there (old key
  kept for rollback, `:migrated` marker). Login-free dev server stays localStorage-only.
- [x] **Retired the shared `coolpeople` login** (2026-10-08): `ADVISOR_USER`/`ADVISOR_PASSWORD` removed
  from `.env`; the old password moved to `ADVISOR_SITE_CODE` (the site code used to fall back to it).
- [x] **Player profile - cross-chat memory** (2026-10-09): the advisor learns each account's deckbuilding
  habits and brings them into every chat. `user_profiles/<user>.json` (gitignored): learned `text`
  (sections: play style & power, habits, likes, dislikes, constraints, how they like advice, decks),
  `notes` the player told it (verbatim), a `learn` switch, and `learned` = {chat session id: messages
  folded in}. **Learning:** after an answer, once a chat has `PROFILE_LEARN_MIN_NEW` (6) unread messages,
  a background Sonnet call (`_learn_profile`, effort medium, ~$0.01-0.05) merges them in - the player's
  messages, the advisor's replies clipped, and every proposal/question with the decision + the player's
  reason (`_decisions_summary`), plus the deck brief. The prompt is deliberately conservative (one
  rejected card isn't a dislike; one request isn't a habit; never restate the notes). **Player vs deck
  (2026-10-09, user feedback):** the learner applies a transfer test - would it hold for a completely
  different deck? "Pushes for more ramp" is the player; "likes sacrifice payoffs" in an aristocrats deck
  is that deck, filed as sub-bullets under it in `## Decks` (when unsure -> the deck). The advisor prompt
  says Decks entries apply only to those decks. The first live profile (one Dina chat had put "builds
  lifegain/sacrifice decks" and ~18 Dina cards in the player sections) was re-filed. A player edit made
  mid-learn wins. **Told directly:** the `remember_about_player` UI tool saves a note when the player
  states a lasting preference -> SSE `remembered` -> toast. **Use:** a PLAYER PROFILE system block
  between the prompt and SESSION MEMORY, with no cache breakpoint of its own (the API allows 4, all used),
  snapshotted per chat (`_profile_snapshots`) so background learns don't bust that chat's cache; player
  edits drop the snapshots. The prompt treats it as defaults that the brief / deck / current chat override.
  **Page:** Settings > Memory > "What Brew Bot remembers" (`openProfile`): notes (add / x), the learned
  text (editable, Save), the learn switch, "Learn from N past chats" (`POST /me/profile/learn`: up to 15
  unlearned saved chats, oldest first, background; the panel polls), Forget everything (keeps the
  `learned` markers so old chats don't creep back). Signed-in only; the sidebar privacy note mentions it.
  Verified live on a throwaway instance: Haiku called the tool on "for all my decks: no infinite combos,
  no fetch lands", and the learner pulled 38 lands / no rituals (with reason) / $10 budget / batches of 5
  from a Meren excerpt without generalizing an off-color rejection. Ideas next: show profiles on the
  admin Users tab; a per-chat "don't learn from this chat" toggle.
- [ ] **BUG: a typed message during the auto-continue countdown skips the NEXT batch** (friend's
  Stone Soup session, 2026-10-08 14:50-14:52). `maybeAutoContinue`'s `go()` keeps its timer when the
  player types and sends during the 4 s countdown; it just waits out the stream (`setTimeout(go, 1500)`)
  and then fires anyway - after the new reply has arrived. So it sends the OLD batch's "Done deciding -
  accepted N" (wrong count), `send()` marks the NEW reply's proposals skipped, and `hideTray()` hides
  them. Seen twice: "I unset veyran" -> batch 4 vanished, "accepted 10" was batch 3's count; "sorry im
  fighting UI" -> the re-proposal vanished the same way. The advisor then misdiagnosed it ("ten-card
  batches aren't landing"). Fix: a typed `send()` cancels any countdown (clear the interval, mark that
  entry `continued`), and `go()` bails if its entry is no longer `lastAssistantEntry()`.
- [ ] **Non-Commander lists (cube / Stone Soup 45-card packages):** the same friend builds 45-card
  draft packages. With no commander the builder can't take adds, so the advisor told them to make a
  placeholder deck (Veyran), which turned on BUILD MODE ("move on to the next section", Commander
  section targets) and the color-identity strip (18 card names cut from one answer: `OFFCOLOR ...
  stripped`). Idea: a deck `format` (Commander / Cube package / Freeform) - non-Commander skips the
  identity checks, the 100-card count, build sections and bracket; target size editable (45).
- [ ] **Never silently empty a non-empty deck.** Same session: "Build from scratch" from the welcome
  card wiped the 45 in place ("where are my 45") - the advisor rebuilt it from the chat history.
  d618a7c fixed the welcome paths (they now open a new chat); audit any other path that replaces the
  deck (toolbar Build from scratch, brief, paste) so it opens a new chat or is one Undo away.
- [ ] **Account-system hardening (LOW PRIORITY - only matters if this scales past friends):**
  - Rotate `ADVISOR_SITE_CODE` (it's still the old shared password).
  - Spend guard: an Anthropic Console monthly limit, and/or a per-account daily `/chat` cap (admins exempt).
  - Revocable sessions: the signed cookie is valid 30 days regardless; add a per-account session
    version bumped on password reset so other devices get logged out.
  - Login throttle per username too (today it's per IP, in memory, reset on restart); raise
    `MIN_PASSWORD` 6 -> 8 for new passwords.
  - Self-service change-password (today only `python accounts.py reset`).
- [ ] Nice-to-haves: compact
  `mtg_rules_data/` (7 stale segment dirs from past re-ingests).

---

## 1. Run it

```bash
# from the repo root, main Python env (NOT a venv — deps are in requirements.txt)
python -m uvicorn advisor_app:app --host 127.0.0.1 --port 8000
# open http://localhost:8000
```
- **`.claude/launch.json`** has an `advisor` config (`autoPort: false`, port 8000 — the UI fetches
  relative paths, so the port must be stable for the tunnel).
- **Day-to-day: the supervisor.** `run_advisor.ps1` keeps uvicorn + the Cloudflare tunnel alive:
  every 30 s it probes `GET /healthz` (restarting a dead/hung server, killing whatever holds the
  port) and restarts `cloudflared` if it exits. Logs to `supervisor.log`; the current public URL is
  written to `advisor_url.txt`. Single-instance (named mutex).
  - Run once, detached: `Start-Process powershell -WindowStyle Hidden -ArgumentList "-NoProfile","-ExecutionPolicy","Bypass","-File","run_advisor.ps1"`
  - **Autostart at logon + survive reboots:** `install_autostart.ps1` registers the per-user
    scheduled task **"MTG Advisor"** (restarts on failure; `-Uninstall` removes it). The PC must be
    awake — set sleep to "Never" on AC power for true always-on.
- **Deploying: `deploy.ps1`** (one command; `-Force` to skip the in-flight check, `-Rollback` to
  restore). It refuses while someone's answer is mid-stream (QUERY without ANSWER in the last 5 min
  of `advisor_activity.log`), runs **`smoke_test.py`** (free — no Anthropic calls, ~5 s: syntax,
  imports, login gate, `/card` incl. an ambiguous name, `/card/search`, `/deck/parse` incl. an MDFC,
  UI markers), promotes `advisor_ui.dev.html` → `advisor_ui.html`, restarts the server, checks local
  and `ADVISOR_PUBLIC_URL` health, then snapshots the live files to `.deploy/last_good/`. A failure
  after the restart auto-restores that snapshot. Log: `deploy.log`. Workflow: edit →
  `python dev_server.py` (:8001) → `deploy.ps1`.
- **Restarting after backend edits:** the server does NOT auto-reload. Kill the uvicorn process
  (`Get-NetTCPConnection -LocalPort 8000` → owning pid); the supervisor restarts it within ~30 s.
  Editing `advisor_ui.html` / `advisor_login.html` needs no restart — they're read per request.

### Auth (login page + session cookie)
**Enforced only when accounts are configured** (local use stays open otherwise). Accounts:
`ADVISOR_USER` / `ADVISOR_PASSWORD` and/or `ADVISOR_USERS="alice:pw1,bob:pw2"` in `.env`.
- `GET /login` serves `advisor_login.html`; `POST /login` checks the password (constant-time) and
  sets a signed `advisor_session` cookie (Starlette `SessionMiddleware`, 30 days, HttpOnly, Secure,
  SameSite=Lax). `GET /logout` clears it; `GET /me` returns the user (drives the Sign-out button).
- Unauthed page loads redirect to `/login`; unauthed API calls get `401` JSON, and the UI's `fetch`
  wrapper sends the browser to `/login` (chats are in localStorage, nothing is lost).
- Brute-force brake: 5 failed logins per client IP (`CF-Connecting-IP` behind the tunnel) → 15 min
  lockout, plus a 1 s delay per failure. Logins are recorded in `advisor_activity.log`.
- Signing key: `ADVISOR_SESSION_SECRET` in `.env`, else auto-generated into `.advisor_secret`
  (gitignored) so restarts don't log people out. Delete that file to force everyone to re-login.
- `GET /healthz` is the only unauthenticated route.
- **Self-service accounts** (`accounts.py`, 2026-09-30): `/signup` takes username + password +
  **site code** (`ADVISOR_SITE_CODE`, falling back to `ADVISOR_PASSWORD`), so only people you've
  given the code to can register. Stored in `accounts.json` (gitignored; scrypt-hashed, atomic writes;
  usernames 3–24 chars, case-insensitive unique; `.env` usernames reserved). Wrong site codes count
  toward the same 5-strikes lockout as logins. `require_auth` re-checks the account on every request,
  so removing one signs that person out immediately. The activity log's QUERY lines carry `user=`.
  Admin CLI: `python accounts.py list | remove <user> | reset <user> <new-password>`.
  The shared `.env` login (`ADVISOR_USER`/`ADVISOR_PASSWORD`) still works; remove it from `.env`
  once everyone has their own account (then set `ADVISOR_SITE_CODE` explicitly).
- **Builder mode is the default** (2026-11-13): Brew Bot is a plain deck builder - chat, Build from
  scratch, Memory and the welcome tour are hidden, the deck panel goes full width, and an **Import**
  button takes pasted lists / deck links. `/chat` and `/me/profile/learn` return 403. The advisor is
  unlocked **per account** with `ADVISOR_AI_PASSWORD` via a hidden switch: tap the "Brew Bot" title
  5 times or Shift+click ⚙. Going back to builder needs no password. Wrong passwords count toward
  the login lockout. Stored as `"ai": true` in `user_prefs.json` (an admin can set it there too).
  With no password set, everyone gets the advisor (the old behaviour).

### Public sharing (Cloudflare tunnel)
The supervisor runs `cloudflared.exe` (portable binary, gitignored).
- **Default: quick tunnel** — random `https://<words>.trycloudflare.com`, **new URL every time
  cloudflared restarts** (check `advisor_url.txt`).
- **Stable URL: named tunnel** — put `ADVISOR_TUNNEL_TOKEN=<token>` (and `ADVISOR_PUBLIC_URL=https://…`)
  in `.env`; the supervisor then runs `cloudflared tunnel run --token`. Requires a Cloudflare account
  and a domain on Cloudflare; create the tunnel in the Zero Trust dashboard pointing at
  `http://localhost:8000`. **Live since 2026-09-30 at `https://brewbot.link`** (tunnel "brewbot").
- **Cloudflared Windows service:** Cloudflare's install command (`cloudflared service install <token>`)
  was run on the PC, creating the SYSTEM service **"Cloudflared agent"** (auto-start at boot). When it's
  running, the supervisor leaves the tunnel to it and kills its own connectors (one connector, not two).
  If the service is removed (admin: `cloudflared.exe service uninstall`), the supervisor runs the
  tunnel itself from `ADVISOR_TUNNEL_TOKEN`. Note the *app* still starts at logon (the task), so after
  a reboot brewbot.link returns 502 until someone signs in to Windows.
- After changing the token, restart the task
  (`Stop-ScheduledTask "MTG Advisor"; Start-ScheduledTask "MTG Advisor"`) — on start the supervisor
  kills any cloudflared of the wrong kind (quick vs named) and launches the right one.

### Moving to a server (prepared, not deployed)
Hosting decision (2026-09-30): **run on the user's PC for now**; the app is packaged so a move to a
~$5–7/mo VPS (Hetzner recommended) is quick.
- `Dockerfile` (python:3.12-slim, non-root, ONNX embedder baked in, healthcheck) installs only
  `requirements-advisor.txt` (~350 MB, **no PyTorch**). Verified: the app boots and serves every
  route from a clean venv with just those deps. The image itself hasn't been built (no Docker on the PC).
- `docker-compose.yml` runs the app + `cloudflared` (sharing the app's network namespace so the
  tunnel's `localhost:8000` target works unchanged). RAG DBs, `role_index.json` and the activity log
  are bind-mounted, not baked in. Set `ADVISOR_SESSION_SECRET` in the server `.env`.
- Cutover = copy data + `.env`, `docker compose up -d`, then stop the PC's task (`install_autostart.ps1
  -Uninstall`) — **never run the same tunnel token in two places** (Cloudflare load-balances between them).
- **Embeddings:** all code uses chromadb's `DefaultEmbeddingFunction` (ONNX all-MiniLM-L6-v2).
  Verified identical to the old sentence-transformers vectors (cosine 1.0, identical top-8 hits on
  both collections), so existing DBs didn't need re-ingesting. `chromadb` is pinned to 0.5.3 in the
  slim requirements to match the on-disk DB format.

### `.env` keys
`ANTHROPIC_API_KEY` (required), `ADVISOR_USER` / `ADVISOR_PASSWORD` / `ADVISOR_USERS` (login),
optional `ADVISOR_SESSION_SECRET`, `ADVISOR_TUNNEL_TOKEN`, `ADVISOR_PUBLIC_URL`, plus
`DISCORD_BOT_TOKEN`, `APIFY_TOKEN` used by other components. `.env` is gitignored.

---

## 2. Architecture

```
Browser (advisor_ui.html, single-file vanilla-JS SPA)
  │  localStorage = source of truth for chats + deck objects (per chat)
  │  POST /chat {session_id, message, history, }   ← sends FULL transcript each turn
  ▼
FastAPI (advisor_app.py)
  │  agent_stream(): Claude tool-use loop, SSE to the browser
  ├─ tools from mtg_tools.py (Scryfall, Spellbook, rules RAG, theory RAG)
  ├─ role_index.py  (otag concrete-role lookup)
  ├─ prompt caching + model tiering
  └─ Anthropic API (AsyncAnthropic)
```

**Key design decision: the browser is the source of truth.** Chat history and the deck object live
in `localStorage` (per chat) and are sent to the backend each request. The backend `SESSIONS` dict
is only a fallback. This makes memory survive server restarts (the "forgetting" fix) — the model
always sees exactly what the user sees.

### Endpoints (`advisor_app.py`)
| Route | Purpose |
|---|---|
| `GET /` | Serves `advisor_ui.html` (read per request → HTML edits need no restart). Auth-gated. |
| `POST /chat` | SSE stream. Body `{session_id, message, history}`. Runs `agent_stream`. |
| `POST /reset` | Clears a session id from `SESSIONS`. |
| `GET /card?name=` | **Cached** Scryfall proxy — resolves a card to slim JSON (image, color identity, `game_changer`, concrete `roles`). The canvas uses this so 100-card decks don't trip Scryfall's rate limit. |
| `POST /deck/parse` | Parses a pasted decklist into **structured deck cards** (see [Deck object](#deck-object-schema)). |
| `GET /deck/card?name=` | One card in the deck-card shape (fuzzy name, cached) — the editor's add-card. |
| `GET /card/printings?name=` | Every paper printing of a card (art, set, collector #, year, price, finishes) + `default_id` - the editor's printing picker. Cached. |
| `GET /card/search?q=` | Card-name autocomplete (Scryfall autocomplete, cached, ≥2 chars). |
| `GET /login` `POST /login` `GET /logout` `GET /me` | Login page + session (see Auth). |
| `POST /me/onboarded` | `{"done": true or false}` - marks the welcome card + tour seen for this account (`user_prefs.json`, gitignored); `GET /me` returns `onboarded`. |
| `GET/PUT/DELETE /me/profile` | The player profile (cross-chat memory): view, edit `{text, notes, learn}`, forget. `POST /me/profile/learn` learns from unread saved chats in the background. |
| `GET /healthz` | Unauthenticated liveness probe (supervisor / Docker healthcheck). |

### `agent_stream` (the tool-use loop)
- Streams `status` (tool calls), `identity`, `text`, `warning`, `done`, `error` SSE events.
- Buffers the final answer and **validates color identity** before showing it; regenerates up to
  `MAX_IDENTITY_RETRIES` times, then strips off-color lines as a backstop.
- `MAX_ITERATIONS = 12` tool turns; if exhausted it does a **graceful finish** — one final
  tools-off call that synthesizes an answer from what it gathered (never "stopped after too many
  steps" with nothing).
- Captures `commander_identity` from tool args (authoritative for the color-identity guardrail).

---

## 3. Model config, caching, tiering (cost levers)

- **Model tiering** (`pick_model`): scans the **whole conversation** — if a decklist or deck URL has
  appeared anywhere (or the conversation is long, or a live deck is attached), the session uses **`claude-sonnet-5-5`** (full reasoning; switched from Sonnet 5 on 2026-09-30 - same price, same review 114 s vs 259 s, and it followed the combo/bracket rules better in a side-by-side); otherwise
  **`claude-haiku-4-5`** for deck-free trivia. (Earlier bug: routing on only the latest message made
  long deck chats drop to Haiku and "get stupid" — fixed by scanning the whole convo.)
- **Thinking params**: Sonnet 5.5 uses adaptive thinking + effort, passed via **`extra_body`**
  (`{"thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}`) because the installed SDK
  (`anthropic` 0.75) doesn't type these params. **Haiku 4.5 does NOT support these** → its
  `extra_body` is `{}`. ⚠️ If you bump the SDK or model, re-check this against the `claude-api` skill.
- **Prompt caching**: `_cached_system()` caches system+tools (1h TTL); `_cache_last()` puts a cache
  breakpoint on the last message so the whole conversation prefix (incl. big deck details) reads from
  cache (~0.1×) instead of being re-billed. This is the dominant cost saver — a follow-up dropped
  from ~$0.20–0.70 to ~$0.003.
- **Activity log** (`advisor_activity.log`, gitignored): one line per query with model, token
  in/cache_read/cache_write/out, cost estimate, total time, a per-turn timeline
  (`model 57s/7791 -> 3 tools 2s | ...`) and tools used; plus ERROR / ABORT / TRUNCATED / OFFCOLOR
  lines. `tail -f` it to watch usage.
- **Latency & robustness (2026-09-30):** `MAX_TOKENS = 32000` (thinking counts toward it - at 12k a
  deep review could think itself out of an answer); answers stream (`ADVISOR_STREAM=0` reverts to
  validate-then-show); an SSE heartbeat every 15 s keeps Cloudflare's ~100 s idle timeout from
  killing long reviews; the deck's combo check + Spellbook power read are precomputed into the
  CURRENT DECK block; the prompt asks for batched tool calls. `benchmarks/model_bench.py <models…>`
  replays the same full review on each model and saves the answers (gitignored).

---

### Live deck + session memory
Each `/chat` request carries `deck` (compact editor state) and `memory` (`{text, upTo}`) alongside
`history`. The system is sent as up to three cached blocks, most- to least-stable:
`SYSTEM_PROMPT` (1h) → **SESSION MEMORY** → **CURRENT DECK** (`_cached_system`).
- **CURRENT DECK** (`_deck_context`): commander, target bracket, player role overrides/tags, the
  deterministic decklist (`_deck_to_text`: commander first, then A–Z — stable bytes keep it cached),
  and the full `scryfall_get_decklist_details` output (oracle text, MANA BASE, roles, game changers),
  memoized per deck text in `_DECK_DETAILS_CACHE`. The model reads this instead of calling the tool.
  A deck edit re-caches the block + conversation once (~$0.05 for a 100-card deck), then it's cheap again.
- **`@deck`:** for the decklist tools (`DECKLIST_TOOLS`) the model passes `decklist_text="@deck"` (or
  nothing) and `agent_stream._run` substitutes the exact editor list — no retyping, no dropped cards.
- **Commander identity** for the off-color guardrail comes from the editor's commander when set.
  Off-color cards **already in the deck** are exempt from the guardrail (`_not_in_deck`) — it polices
  new recommendations, and the advisor must be able to say "Beastmaster Ascension is illegal here".
- **Edit notes:** the UI snapshots the deck each time it sends (`chat.deckSent`) and attaches a diff
  to the next user message as `note` ("[Deck edits since your last reply: +X; -Y; Z 1->2; commander
  -> …]"), shown under the bubble and appended server-side to that message's content (persisted, so
  cache-stable).
- **Stale pastes:** with a live deck, earlier pasted lists (≥15 card lines) are collapsed to a
  one-line pointer (`_collapse_pasted_decklist`) so old versions (e.g. a maybeboard paste) can't
  compete. A pasted list is parsed into the deck *before* the chat request goes out.
- **Session memory:** when the verbatim transcript exceeds `MEMORY_TRIGGER_CHARS` (100k chars ≈
  25k tokens), everything before the last `MEMORY_KEEP_RECENT` (6) messages is folded into a
  structured memory by `_condense_memory` (Sonnet 5, effort medium; sections: goals, constraints,
  decisions, **rejected suggestions**, key findings, open threads). The server emits an SSE `memory`
  event; the browser stores it on the chat and sends it back, and `history[:upTo]` is no longer sent
  verbatim (the UI still shows the whole transcript). Condensing only runs when there's ≥ half the
  trigger to fold in, and never blocks the answer if it fails.
- Verified live 2026-09-30: `@deck` substitution, editor identity, edit-note awareness, in-deck
  off-color call-out, memory recall of a rejected card after the verbatim turns were dropped.

## 4. The system prompt (guardrails, in `advisor_app.py` `SYSTEM_PROMPT`)

Built up from real battle-testing. Major sections:
- **USING YOUR TOOLS (judgment, not a pipeline)** — match effort to the ask: full review vs targeted
  question vs follow-up. Don't re-fetch what you already have. Guardrails apply *when relevant*, not
  as mandatory steps.
- **Verify before claiming** — never describe a card from memory; fetch its text. Never invent combos
  (report only what `spellbook_find_combos_in_decklist` returns).
- **COLOR IDENTITY** — recommendations must be in-identity; enforced by tool-level `id<=` scoping +
  the regenerate gate + a `%%IDENTITY:XX%%` marker + frontend flagging.
- **CARD EVALUATION** — judge by a card's PRIMARY ability and the RESOURCE it uses; read scope
  precisely (you-control vs each-player; counterspells = Target Interaction); read the whole card.
- **RECOMMENDATION QUALITY** — real+legal isn't enough: weigh redundancy vs the commander's own
  engine, on-theme ≠ upgrade, stay on the wincon, justify only with cards actually in the list.
- **BRACKET DISCIPLINE** — the rules come from `brackets.py` (Dec 14, 2026 update: Exhibition /
  Battlecruiser / Clash / High-Power / Unlimited). Per-bracket Game Changer caps (B3: 3, no Permanent
  Fast Mana; B4: 6, at most 3 fast mana), turn expectations, and rules (no MLD in B1-B4, no multiple
  extra turns and NO two-card combos at any speed in B1-B3); respect intentional omissions of famous
  staples. `brackets.py` also corrects Scryfall's lagging `game_changer` / ban flags on every response
  (`mtg_tools._PacedTransport`) and feeds the UI its caps and GC list (`__BRACKET_DATA__`). Update it at
  each panel check-in.
- **DEEP CUTS** — surface 1–2 obscure gems (high EDHREC rank) that fit the engine map.
- **FULL DECK REVIEW** — a diagnosis with no fixed sections, built on the DECK ANALYSIS (plan, jobs,
  coverage with the player's job overrides, winning lines, cut leads): how it wins → where it breaks
  (ranked by what fails in games) → swaps tied to those failures. Healthy decks get a short review.
- **Playbook** (`playbooks/unified.md`) appended — distilled deckbuilding lenses from creator content.

---

## 5. Data assets & the role taxonomy

- **Rules RAG** — `mtg_comprehensive_rules` Chroma collection (`mtg_rules_data/`, gitignored). Built
  by `rules_ingestion.py`, which auto-discovers the latest Comprehensive Rules and self-updates
  (monthly Windows scheduled task). Tool: `mtg_rules_search`.
- **Theory RAG** — `mtg_deckbuilding_theory` Chroma collection (`mtg_theory_data/`, gitignored;
  embeddings `all-MiniLM-L6-v2`). Sources: YouTube transcripts (`theory_ingestion.py`, via Apify) +
  **Rebel Lily's Commander Template Academy** articles (`ingest_academy.py`). Tool: `deckbuilding_search`.
  `distill_theory.py` map-reduces the corpus into `playbooks/`.
- **Recommander** — external, free, keyless API (`api.recommander.cards`, docs at
  recommander.cards/api) that ranks cards by fit with a commander + decklist, learned from public
  decklists. Tool: `recommander_suggest` (in `mtg_tools.py`): `@deck` substitution, commander filled
  from the editor, optional focus/avoid weights, shortlist or set-only ranking; results enriched with
  one Scryfall batch (type, MV, game changer, EDHREC rank), banned cards dropped, cached 1 h per query.
  Terms: attribution, personal/non-commercial use (ask them before any commercial use), respect rate limits.
- **Concrete-role index** — `role_index.py` builds `role_index.json` (gitignored) from **Scryfall
  oracle-tags (otags)**: card → concrete roles. Refreshes every 30 days (`--force` to rebuild).
- **Card-role taxonomy (the user's 15 roles).** This is the backbone of the workbench:
  - **Tutor excludes land fetching** (2026-09-30): `otag:tutor` contains all of `otag:tutor-land` (fetch
    lands, Cultivate, Rampant Growth…), which is ramp/fixing, so Tutor = `otag:tutor -otag:tutor-land`
    + land-tagged cards that can fetch *any* card (Dig Up) + **Crop Rotation** (instant-speed utility-land
    interaction). 1,199 -> 586 cards. Saved decks pick up role changes via `POST /deck/roles` on chat load.
  - **Concrete (text-derivable) → otags**: Ramp, Draw, Tutor, Recursion, Target Interaction
    (spot-removal + counterspells), Mass Interaction (board wipes), Protection, Stax
    (`otag:tax` + a curated list — no `otag:stax` exists).
  - **Contextual (whole-deck judgment) → the LLM's Engine Map**: Enabler, Payoff, Force Multiplier,
    Threats, Alternate Wincon/Finisher, Misc Value (residual).
  - **Combo → the Spellbook detector** (structural axis; a card can be a Payoff *and* a combo piece).
  - History: we tried fine-tuning a local classifier (`laya` / ModernBERT) on the user's Archidekt
    tags; it peaked ~73% then overfit, and **otags beat it** on the concrete roles (100% where the
    model was weakest). The fine-tune was abandoned; otags + LLM is the shipped design. Definitions,
    the certified gold set, and this rationale live in the memory note `card-role-taxonomy`.

---

## 6. Frontend (`advisor_ui.html`, single file)

- **Multi-chat sidebar**, persisted in `localStorage` (`STORE_KEY = mtg_advisor_chats_v1`). Each chat:
  `{id, title, sessionId, conversation:[{role,text}], deck, updatedAt}`.
- **Streaming** (`send()`): binds each stream to the **origin chat** so switching tabs mid-stream
  never misfiles the answer; only writes to the DOM when that chat is on screen.
- **Card canvas** has two areas: `deckView` (the editable deck, when there is one) above
  `mentionView` (chat `[[Card Name]]` mentions → `requestCard()` → `/card` proxy; hover preview +
  click lightbox). With no deck, mentions group by concrete role (`ROLE_ORDER`); with a deck, mentions
  not in it collect in one **"Mentioned in chat · not in deck"** group with a **+ Add** button, and
  mentions already in the deck don't duplicate (clicking the chip flashes the deck tile).
- **Tiles** keep the card aspect-ratio (`63/88`) so full cards show (a prior bug cropped them).

---

## 7. Deck object (the workbench foundation)

### Deck object schema
Per chat, in `localStorage`, sent to the backend with each request. Populated by `POST /deck/parse`.
```js
deck = {
  commander: [],          // names, max 2 (partners) — set in the editor; not auto-detected from pastes
  bracket: null,          // 1–5 — set in the editor
  not_found: [...],       // names /deck/parse couldn't resolve
  cards: [{
    name, qty, scryfall_uri, type_line, cmc, mana_cost,
    color_identity: [...],
    image,                // normal-size art
    game_changer: bool,   // WotC game-changers list (Scryfall flag)
    is_land: bool,
    any_qty: bool,        // singleton-exempt (basic land / "any number of cards named")
    can_command: bool,    // legendary creature or "can be your commander"
    roles: [...],         // CONCRETE roles from the otag index
    role: null,           // user/AI role override (any DECK_ROLES name) — set by the editor
    tags: [],             // user tags — set by the editor
  }, ...]
}
```

### How it works today (Phase 1)
- Pasting a decklist in chat calls `looksLikeDeck()` → `loadDeckFromText()` → `POST /deck/parse` →
  sets `deck` → `renderDeck()`. Runs in parallel with the chat review.
- `renderDeck()` shows a **composition header** (card/land counts, color identity, game-changer
  count, role breakdown) and lays cards into role groups (Commander/Ramp/…/Stax/Other/Lands), with
  qty badges and a game-changer highlight. Uses images from `/deck/parse` (no per-card fetch).
- Persisted per chat; re-rendered on chat switch/reload.

### Manual editor (Phase 2)
All client-side against `deck`; every mutation is `pushUndo()` → mutate → `deckChanged()` (persist
via `saveState`, full `renderDeck()`, `regroupMentions()`, sync the chat's identity flagging).
- **Toolbar** (built once per deck, synced each render): add-card search with autocomplete
  (`/card/search`, arrow keys + Enter), commander picker (legal commanders in the deck; partners shown
  as "A + B"), bracket picker (B1–B5), Undo, Copy list (Moxfield-style text, commander first).
- **Stats + warnings:** `n/100` cards, lands, avg MV (nonland), identity, game changers vs the bracket
  cap (`GC_CAP`: B1–2 = 0, B3 = 3); warning chips for count ≠ 100, GC over cap, off-color (vs
  commander identity), not singleton (`anyQty` exempts basics / "any number of cards named"), no or
  illegal commander, unresolved paste names.
- **Groups** follow the full taxonomy (`DECK_ROLES`): `cardGroup(c)` = Commander if in
  `deck.commander`, else the user's `c.role` override, else Lands / first concrete role / Other.
  Sorted by MV then name inside each group.
- **Tiles:** hover −/+/× (hover-capable devices only), qty badge, `#tag` badge, commander outline.
  **Drag** a tile onto any group (empty groups appear as drop zones while dragging) to set its role;
  dropping on its natural group clears the override; dropping on Commander makes it (co-)commander.
- **Card editor modal** (click a tile; the phone-friendly path): quantity stepper, role picker
  ("Auto (X)" + all roles), comma-separated tags, set/unset commander, remove, Scryfall link.
- **Undo:** 40-deep per-chat stack (reset on chat switch); toolbar button, Ctrl+Z (outside inputs),
  and the toast after add/remove. A pasted decklist replacing the cards is also undoable.
- **Old decks** (saved before `can_command`/`any_qty` existed) fall back to type-line checks.
- The AI still doesn't *see* manual edits — it reads chat history only. Sending `deck` to `/chat`
  is the first step of Phase 3.

---

## 8. Deck Workbench roadmap

The agentic deckbuilder, built in shippable phases (user-approved scope):

- **Phase 1 — deck object + populate + render** ✅ *done.* (`POST /deck/parse`, `deck` state,
  `renderDeck`.)
- **Phase 2 — full manual editor** ✅ *done (2026-09-30).* See [Manual editor](#manual-editor-phase-2).
  Possible follow-ups: auto-detect the commander from a pasted list's commander section, a mana-curve
  chart, maybeboard/sideboard.
- **Phase 3 — AI edits via accept/reject.** *Step 1 done (2026-09-30): the AI reads the live deck.* The AI proposes discrete cuts/adds (a structured
  mechanism — a dedicated tool the model calls, or a new SSE event type carrying proposed changes);
  the UI renders each as an **accept/reject** card; accepting mutates the `deck` object. **The deck
  stays the user's — nothing changes without their click.** The AI should read the current `deck`
  object as authoritative state (send it in the request alongside `history`).
- **Phase 4 — intake wizard.** A guided Q&A (in-app) that pins down the deck's goal / gameplan /
  bracket / constraints, then feeds that as focused context so every suggestion is anchored.

**Design guidance for phases 3–4:** send the `deck` object to `/chat` (like `history`) so the AI
reasons over structured state, not re-parsed text. Keep changes proposal-based (accept/reject) — the
user was explicit about staying in control. The contextual roles (Engine Map) are the AI's job; the
concrete roles come free from the otag index.

---

## 9. Dev & test notes / gotchas

- **UI dev loop:** `python dev_server.py` runs a second instance on **:8001** with login off, serving
  `advisor_ui.dev.html` (gitignored) if it exists. Build there, then promote by copying it over
  `advisor_ui.html` (no restart needed for HTML; backend changes need the live server restarted).
- **Testing auth-gated features:** use `fastapi.testclient.TestClient(app, base_url="https://testserver")`
  (https so the Secure cookie sticks) with a throwaway `ADVISOR_USERS` account set in the env before
  importing `advisor_app`.
- **Restart the server** after backend edits (no auto-reload — kill it, the supervisor restarts it).
  Refresh the browser for HTML edits.
- **Windows console encoding**: scripts reconfigure stdout to UTF-8 (`errors="replace"`) — cp1252
  crashes on card glyphs/emoji.
- **Scraping the Academy**: `commandertemplate.com` is a Cloudflare-protected Next.js SPA — plain
  fetches 403 / return an empty shell. Content was captured via the in-app browser and embedded in
  `ingest_academy.py`.
- **Disk**: keep an eye on the `D:` drive; a local ML venv (the abandoned laya fine-tune) was removed
  to reclaim ~6 GB.
- **Conventions**: work on `main`, keep `feat/deckbuilding-advisor` synced to it; end commit messages
  with the Claude Code co-author line.

---

## 10. File map

| File | Role |
|---|---|
| `advisor_app.py` | FastAPI advisor: routes, `agent_stream`, system prompt, caching, tiering, `/deck/parse`, `/card`. |
| `advisor_ui.html` | Single-file SPA: chat, sidebar, canvas, deck object + render. |
| `advisor_login.html` | Sign-in page (served by `GET /login`). |
| `dev_server.py` | Dev instance on :8001 (login off, serves `advisor_ui.dev.html`). |
| `deploy.ps1` / `smoke_test.py` | One-command deploy with pre-flight smoke test + auto-rollback. |
| `Dockerfile` / `docker-compose.yml` / `requirements-advisor.txt` | Server packaging (see "Moving to a server"). |
| `run_advisor.ps1` / `install_autostart.ps1` | Supervisor that keeps server + tunnel alive / registers it as a logon task. |
| `mtg_tools.py` | Shared tool layer (Scryfall, Spellbook, rules/theory RAG, decklist details) + `TOOLS`/`TOOL_FUNCTIONS`. Used by advisor, Discord bot, MCP server. |
| `role_index.py` | Builds/serves the otag concrete-role index (`role_index.json`). |
| `rules_ingestion.py` | Auto-updating Comprehensive Rules → rules RAG. |
| `theory_ingestion.py` / `theory_sources.py` | YouTube theory transcripts → theory RAG. |
| `ingest_academy.py` | Rebel Lily Academy articles → theory RAG. |
| `distill_theory.py` | Map-reduce the theory corpus into `playbooks/`. |
| `mtg_mcp.py` / `discord_bot.py` | The MCP server and Discord judge-bot (same tool layer). |
