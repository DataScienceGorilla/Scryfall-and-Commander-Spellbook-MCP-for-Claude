# Fixes from the live Dina, Essence Brewer test (2026-11-14)

Found while watching the advisor logs during a from-scratch Dina build (1 -> 114 cards, sid af6895f7).

## 1. Player profile is truncated mid-word (data loss - do first)
- `user_profiles/atlasandromeda.json` text is exactly 6000 chars and ends mid-sentence. The learner is told to stay
  under `PROFILE_MAX_CHARS` (5000) but overshoots, and `advisor_app.py:2840` hard-cuts at 6000.
- Each relearn rewrites from the cut text, so the tail shrinks every time: the "Likes" section is now gone.
- Fix: if the learner's output is over the cap, ask it to compress again (or keep the old text) instead of slicing.
  Try to recover the lost tail from an older copy/backup.
- By 22:52 the profile ended mid "Deckbuilding habits"; everything from "Playtests (goldfishes)" on was gone.
  Saved: scratchpad atlasandromeda-profile-2243.json and atlasandromeda-profile-lost-tail.md (22:03 tail).
- The learner also reads the UI's automatic "Decided on those - accepted X, rejected Y" messages as player habit
  ("sometimes reports decisions in bulk"). Skip those auto messages when learning.

## 2. Deck analysis re-plans on almost every turn while a deck is being built
- 7 plan calls in ~45 min (~$0.52, 21-38s wait each) as the list grew 1 -> 14 -> 18 -> 25 -> 39 -> 59 -> 114.
  Jaccard >= 0.8 reuse never hits when cards are only being added.
- Fix: skip the analysis below ~40 cards (counts only), and reuse a plan when the old list is mostly contained in
  the new one (containment, not Jaccard).

## 3. Plan with an empty list suggested an off-colour finish
- With only Dina, the plan's win was "fling", and the advisor proposed Fling (red) - caught by the colour check.
- Fix: pass the commanders' colour identity to the plan prompt and require the win route to stay inside it.
  (Also covered by #2: no plan for near-empty lists.)

## 4. False "rarely gets what it needs" / "no job" cut leads
Seen on the 114-card list; two of the advisor's ten proposed cuts cited them (Aetherflux Reservoir "~28%",
Monoist Sentry "no job").
- Basic lands don't count toward land needs (Utopia Sprawl: "fixing/land 4 in list ~35%" - it needs a Forest).
- A `creature_tokens/creature` need is only met by token makers (Germination Practicum 3%, Forgotten Ancient,
  Gyre Sage 28%) - it should count creature cards too (same for artifact tokens -> artifacts).
- Mistagged needs (Aetherflux "cast_payoff 3 in list" - it just needs spells cast). Consider: a need with very
  few suppliers flags the need as suspect rather than the card as starved, or validate needs against the text.
- The plan dropped the fodder job, so a 1-mana 4-power body (Monoist Sentry) showed "no job". For sacrifice
  decks, always keep a cheap-fodder job (power per mana).
- "Lifegain drain loop 57%" is the general plan, not a combo - lines made only of broad jobs shouldn't read as
  combo odds.

## 5. Colour check sometimes takes ~50s
- `_check_off_color` -> `_batch_resolve` usually takes ~1s but took 51-53s on some answers (pre-existing code).
  Likely misspelled/unknown names falling back to slow one-by-one lookups. Add a timeout / find the slow path.

## 6. Show the plan's jobs in the deck panel
- The analysis computes deck-specific jobs per card (death payoffs, sac outlets, fling/drain, fodder, counters,
  big threats) but they only go into the advisor's prompt; the panel shows just the 8 concrete otag roles.
- Add a "Plan" section: each job with count vs target and THIN/OVER, per-card chips for the jobs a card fills,
  click a job to filter the list (competitors when cutting).

## 7. Deciding an old batch of swaps skips the newer batch, and the advisor re-proposes it
- 22:43:00 batch 2 (9 cuts) arrived; 22:43:02 the player's decisions on batch 1 sent "Decided on those -
  accepted 5, rejected 5". That new turn marked all of batch 2 "skipped", and the advisor re-proposed the
  identical 9 cuts (extra ~$0.085, 18s).
- Fix: when sending a decision on an older batch, leave newer pending batches pending (or tell the advisor
  they're still open so it doesn't repeat them).

## 8. Commander synergies aren't called out, so the advisor proposed cutting one
- Advisor proposed cutting Terrasymbiosis as "a 3-mana do-nothing that needs another card to work". The other card
  is Dina: her ability puts X +1/+1 counters, so Terrasymbiosis draws X (sac a 7-power creature -> draw 7) every
  turn. Player rejected it.
- Fix: when a card's need is met by the commander (or its scaling comes from the commander), mark it as a
  COMMANDER SYNERGY in the analysis, rank it with the load-bearing cards and keep it out of the cut leads.

## 9. Advisor doesn't know the app's own goldfish report exists
- Asked "when can I expect to deal my first 40 damage via goldfishing?", the advisor said "I can't run a real
  goldfish" and told the player to hand-log 20 games. The deck panel already has a Goldfish report (thousands of
  seeded games, no AI) and a Goldfish button for the Archidekt playtester.
- Fix: tell the advisor about the Goldfish report (and ideally pass its numbers into context or give it a tool).
  Note the report has NO win turn - it models mana and the commander only ("read it for the mana, not the win"),
  so the advisor can quote mana-by-turn / commander-turn, not a kill turn.
- Bigger follow-up: a win-turn estimate. The sim already knows mana per turn; deck_insight already knows each
  winning line's pieces and mana. Combining them (line assembled AND castable by turn N, per simulated game) would
  give "line X online by turn N in Y% of games" without modelling damage card by card. (The hand-modelled answer itself was sound:
  Jarad + Wall of Blood needs 41+ life, Dina 7 counters -> Jarad for 14, typical kill turn 6-7.)

## 10. Proposal cards: a 4th button, "Reconsider"
- Today a proposal has Accept / Reject / Maybe plus an optional "Why?" note (advisor_ui.html ~3255-3293); the
  note only rides back with the decision.
- Add "Reconsider": sends the player's note as a second opinion and asks the advisor to re-evaluate that one
  proposal against it (e.g. "Terrasymbiosis draws X off Dina's counters"), then either withdraw the cut, keep
  it with a better argument, or offer a different cut for the same slot. The proposal stays pending until then.
- It should re-check against the deck analysis (jobs, line pieces, commander synergies) and the card text, not
  just restate the original reason.

## 11. "Maybe" on a cut moves the card to the Maybe board
- On a cut-only proposal, Maybe calls setMaybe() (advisor_ui.html ~3267, 3404), which puts the cut card on the
  deck's Maybe board. For a cut it should mean "not sure about cutting this": the card stays in the deck, nothing
  goes on the Maybe board, and the advisor is just told the cut is undecided (so it can weigh it later or offer
  an alternative). Maybe on an add keeps today's behaviour.

## Smaller notes
- Recommender's early top picks leaned lifegain/drain (Dina, Soul Steeper, Vito, Wall of Blood) before the shell
  existed; fine once cards were added.

## Done tonight (backend agent)
Nothing deployed, committed or restarted; `user_profiles/` untouched.

**#1 Profile truncation** (`advisor_app.py`: `PROFILE_PROMPT` ~2711, `_AUTO_DECISION_RE` + `_learn_excerpt` ~2823-2860,
`_learn_profile` / `PROFILE_COMPRESS` / `_learner_call` ~2866-2925)
- The `text[:PROFILE_MAX_CHARS + 1000]` slice is gone. If the learner returns more than 5000 chars it gets one
  follow-up turn ("that profile is N chars, rewrite under 4600, keep every section, nothing cut off"). Still over ->
  the previous text is kept whole, logged as `PROFILE user=... KEPT previous text - learner stayed over the cap`.
  The learned marker still advances in that case so an over-cap learner doesn't re-run (and re-bill) on every message;
  the cost is that one excerpt's lessons are skipped.
- The learner prompt now states the existing profile's size and calls 5000 a HARD LIMIT (aim ~4500). The existing
  profile is passed to it whole (it never was sliced; the player's own messages are still clipped at 3000 chars).
- The page's automatic "Decided on those - accepted X, rejected Y." / "Done deciding - ... keep going." messages
  are replaced in the learner transcript by `[auto: the app sent this ... not typed by the player]` (matched by
  exact regex; any note riding on it is kept), and the prompt says such lines say nothing about the player.
- Recovery: proposed merged text in `lab_reports/profile-restore-atlasandromeda.md` (4830 chars, from the 22:56
  live file + 22:43 copy + 22:03 tail; drops the "reports decisions in bulk" artifact). NOT applied - apply after
  this fix is deployed. The sections after "Likes" (Dislikes, Constraints, Advice style, Decks) were likely lost weeks
  ago (learner input has been ~6000 chars since October) and have no surviving copy.

**#5 Colour check ~50s** (`advisor_app.py`: `_check_off_color` ~1203, `COLOR_CHECK_TIMEOUT` / `_scryfall_blocked_for` /
`_resolve_for_check` ~1218-1255, `_batch_resolve` ~3866)
- Cause (advisor_server.out.log): every slow check coincides with `Scryfall 429 - pausing Scryfall calls 50-55s`.
  mtg_tools' paced transport makes ALL Scryfall traffic wait out the Retry-After, and the check waited with it.
  A failed `/cards/collection` batch also sent every name down the one-by-one fuzzy chain (up to 7 calls each),
  a burst that can trigger the next lockout.
- Now: the check waits at most 8s (the lookup keeps running in the background, shielded, to warm the cache);
  if Scryfall is locked out for longer than that it doesn't wait at all. Unresolved names just aren't checked,
  logged as `color check: ... name(s) unchecked`. `_batch_resolve` no longer fuzzes names from a failed collection
  call (they stay uncached and are retried next time); only names a successful batch didn't find go to fuzzy.
  Misses were already negative-cached.
- Left: other Scryfall users (`/cards`, deck parse) still wait out a lockout. Possible root cause to check: Scryfall
  is believed to allow only ~2 req/s on /cards/search, /named, /collection (couldn't confirm - their docs page
  returned 403) vs our global 7.5/s pacing in `mtg_tools._SCRYFALL_PACE`. If so, per-endpoint pacing there
  would prevent the 429s. Not changed (shared module).

**#9 Goldfish report** (`prompt_v2.py`: `GOLDFISH` section, added to PART 3 after situation.md)
- v2 prompt now describes the report (4,000 seeded games, 10 turns, the tiles and charts, before -> after with
  pending suggestions), what it does NOT model (draw, reducers, rituals/Treasure, extra lands, combat - no kill
  turn), that the advisor can't see its numbers, and to point players to it / the Archidekt "Goldfish" button,
  and for kill-turn questions give a labeled estimate from mana timing + the deck's lines instead of "I can't
  goldfish". The client doesn't send goldfish numbers (computed in the browser), so no context plumbing.
  v1 prompt not changed (v2 is the default).

**Tests**: new `BackendFixesDina` class in `tests/test_regression.py` (9 tests, stubbed learner / resolver, no
network or AI): compress retry, keep-previous when still over, existing profile passed whole, auto-message
annotation, check time-bound, unresolved names unchecked, lockout skip, failed batch -> no fuzzy storm, v2 goldfish
section. Full suite: 27 tests OK (at the time of running).
**smoke_test.py**: everything passed except `learn off` - PRE-EXISTING, not from these changes: since
b64b5f1 (builder mode by default) the smoke account is in builder mode, so `POST /me/profile/learn` returns 403
(`require_ai`) instead of the expected 409. With the real .env AI password set, deploy.ps1 will abort on it until
smoke_test unlocks the advisor first (`/me/builder` with `{"on": false, "password": <AI password>}`) or accepts 403.
Left for the owner of smoke_test.py (another agent was editing it tonight).

## Done tonight (UI agent)
All UI work is in `advisor_ui.dev.html` (it was older than `advisor_ui.html`, so it was re-copied from it first);
`advisor_ui.html` is untouched - deploy.ps1 promotes the dev file. Nothing deployed, nothing committed.

**#11 Maybe on a cut** - on a cut-only proposal Maybe now sets status `unsure`: the card stays in the deck, nothing
goes on the Maybe board (deck.maybe unchanged, so the deck block's MAYBE BOARD line doesn't list it), the card shows
"? Undecided - kept in deck", Undo works (canUndoDecision/revertDecision know `unsure`). Maybe on an add or a swap
is unchanged. The decision message names it: "...not sure about cutting X (kept in the deck for now - the cut is
undecided, weigh it again later or offer another cut for that slot)". The history summary (`_decisions_summary`)
prints unknown statuses as "undecided", so the advisor sees "cut X -> undecided" there.

**#10 Reconsider** - 4th button on pending proposals. Needs the "Why?" note (empty -> toast + focus the note). Sends
an automatic message that carries the whole instruction (no backend prompt change): re-evaluate just this proposal
against my note, the card text and the deck analysis (jobs/thinness, winning-line pieces, commander synergy), don't
restate the first reason, then withdraw it / defend it with a better argument / propose a different cut (or swap,
or card) for the same slot as a new proposal that replaces this one - plus the list of other proposals still open.
The card shows "↻ Reconsidering - waiting for the advisor…" (no buttons; excluded from Accept all). On the reply: if
it contains any proposal, the old one becomes `superseded` ("⇄ Replaced by the advisor's new proposal"); otherwise
it's back to pending with "The advisor answered your second opinion above - decide again". A reload mid-answer
gives the buttons back.

**#7 Race** - root cause: the 4 s "continuing in…" countdown wasn't cancelled when the player sent their own
message; it waited out the stream, then fired "Decided on those" and send() skipped the newer batch. Fixes:
- A player-typed send cancels any running countdown and marks fully-decided batches as handed back (their
  decisions already travel in the history).
- App decision/Reconsider messages are sent with `send(true, {keepOpen: true})`: other undecided batches are
  flagged `keepOpen` and stay pending across the reply (tray shows the newest open batch, older open ones keep
  live buttons in the chat; settleStale leaves them alone). The message ends with "Still open - I haven't decided
  these yet, so don't propose them again or treat them as skipped: cut X; swap A → B." A decision on an older batch
  says "Done deciding on your earlier batch - ..." and its countdown sits under that batch, not in the tray.
- A typed message still moves on as before: every open batch's undecided items become skipped.

**#6 Plan in the deck panel** - new route `POST /deck/insight` in advisor_app.py (next to /deck/roles; body
`{"deck": <same shape /chat gets>}`): returns the cached `_INSIGHT` analysis for the list (same key as
`_insight_lines`), else the latest one for the same commanders whose cards overlap >= 80% (`"stale": true`), else
`{"ready": false, "computing": bool}`. Never computes, no model call. UI: a collapsible "Plan" section after the
Goldfish report (same style): plan name/win, commander role, engine/win turn; each job with a count/target bar and
THIN/OVER (same 0.6x / 1.5x rule as context_lines; ★ = the command zone does it too); winning lines with odds.
Clicking a job highlights its cards and dims the rest (click again to clear). Per-card jobs: chips in the card
editor next to the role tags ("death payoff", "piece of: <line>", "no plan job"; also "commander synergy" if the
analysis grows a `cmd_synergy`/`commander_synergy` card field for #8), and "Plan jobs: ..." in the tile hover title.
Not ready -> a one-line note; it refetches after each advisor reply while not ready/stale. Note: _INSIGHT is in
memory, so after a server restart the panel shows "not ready" until the next chat turn on that deck.

**How to try**: `python dev_server.py` (port 8001, login off). The dev account is in builder mode, so to exercise
the proposal flow without paid calls I set `BUILDER = false` in the console, stubbed `window.fetch` for `/chat` with
a fake SSE stream, and pushed fake proposal entries into `conversation`. Verified: cut-Maybe (deck/maybe board/undo),
swap-Maybe, decision message text, the race (typed message mid-countdown -> newer batch stays pending, no extra
"Decided" message), Reconsider (empty note blocked; superseded on re-proposal; back to pending on a plain answer),
earlier-batch decision with "Still open" list, typed message skipping kept-open items, the Plan panel (not-ready
text from the real endpoint; full rendering + job filter + editor chips with a stubbed analysis).

**Smoke** (`smoke_test.py --ui advisor_ui.dev.html`): added markers `reconsiderProposal`, `stillOpenNote`,
`planPanel` and a `/deck/insight -> ready false` check - all pass. Only failure is the pre-existing `learn off`
(builder-mode 403, see above).

**Not done / notes**
- The Plan panel doesn't yet show "competitors when cutting" (the `competes_with` field is there to use).
- Proposed `_decisions_summary` marks (backend, not changed by me) so the history reads exactly right:
  `"unsure": "UNDECIDED CUT - they're not sure about cutting it; it stays in the deck. Weigh it again later or offer
  another cut for that slot"`, `"superseded": "REPLACED - they asked you to reconsider and your re-proposal
  replaced it"`, and pending items of an open batch as `"still open - they haven't decided it yet; don't re-propose
  it"` (today they print as "undecided").
- Profile learner: the new automatic messages ("Reconsider your proposal to ...", "Done deciding on your earlier
  batch ...") are flagged `auto: true` on the user entry like the others; the Reconsider one does carry a real
  player opinion (the quoted note), which is worth learning from.

## Done tonight (analysis agent)
Files: `deck_insight.py`, `card_facts.py`, `tests/test_regression.py` (new `DeckInsightFixes` class), and a
3-line change in `advisor_app._insight_lines`. Nothing deployed, committed or restarted.

**#2 Re-planning while a deck is built**
- `analyze()` returns a "not computed yet" result (no fact or plan call, $0) when the list has fewer than
  `MIN_CARDS` = 40 cards besides the commander. The block says so and tells the advisor not to propose cuts. The
  result keeps the full analysis shape, so the deck panel's `/deck/insight` shows "No plan yet".
- `_find_plan` -> `_reuse_ok`: Jaccard >= 0.8 reuse kept (edits). New containment reuse: the analysed list is
  >= 80% contained in the new one (nonbasic), unless the list grew > 1.5x (nonbasic) since the plan, or went from
  < 80 cards to >= 90 (new plans store `n_cards`; old plans without it skip that check).
- Every analysis logs why (`plan_note`: "new plan (list grew 41 -> 77 nonbasic cards since the plan)", "plan
  reused from <made>: analysed list 100% contained..."); `_insight_lines` puts it in the INSIGHT activity-log line.
- The 1 -> 14 -> 18 -> 25 -> 39 -> 59 -> 114 build would now cost 2 plan calls (59, then 114), not 7.
- `_insight_lines` now passes one card per copy (`qty`). Before, 12 Forests counted as 1, so land needs and
  the odds were computed from too few cards.

**#3 Colour identity in the plan**: the plan prompt has `COLOR IDENTITY: BG (black, green only)` and must keep the
plan, win route, jobs and lines inside it. Verified on a fresh Dina plan: no fling, the finish is Jarad / lifegain drain.

**#4 False cut leads**
- Land-scope mana needs (fixing / ramp_land / rock / dork with scope land) are met by the lands themselves, basics
  included, and by the named basic type when the text names one ("Enchant Forest" -> Forests only). Utopia
  Sprawl: "fixing/land (4 in list) ~35%" -> counted from the Forests (~74% with 12 Forests in the replay).
- `creature_tokens` needs are met by any creature card, `artifact_tokens` by artifacts / Treasure makers.
  Germination Practicum 3% -> 100%, Forgotten Ancient / Gyre Sage 28% -> 100%.
- Mistagged needs: a payoff-type need (cast/etb/attack/landfall/lifegain/death/token/graveyard payoff) with <= 4
  suppliers, or a need for the card's own tag with <= 2 suppliers, shows as "need unclear, judge from the text".
  It doesn't lower p_works. Aetherflux "cast_payoff 3 in list ~28%" -> "need unclear", out of the cut leads.
  `card_facts` prompt (VERSION 2): needs name the enabler, never a payoff; no land, creature or spell needs.
  This applies only to newly judged cards; the cache was not re-judged.
- Lines made only of broad jobs (no named card, every job > 4 members) are `kind: "plan"`, odds None.
  The block shows them as "Plan lines ... NOT combos and no combo odds". "Lifegain drain loop 57%" is no
  longer listed as a winning line.
- Cheap-fodder job: when the deck has >= 2 creature sac outlets (commander included) and the plan named no
  fodder job, compute() adds `cheap_fodder` (fodder / creature-token makers + creatures of MV <= 3 with power >=
  MV+2). If the plan has its own fodder job, those cheap bodies join it. Monoist Sentry "no job" ->
  cheap_fodder; Kalakscion too. The plan prompt also asks for the fodder job.

**#8 Commander synergies**: a card is a COMMANDER SYNERGY when a need is met by what the commander's facts say it
does (not merely by being a creature or type), or when the plan's new `commander_synergies` list names it. The
prompt now asks for the few cards that get their value FROM the commander, not ones that only feed it. They are
flagged in their row, get a weight bonus, are always listed under LOAD-BEARING, and get their own "COMMANDER
SYNERGIES - never cut these as 'needs another card'" line. They are never cut leads. Dina replay: Terrasymbiosis
("needs counters_payoff/creature - Dina, Essence Brewer supplies it"), Ageless Entity, Vito, Sanguine Bond,
Part in Friendship, Puca's Covenant, Witch of the Moors.

**Dina LIGHTEST, before -> after** (cached 22:35 plan, replayed at $0; replay pads the list to 99 with Forest/Swamp)
- Before: Monoist Sentry (no job) | Germination Practicum (creature_tokens 3 in list ~3%) | Lord of Extinction
  (self_mill ~19%) | Aetherflux Reservoir (cast_payoff 3 in list ~28%) | Forgotten Ancient (~28%) | Gyre Sage
  (~28%) | Utopia Sprawl (fixing/land 4 in list ~35%) | Ghalta, Primal Hunger | Bygone Colossus | Ghalta the
  Unstoppable
- After: Lord of Extinction (self_mill ~19%) | Ghalta, Primal Hunger | Bygone Colossus | Ghalta the Unstoppable |
  Web of Life and Destiny | Avacyn | Earth's Mightiest Heroes | Phyrexian Devourer | Germination Practicum |
  Forgotten Ancient. The last two are now leads only as "all jobs over target" (counter_sources 21/8), not as starved.
- On a fresh plan with the new prompt, the leads start with Budding Insurgent / Guerrilla Gorilla / Steelbane
  Hydra (sorcery-speed artifact/enchantment removal the plan's removal job doesn't count), then Lord of Extinction.

**Tests**: `DeckInsightFixes` (5 tests, stub facts, model stubbed to fail if called): small-list skip, reuse rules,
containment reuse + identity in the prompt + basics counted per copy, basics / creatures / mistagged needs, plan
lines + fodder job + commander synergy kept out of the cut leads. Full `tests/test_regression.py`: 32 tests OK.
`smoke_test.py`: `/deck/insight` passes. It fails on `function reconsiderProposal(` / `stillOpenNote(` /
`planPanel(` (UI work other agents haven't promoted to advisor_ui.html yet) and the pre-existing `learn off`.
None of these involve the analysis.

**Money**: $0.115, for two fresh Dina plan calls with the new prompt ($0.060 + $0.055). They were cached in the
scratchpad, not lab_cache. Replays and tests were $0.

**Open issues**
- The 40-card threshold counts all cards including basics; a list that adds its lands last stays unanalysed
  until it reaches 40.
- Lord of Extinction still reads "self_mill ~19%". In four-player games all graveyards fill on their own, so
  this need is probably a mistag. It wasn't widened into the "unclear" rule.
- Lifegain needs met by the commander count as a synergy (Vito, Sanguine Bond...). That is right for Dina, but
  it could over-protect cards with a commander that gains a little life once.
- Existing card-fact needs were not re-judged; the mistag rule covers them in code. A cheap targeted re-judge of
  the ~30 cached entries with payoff/creature_tokens/land needs would clean the cache.
- The deck panel (advisor_ui) shows plan lines with "-" odds. It doesn't separate them from combos or show
  commander synergies yet.
