# Advisor prompt audit (2026-12-10)

An audit of the assembled v2 system prompt (`prompt_v2.build(SYSTEM_PROMPT)`, the default variant): what each
rule is, and where it should live. Nothing has been changed yet. This is the plan the rework would follow, and
it pairs with the stumble list being collected as the test set.

## The numbers

- The v2 system prompt is **14,314 words** (about 19-20K tokens) before the per-turn blocks (CURRENT DECK,
  DECK ANALYSIS, SITUATION, PLAYER PROFILE, SESSION MEMORY), which add more.
- Largest sections (words):

| Section | Words | Applies |
|---|---|---|
| Unified playbook (HOW TO THINK) | 1,847 | every turn, same text for every deck |
| RULES INTERACTIONS | 1,569 | a handful of its 25 gotchas fire for any one deck |
| CARD EVALUATION | 1,235 | every turn |
| PROPOSING CHANGES (incl. BUILD MODE) | 1,200 | build mode is ~2/3 of it, and only fires in build mode |
| BRACKET DISCIPLINE (incl. combo placement) | 1,108 | combo half only matters when the deck has combos |
| USING YOUR TOOLS | 910 | every turn |
| FULL DECK REVIEW | 784 | full reviews only |
| STANCE | 768 | every turn |
| DECKBUILDING FRAMEWORK | 664 | every turn |
| LIVE DECK + SESSION MEMORY | 567 | every turn |
| HOW TO USE YOUR TOOLS | 545 | every turn |

**Rough split after sorting:** about 1,200 words become code checks, about 6,500 become situational modules or
lens cards loaded only when they apply, and about 5,500 stay as the core prompt (about 4,000 once duplicates
are merged). A typical turn would carry roughly 4,000 core words plus 1,000-2,500 words chosen for the deck
and the kind of request, instead of 14,300 every time.

## Problems found

### 1. The same rule is written in many places

| Rule | Where it appears | Count |
|---|---|---|
| Fetch a card's real text before naming it as an add; never from memory | CARD EVALUATION (VERIFY EVERY CARD), COLOR IDENTITY (source from tools), USING YOUR TOOLS (guardrails), TOOL ECONOMY, HOW TO USE YOUR TOOLS (closing paragraph) | 5 |
| When the Template panel and the real coverage disagree, trust the coverage | DECKBUILDING FRAMEWORK, SYSTEMS & OVERLAP, READING THE SITUATION | 3 |
| Start from the commander's role / how central the commander is | STANCE, SYSTEMS & OVERLAP, USING YOUR TOOLS ("derive from the actual card text") | 3 (and deck_insight already computes it) |
| Cutting order (protect finishers, then curve, then interaction, then utility, never lands) | DECKBUILDING FRAMEWORK, FULL DECK REVIEW, the `cutting` stage hint | 3 |
| ~38 land floor, don't cut lands | DECKBUILDING FRAMEWORK, CARD EVALUATION (land count), CARD EVALUATION (cutting lands) | 3 |
| Wrap card names in `[[ ]]` | CARD CANVAS, NON-NEGOTIABLE FORMATTING #1 | 2 |
| `%%IDENTITY%%` marker | COLOR IDENTITY, NON-NEGOTIABLE FORMATTING #2 | 2 |

Repeating a rule is how earlier fixes made a rule stick when the prompt grew, but every copy takes attention from
everything else. One copy, in the right place, plus a code check where possible, is the target.

### 2. Rules that disagree with each other

- **How to verify a card:** HOW TO USE YOUR TOOLS ends with "Always VERIFY card text with scryfall_get_card",
  while CARD EVALUATION and TOOL ECONOMY say to batch a shortlist through one
  `scryfall_get_decklist_details` call and not make many `scryfall_get_card` calls.
- **Using the theory corpus:** HOW TO USE YOUR TOOLS says to reach for `deckbuilding_search` "whenever a
  concrete creator take, example, or number would make the advice better". TOOL ECONOMY says "At most one
  deckbuilding_search call". In practice the cap wins, so the 1,432 videos of worked examples are mostly
  unused. This is the main reason the advisor has the knowledge but doesn't use it.
- **Playbook position:** HOW TO USE YOUR TOOLS says "the playbook below", but in v2 the playbook comes
  *before* that section (an artifact of the v1 ordering).
- **Bracket turn numbers:** BRACKET DISCIPLINE uses ~turn 8+ / 6+ / 4+ for B2 / B3 / B4. The BDD guide uses
  9+ / 7+ / 5+. Not a contradiction inside the prompt yet, but it will be once BDD lens cards come in. Needs one
  answer, with the source named.
- **The `%%IDENTITY%%` marker** is mandatory in two places, but the identity check now reads
  `commander_identity` from tool arguments and only falls back to the marker (`advisor_app.py` ~line 1203). It's
  a "non-negotiable" rule doing backup duty.

### 3. Always-on text that only matters sometimes

- **25 rules gotchas** (copy effects on legends, enter-attacking tokens, tokens aren't cards, doubling only
  helps cumulative effects, layer 7, double strike, descend, discover, mutate, meld, colorless commanders...).
  Each one fixed a real misread, but most decks trigger two or three of them. The deck's card facts already
  show which mechanics are present.
- **Build mode** (~800 words) is sent on review turns; **full deck review** (~780 words) and **deep cuts** are
  sent in build mode and on quick questions. The SITUATION block already knows the stage.
- **Companions** and **Rulebreaker commanders** are sent for every deck; they matter only when the CURRENT DECK
  block names one.
- **Combo bracket placement** (~550 words) is sent for every deck; it matters when the combo check found combos.
- **The playbook** is the same 1,847 words for every deck, and it is general advice: the worked examples, where
  the expertise is, were mostly lost in summarizing.

## Where each rule goes

### A. Becomes code (a check or a precomputed fact)

The color-identity gate and the deck analysis show this works: those mistakes stopped once code owned them.

| Rule now in prose | Code instead |
|---|---|
| Verify every recommended card this turn | After drafting, extract every `[[card]]` not in the deck; if its text wasn't fetched this turn, fetch it server-side and hand it to the review pass (below). |
| Never assert timing, type, cost or P/T the text doesn't support (Trash for Treasure "instant-speed(ish)") | The review pass checks claims about recommended cards against their fetched facts. |
| Justify only with cards actually in the list ("the deck already runs X") | Check every card the draft says the deck runs against the decklist. |
| Count Game Changers against the bracket cap | Precompute "Game Changer room: N" in the CURRENT DECK block; reject a `propose_changes` batch that goes over it unless the brief says to move up. |
| Near-miss combo adds that complete a two-card infinite illegal for the bracket | Check in `propose_changes` against the precomputed near-miss list. |
| Never re-propose rejected cards; don't re-pitch maybes or "not added" cards | Filter in `propose_changes` (and flag in the draft) using the decisions history. |
| Never cut a must-keep; never add an avoid-list card | Filter in `propose_changes` using the player brief. |
| Use the authoritative land count | Already in the CURRENT DECK block; the rule can go. |
| Cut the least-needed basic by pip count | Precompute "least-needed basic: Forest (N pips)" in the deck facts. |
| Tag Recommander picks with "(Recommander)" | The server knows which cards came from `recommander_suggest`; it can add the tag. |
| Wrap card names in `[[ ]]` | Keep the rule, but add a server pass that brackets any exact card name from the deck or this turn's tool results that the model left plain. |
| Combos named must come from the tool result | Check named "combo" claims against the combo check output. |

**A review pass for deck reviews:** a cheaper model reads the draft alongside the card facts and the deck
analysis and returns specific factual problems (a misread card, a wrong count, a card claimed in the deck that
isn't, a recommended card already in the list, a speed/type claim the text doesn't support). Problems lead to a
targeted revision, the same way the color-identity gate leads to a regeneration.

### B. Becomes situational: loaded only when it applies

**Modes (picked from the SITUATION stage and the request):**
- Build mode module: the BUILD MODE rules and NO COMMANDER YET.
- Full review module: FULL DECK REVIEW, DEEP CUTS, the review half of USING YOUR TOOLS.
- Targeted question: neither. The core prompt covers it.
- Goldfish module: when the question is about mana development, speed or kill turn.

**Lens cards (picked from the deck):** each is a small unit with *when it applies* (conditions the deck analysis
or card facts can check), *what to check*, numbers, 2-3 worked examples, the source, and any tension with other
lens cards.
- Each rules gotcha, triggered by the mechanic being in the deck (a legendary commander plus copy effects; an
  attack-trigger commander plus enter-attacking tokens; doublers; set-P/T effects; colorless commander; a
  companion; a Rulebreaker commander...).
- Combo bracket placement, when the combo check found combos or near-misses.
- The CARD EVALUATION worked examples (Seal of Primordium, Bolas's Citadel, Reliquary Tower, utility lands),
  when the deck or the candidate cards are of that kind.
- Redundancy vs. the commander's own engine, when the commander produces something in bulk.
- Reading the template through the deck's speed, when the curve is low or top-heavy.
- The playbook's lenses, rebuilt as lens cards with their worked examples restored from the per-creator
  playbooks and the corpus, and the BDD guide's ideas added the same way.

This is also where conflicting advice gets handled: a lens card carries its conditions and its disagreements,
so the advisor sees the right version for this deck rather than a blended average.

**Prompt caching:** the core stays first and cached. Modules and lens cards for a deck stay the same across
turns in one chat, so placing them after the core keeps them cached too; only the per-turn blocks change.

### C. Stays in the core prompt (every turn, after merging duplicates)

- STANCE and KNOW WHAT YOU NEED (tightened; the examples are good).
- DECKBUILDING FRAMEWORK: Rebel Lily's numbers and the Template, once.
- SYSTEMS & OVERLAP and the eight CARD EVALUATION questions (your flowchart), without the long examples.
- RECOMMENDATION QUALITY and JUSTIFYING RECOMMENDATIONS.
- The bracket table and "combos don't mean bracket 4" in two lines.
- The command zone basics (relevant to nearly every deck).
- LIVE DECK + SESSION MEMORY and READING THE SITUATION (how to read the blocks).
- PROPOSING CHANGES without build mode.
- One tool section (merging USING YOUR TOOLS, TOOL ECONOMY, HOW TO USE YOUR TOOLS), with the corpus cap
  replaced by guidance on when the corpus earns a call.
- SOURCING and a short formatting section.

## Suggested order

1. **Test set first.** Turn the stumble list into checks on real decks (Gut, Dina, Squall, Ashaya, the Avacyn
   matchup), so every step below can be measured before and after.
2. **Merge the duplicates and fix the contradictions.** Low risk, removes about 1,500 words, no new machinery.
3. **Split by mode** (build / full review / targeted). The stage is already known; this is mostly assembly in
   `prompt_v2.py`.
4. **Code checks**, starting with the review pass and the `propose_changes` filters.
5. **Lens cards**: the rules gotchas first (their conditions are easy to detect), then the playbook and BDD.
