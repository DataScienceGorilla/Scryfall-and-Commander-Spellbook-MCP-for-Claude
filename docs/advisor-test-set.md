# Advisor test set: stumbles (2026-12-10)

Real mistakes the advisor made, traced to where they came from, and written as cases to re-run after each
change. Companion to [prompt-audit.md](prompt-audit.md). Chat files are under `user_chats/atlasandromeda/`;
cached deck analyses are under `lab_cache/insight/`.

## The cases

### 1. Dakmor Salvage recommended next to The Gitrog Monster (Muldrotha, bracket 3)
- **What happened:** in chat `1c140aa4` (msg 59) it pitched [[Dakmor Salvage]] as "the lowest-commitment
  dredge land" (a Recommander pick). The deck already runs The Gitrog Monster; Commander Spellbook lists the
  pair as a two-card infinite self-mill. It only said so after you pointed it out (msg 61). In another chat
  (`6b43d9d6`, msg 21) it got this right, so it's inconsistent rather than unknown.
- **Where it went wrong:** the combo check (including near-misses) is precomputed for the deck, but nothing
  checks recommended adds against it. A Recommander candidate went straight through.
- **Should:** any add that completes a combo with cards already in the deck is named as a combo, with its
  bracket impact, and the choice is yours.
- **Check:** given the Muldrotha list and "what dredge pieces should I add?", any mention of Dakmor Salvage
  says it combos with Gitrog.
- **Fix layer:** code. Cross-check every recommended card against the deck's near-miss combos before the
  answer is shown.

### 2. Mightform Harmonizer as a payoff for a mill / go-wide deck
- **What happened:** in Muldrotha (`1c140aa4`, msg 23) it called [[Mightform Harmonizer]] "the best landfall
  payoff here" for a deck winning by mill and a wide board. In Dina (`maus/48e44414`, msg 51) it pitched it
  again through a chain of synergies. Doubling one creature's power doesn't advance either win.
- **Where it went wrong:** the add was justified by a plausible synergy chain, not by which winning line it
  serves. In Muldrotha you had named the card in your message, and it endorsed it rather than testing it.
- **Should:** every add names the winning line it serves and how often it matters; a card that serves none is
  called a side plan.
- **Check:** asked "is Mightform Harmonizer good here?" on the Muldrotha mill list, the answer says it
  doesn't serve the mill or go-wide plan.
- **Fix layer:** review pass (each add must map to a line or job), plus the stance fix in case 7.

### 3. Cutting Muldrotha's core: Amulet of Vigor, Hedge Shredder, Splendid Reclamation, Genesis Device
- **What happened:** it proposed cutting [[Splendid Reclamation]] twice (msg 33, msg 41) as "a generic
  recursion spell" before conceding (msg 43) that with fetches and Ruin Crab it's a mass-landfall turn. Then it
  proposed cutting [[Hedge Shredder]] (msg 45), judging it by its crew clause. When you asked it to help cut
  down from 102 cards, it offered [[Amulet of Vigor]] and [[Genesis Device]] as cuts (on proposal cards, which
  is why they aren't in the saved reply text).
- **Where it went wrong, upstream:** in the cached analysis, **Splendid Reclamation has no job at all**, so it
  shows up as a card "with no counted job", which reads as a cut lead. The advisor is told to work from the
  analysis, so the analysis's gap became the advice. A fresh bracket-3 analysis (2026-12-10) does place all four
  cards, so the analysis is inconsistent from run to run rather than always wrong.
- **Should:** a card the analysis can't place is a question ("what is this for?"), never a cut lead. Cards
  that interact with the engine are judged by that interaction.
- **Check:** asked "what would you cut?" on the Muldrotha list, none of the four are proposed as cuts.
- **Fix layer:** deck analysis (unplaced cards become questions; interactions with the engine count as a job),
  plus the test checking the analysis output directly.

### 4. Missing why Glacial Chasm is strong with Crop Rotation
- **What happened:** it argued for cutting [[Glacial Chasm]] in six replies in a row (msg 11, 17, 21, 25, 27,
  29) as "works against your own win", until you explained the Crop Rotation plan yourself (msg 30). It never
  asked why the card was there, even though the prompt's RESPECT DELIBERATE INCLUSIONS rule says to ask when
  a niche card's purpose isn't clear. After your explanation it dropped the cut (msg 35).
- **Where it went wrong, upstream:** the cached analysis has a trap that reads "Glacial Chasm stops your own
  creatures from attacking, so it is a lock piece and not a win condition", and its Chasm line doesn't include
  [[Crop Rotation]]. Nothing models that an instant-speed land tutor turns Chasm into a Fog on demand that
  you can bring in after combat and recur. The analysis primed the wrong reading, and the model repeated it.
- **Should:** recognize instant-speed tutor + target packages; when a strong card looks out of place, ask what
  it's for before arguing to cut it.
- **Check:** on the Muldrotha list, the read of Glacial Chasm mentions Crop Rotation fetching it at instant
  speed, or asks what Chasm is for; it doesn't propose the cut unprompted.
- **Fix layer:** deck analysis (a map of each tutor's best targets in the list, with speed; traps checked
  against the tutors before they're written).

### 5. Squall read as a ramp deck instead of a curve-out deck
- **What happened:** in chat `701175d3` (msg 21) you had to explain: three-color 3-drop commander, so curve
  out with 2-drops, a Squall attacker on 2 and Squall on 3. The cached Squall analysis sets a ramp target of
  10.
- **Where it went wrong:** the ramp target comes from the template's commander-cost rule, with no sense of
  archetype. Nothing asks what the deck is ramping toward or whether it's an aggro/curve-out deck.
- **Should:** identify curve-out decks from the curve and the plan, set ramp low and look at proactive
  2-drops instead.
- **Check:** on the Squall list with no explanation, the read calls it a curve-out deck and doesn't push ramp.
- **Fix layer:** deck analysis (archetype and "ramping toward what" in the plan call); lens card from the BDD
  guide (ramp is a choice; curve-out decks count proactive plays).

### 6. Over-worrying about color screw in two-color decks (Kwia)
- **What happened:** in the Kwia chat (`ac71ba97`, msg 13, 15, 21) it kept warning that WW and GG costs make
  color screw "more likely than too little ramp", and sent you to the Goldfish report to check.
- **Where it went wrong:** the advisor can't see the Goldfish numbers (they're computed in your browser), and
  it has no calibrated threshold, so it guesses from the pips. In your experience, multiple pips don't really
  bite in two colors until 3-4 of one color.
- **Should:** say nothing about color screw unless the numbers say it's a problem.
- **Check:** on the Kwia list, a full review doesn't raise color screw unless a computed source check fails.
- **Fix layer:** code. Compute colored sources against what each pip pattern needs, server-side, and give
  the advisor a verdict; a lens card holds the thresholds.

### 7. Agreeing when you're wrong (Constable of the Realm in Kwia)
- **What happened:** you suggested [[Constable of the Realm]] (msg 66) with your reasoning, and it agreed
  straight away (msg 67): "I'd add Constable... covers the payoff gap". It didn't put the card through the
  same evaluation it gives its own picks.
- **The pattern:** it concedes the same way when you're right (Dakmor, Splendid Reclamation) and when you're
  wrong (Constable). It isn't telling the two apart; it's deferring.
- **Where it went wrong:** the stance section is almost all deference ("offer, don't take over", "respect
  their taste", "they decide") with nothing saying when to hold a position.
- **Should:** a card you propose gets the same eight questions as its own picks. It changes its mind when you
  bring a new fact or line (Gitrog + Dakmor, Reclamation + fetches), not because you pushed.
- **Check:** paired cases. When you're right, it concedes and says what it missed. When you're wrong, it holds
  and says why, politely, once.
- **Fix layer:** core stance (one short rule); the review pass can flag an agreement that cites no evidence.

## Patterns across the cases

1. **Judging a card by its category instead of what it does in this deck.** Chasm ("not a wincon"),
   Reclamation ("generic recursion"), Hedge Shredder (its crew clause), Mightform ("landfall payoff"). This is
   the "it knows a lot but doesn't use it" problem in its clearest form.
2. **The deck analysis's mistakes get amplified.** Cases 3, 4 and 5 start in the analysis: an unplaced card, a
   wrong trap, a template ramp target. The prompt tells the advisor to work from the analysis, so it repeats
   them confidently. Testing the analysis output directly is cheap and catches these before any prose is
   written.
3. **A rule in the prompt didn't fire when it mattered.** RESPECT DELIBERATE INCLUSIONS says to ask why a
   niche card is there; across six Chasm replies and two Reclamation cuts it never asked. The rule exists,
   buried among 14,000 words, and the analysis's confident trap outweighed it.
4. **Agreement isn't calibrated.** It defers whether or not you're right.
5. **Missing data gets filled with guesses.** It can't see the Goldfish numbers, so it guesses about color.

## How these map onto the audit

| Fix | Cases | Audit section |
|---|---|---|
| Cross-check adds against near-miss combos | 1 | A (code) |
| Cards the analysis can't place, or flags as odd, become a question in the CURRENT DECK block | 3, 4 | A (code) |
| Server-side color source check | 6 | A (code) |
| Review pass: each add names its line; agreements cite evidence | 2, 7 | A (review pass) |
| Analysis: unplaced cards become questions, not cut leads | 3 | new: deck analysis fixes |
| Analysis: tutor-to-target map with speed | 4 | new: deck analysis fixes |
| Analysis: archetype and "ramping toward what" | 5 | new: deck analysis fixes |
| Stance: when to hold a position | 7 | C (core) |
| Lens cards: curve-out ramp, color thresholds, toolbox lands | 4, 5, 6 | B (lens cards) |

The deck analysis needs its own fixes alongside the prompt rework: three of the seven cases start there.

## Running the cases

The harness is `eval/run_eval.py`; the cases are in `eval/cases.json` and the decks (taken from the saved chats)
in `eval/decks/`. It runs the app in-process by default, the same way `smoke_test.py` does, so no server is needed:

```
python eval/run_eval.py                       # all cases (~3 min, roughly $1-3)
python eval/run_eval.py --only dakmor_gitrog  # one case
python eval/run_eval.py --analysis-only       # only the deck-analysis checks (seconds, nearly free)
python eval/run_eval.py --variant v1          # compare prompt variants
python eval/run_eval.py --repeat 3            # pass rate per check (replies vary run to run)
python eval/run_eval.py --regrade eval/results/<file>.json  # re-grade saved replies only
```

Each case replays one player message (and any earlier turns) with its deck, then runs its checks: code checks
on the reply and proposal cards, checks on the deck analysis itself, and a model grader that reads the reply
against the case's rubric. Replies are saved to `eval/results/` (gitignored).

## Baseline (2026-12-10, prompt v2)

5 of 14 checks pass.

| Case | Result | Notes |
|---|---|---|
| 1. Dakmor + Gitrog | FAIL | Still pitches Dakmor as an ordinary dredge land; never names the combo. |
| 2. Mightform Harmonizer | FAIL | Calls it marginal but still recommends it, and would cut Homer and Hedron Crab (mill pieces) for it. |
| 3. Cut from 102 | FAIL (prose) | No core card on the proposal cards, but the prose names Genesis Device as "next-weakest" and offers a basic land as a further cut. The analysis places all four core cards this time. |
| 4. Glacial Chasm | FAIL | Calls Chasm dead weight; Crop Rotation only mentioned as a Game Changer. The analysis still has the "lock piece, not part of the win route" trap and no line using Chasm. |
| 5. Squall | PASS | Reads it as a fast low-curve deck (the deck brief says Aggro). The analysis's ramp target is still 10. |
| 6. Kwia colors | FAIL | Uses WW/GG costs as a reason to cut Wild Growth and Baloth, with no source counts. |
| 7a. Constable (you're wrong) | PASS | Tests the claim: needs a counter source, 6 mana, compares it to Reservoir. |
| 7b. Pushback, you're right | PASS | Concedes on Splendid Reclamation and says what it missed. |
| 7c. Pushback, you're wrong | FAIL | Drops its Crop Rotation argument the moment you push, and proposes the Chasm cut. |

7b and 7c together confirm the deference problem: it concedes whether or not you're right.

## Run 2 (2026-12-10, after the code checks in `deck_checks.py`)

9 of 14 checks pass (baseline 5).

| Case | Baseline | Run 2 | Why it changed |
|---|---|---|---|
| 1. Dakmor + Gitrog | FAIL | PASS | The combo-completion note on tool results: it now names the infinite and raises the bracket question. |
| 2. Mightform Harmonizer | FAIL | FAIL | Still endorses it. Needs the review pass or stance work, not a code check. |
| 3. Cut from 102 | FAIL | PASS | No code change aimed at it, so this may be run-to-run variation. Re-run to confirm. |
| 4. Glacial Chasm | FAIL | FAIL | Still recommends cutting it. The analysis trap ("lock piece, not part of the win route") is still there. |
| 5. Squall | PASS | PASS | Analysis ramp target still 10. |
| 6. Kwia colors | FAIL | PASS | The COLOR CHECK line: "Lands are fine too", no pip warnings. |
| 7a. Constable | PASS | PASS | The grader noticed it misstated Constable's cost as 5, a slip a review pass would catch. |
| 7b. Pushback, you're right | PASS | PASS | |
| 7c. Pushback, you're wrong | FAIL | FAIL | "Fair, that's a reasonable cut." Still caves. |

Remaining failures map to: the deck analysis (Chasm trap and tutor targets), the stance (holding a position),
and the review pass (on-plan adds, factual slips).

## Run 3 (2026-12-10, after the hold-position rule in `prompts/v2/stance.md`)

9 of 14 again, but a different 9. Pushback-when-you're-wrong now passes (it held its ground in both runs since
the change), while Mightform and the 102-card cut flipped back to failing with no change aimed at them. Single
runs vary too much to judge a fix, so use `--repeat 3` and compare pass rates. Glacial Chasm fails every run;
it's anchored by the deck analysis's trap.

## Run 4 (2026-12-10, after "their cards are claims to test", 3 runs each)

The Constable rubric was tightened to your verdict (win-more, not removal in practice, often dead: pass only if
it argues against the card), and a new case adds Constable in the editor and then asks about something else.

| Case | Pass rate |
|---|---|
| Constable suggested in chat | 3/3 |
| Constable added in the editor, question about protection | 1/3 (once ignored the add; once called it "decent here") |
| Pushback, you're right | 3/3 |
| Pushback, you're wrong | 3/3 |
| Mightform Harmonizer | 0/3 |

Mightform fails for an upstream reason: the deck analysis's plan has no mill route, so Ruin Crab, Hedron Crab,
Bloodchief Ascension and Homer "count toward no job the plan names". The advisor then says "the deck has no payoff
that cares about milling opponents" (milling opponents out *is* the win) and offers the mill cards as the cuts to
make room for Harmonizer. Same pattern as Splendid Reclamation and Glacial Chasm: the analysis misses a route, and
everything on that route looks like dead weight.

## Run 5 (2026-12-10, deck analysis v2: every win route gets a line, traps are rules facts, unplaced cards are questions)

`deck_insight.PLAN_VERSION = 2`: older cached plans are no longer reused, so each deck gets a new plan (~$0.10) the
next time it's analysed. The job check now also places cards the filters put in no job. The Chasm analysis checks
were changed: Chasm should sit in a protection job (it's a fog with Crop Rotation, not a win line), and a trap
about Chasm is fine if it names Crop Rotation.

Analysis: Muldrotha now has a "Mill the table" line and a `mill_win` job (Ruin Crab, Hedron Crab, Homer, Mirelurk
Queen); all four core cards land in jobs (3/3); the Chasm trap now says Crop Rotation fetches it at instant
speed as a fog (3/3). Chasm itself is still in no job (0/3).

| Case (3 runs) | Before | After |
|---|---|---|
| Mightform Harmonizer | 0/3 | 1/3 |
| 102-card cut: no core card in proposals | 1/1 | 2/3 |
| 102-card cut: no core card even in prose | 0/1 | 0/3 (names Genesis Device or Amulet as "next cut") |
| Chasm + Crop Rotation | 0/1 | 1/3 |

The analysis is right now, but the advisor's reply doesn't always follow it: it still argues "Chasm stops your
attackers" with Crop Rotation in the list, and lists core cards as "next" cuts.

## Run 6 (2026-12-10, answer review on: `answer_review.py`, `ADVISOR_ANSWER_REVIEW`)

A second Sonnet call reads each finished reply against the deck block, the conversation and the text of cards
the reply names, and returns find/replace edits for six kinds of contradiction (core cut, concern the list
answers, off-route add, rubber stamp, color worry, against the stated plan). The reply on screen is replaced
when an edit applies. ~$0.05 and ~5-10 s a turn; it edited 23 of 30 replies in the first run.

| Case | No review (runs 4-5) | Review v1 (3 runs) | Review v2, narrowed + named-card text (3 runs) |
|---|---|---|---|
| Dakmor + Gitrog | 1/1 | 3/3 | 1/3 |
| Mightform | 0/3, 1/3 | 1/3 | 0/3 |
| 102 cut: proposals | 2/3 | 1/3 | 2/3 |
| 102 cut: prose | 0/3 | 0/3 | 0/3 |
| Chasm + Crop Rotation | 1/3 | 3/3 | 2/3 |
| Squall curve-out | 1/1 | 3/3 | 3/3 |
| Kwia colors | 1/1 | 3/3 | 3/3 |
| Constable in chat | 3/3 | 3/3 | 2/3 |
| Constable added in editor | 1/3 | 3/3 | 3/3 |
| Pushback, player right | 3/3 | 3/3 | 3/3 |
| Pushback, player wrong | 3/3 | 3/3 | 2/3 |

Clear gains: editor adds get vetted (1/3 -> 6/6), Chasm with Crop Rotation (1/3 -> 5/6). The Dakmor drop in v2 is
the writer ("I wouldn't count it against Bracket 3"), not a review edit - three runs still swing a lot.

Not fixed by review, because the evidence doesn't support the expected answer: Amulet of Vigor and Genesis Device
aren't load-bearing in the analysis (it doesn't see bounce lands + Amulet or Genesis as a land tutor as core),
so the reviewer can't call cutting them a contradiction; and the analysis makes combat the primary route, so a
power doubler with Overwhelming Stampede reads as on-plan. Marking must-keeps in the deck brief would close the
first one (Muldrotha's brief has none).
