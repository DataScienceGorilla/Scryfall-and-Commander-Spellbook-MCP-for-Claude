# Overnight: card lab to advisor (2026-11-13)

Nothing is committed and the live advisor wasn't restarted. Tonight's spend was about $4.70: $3.87 for two lab scoring runs and $0.78 for 8 advisor replies.

## 1. Read this first: the advisor with vs without the stored analysis

**[gut-advisor-compare.md](gut-advisor-compare.md)** has the same 4 questions about your Gut deck, asked of the same live advisor code. The only difference is whether the new DECK ANALYSIS block is in the deck context. The block itself is in [gut-analysis-block.txt](gut-analysis-block.txt).

What I saw (you're the judge):
- **Without the analysis, the advisor cut your engine.** It suggested cutting Salvaging Station twice (Q1, Q4). It also called 36 lands "under the usual ~38", which contradicts your settled choice.
- **With it, Station is treated as a loop piece.** Swaps keep the land count, and Gut is read as an amplifier of the 99's engine.
- **The justifications cite your list.** Examples: "instant-speed creature outlets 1 of 3 (only Warren Soultrader)", "drain payoffs 2 of 6", "KCI line ~8%, Station line ~18%". The Ashnod's answer weighs it against Phyrexian Altar (two colorless vs one colored mana) and names your catch: it only eats creatures and does nothing until you have bodies.
- **Caveat:** it now quotes the line odds as if exact. They come from a simple draw model that ignores how hard this deck digs and tutors, so they probably understate KCI. The block now says so, but the simulator is what should settle it (see section 5).

## 2. What was built

- **`deck_analysis.py`:** stores the lab's analysis per commander + bracket (`lab_cache/analysis/`) and turns it into a compact evidence block, which `_deck_context` in `advisor_app.py` now adds to the deck context. The block covers:
  - the commander's role;
  - the engine;
  - the plan and peak turns;
  - the winning lines with rough odds;
  - coverage by job, with members, marking the thin ones;
  - plan corrections;
  - the strongest cards;
  - the weakest nonland cards, with combo pieces flagged;
  - the lowest-rated lands, kept separate;
  - the best adds, grouped by the job they fill so the advisor picks one or two per job rather than seven of one kind.

  If the deck has changed since the analysis, the block names the cards that differ. Basic lands are ignored.
- **A new prompt section, "JUSTIFYING RECOMMENDATIONS":** every add or cut states its job and how covered that job is, why it beats the cards competing for that job, how often it delivers, and what the swap costs. No more "good effect, fits the curve".
- **Changes to `card_lab.py`:**
  - The lab and every run now have timestamped heartbeats (`lab_reports/heartbeat.log`).
  - API calls have a 5-minute timeout, with retries on failure or bad JSON.
  - `lab_watch.sh` is a watchdog that reports errors, stalls and finishes.
  - Resource classes and each card's needs are now built once per deck and cached in `lab_cache/<deck>.json`. That's plain JSON you can read and correct.
  - Classes are split by speed (instant / sorcery / trigger-only) and by what they accept (artifacts vs creatures). That's how Gut counts as a trigger-only outlet and can't answer Wishclaw on the stack.
  - Batches that silently dropped cards are now retried. That happened 11 times in one run.
- **Tests:** 16 regression tests, all passing. They include the new prompt section and the analysis block, including drift detection.

## 3. Stability: what caching the needs fixed

Gut, 110 cards, scored twice with the same classes and needs:

| | Classes cached only | Classes + needs cached |
|---|---|---|
| Same verdict | 48% | **79%** |
| Within one level | 87% | **99%** |
| Same keep/drop call | 80% | **91%** |
| Rank correlation | - | **0.89** |
| Top-10 adds overlap | - | **9/10** |
| Bottom-10 cuts overlap | - | 6/10 |

What you'd see (top adds, top cuts) is now mostly stable. Most of the remaining churn is among the weakest few cards, which are close in score.

## 4. Scryfall tags vs. model tags (for the attribute layer you asked about)

Scryfall's tags for sacrifice outlets compared with the model's tags on Gut's list:
- **Otags are good for recall and for card-type facts.** They catch outlets like Braids, Daretti, Goblin Welder and Vision of Love.
- **Otags are wrong on exactly the question that matters (speed and cost):**
  - They list Evereth as a free outlet, but it's sorcery-speed only.
  - They call Warren Soultrader not free (it costs 1 life), but it does work at instant speed on creatures.
  - They say Grinding Station isn't free (it taps), but it can still sacrifice Wishclaw in response.
- The model got all three right.

Suggested design: Scryfall tags propose candidates, then a strong model rules on speed and cost **once per card, globally**, cached for every deck. A local classifier (laya-style) is optional on top of that, worth it only to avoid API cost entirely.

## 5. Open questions for you

1. **The KCI pieces rank as cut candidates** (Junk Diver, Myr Retriever, Foundry Inspector). The draw model gives the four-card KCI line about 8% by turn 7. Does that match how often it actually comes together for you? If it's clearly higher, the odds model is too pessimistic for decks built to tutor and dig. That's the case for extending the goldfish simulator (in `advisor_ui.html`, currently mana-only) to track which classes are on the battlefield.
2. **Thespian's Stage:** the analysis says it only pays off by copying Cabal Coffers. Is that why you run it, or is there another reason it's missing?
3. **Ashnod's Altar** comes out as "worth a slot" because instant-speed creature outlets are the thinnest job (1 of 3). Your earlier point was that the deck has too few creatures to feed it. Is "thin job" the right pull here, or should the creature count weigh more?

## 6. Turning it on

The analysis for Gut + Agent at bracket 3 is saved. When the advisor next restarts, that deck's chats will get the block; no other deck is affected.

To analyse another deck, one command now does the whole thing:

```
python card_lab.py "<commander>" ["<partner/background>"] --bracket 3 --deck <decklist.txt> [--theme "<your plan>"]
```

It saves the report and the stored analysis. A full run costs about $3.

**Not yet tested:** that end-to-end path with tonight's changes. Each piece ran on Gut separately (classes, needs, scoring, building the analysis); the combined run hasn't.
