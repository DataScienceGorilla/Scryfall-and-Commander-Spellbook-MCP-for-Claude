# Proposed restore: AtlasAndromeda's learned profile (NOT applied)

Written by the backend agent on 2026-11-14. Nothing under `user_profiles/` was changed.

## What happened
The learner overshot the 5000-char cap and `advisor_app.py` hard-cut the text at 6000 chars; every relearn
rewrote from the cut text, so the tail kept shrinking. The input tokens in `advisor_activity.log` (~6000 per
learn since October) suggest the profile has sat at the cut for weeks, so the sections after "Likes"
(Dislikes, Constraints, How they like to be advised, Decks) were likely lost long ago. No copy of them exists
(user_profiles/ is git-ignored; no other backups found), so they are NOT restored - they will regrow from
new chats.

## Sources merged
- `user_profiles/atlasandromeda.json` (22:56, 6000 chars, ends mid-sentence) - the base; newest Dina facts.
- scratchpad `atlasandromeda-profile-2243.json` (22:43) - restores "Playtests (goldfishes)...", "Keeps
  researching...", "Comes in with a concrete archetype...", the start of the graveyard-hate bullet.
- scratchpad `atlasandromeda-profile-lost-tail.md` (22:03 tail) - restores graveyard hate, cheaper
  counterspells, utility lands, lean basic count, cube-pile removal / speed lands, and the "Likes" section.

## Edits made while merging
- Compressed wording to fit the cap (4830 chars); no new facts. A few minor examples were dropped for
  space (e.g. Mentor of the Meek / Idol of Oblivion on Squall, Spectral Deluge / Dancing from Dark to Dawn /
  Gruff Triplets cuts, Organic Extinction / Aether Spellbomb as player-found cards, "may reverse accidental
  cuts", "proliferate too low").
- Removed "sometimes reports decisions in bulk ('accepted 5, rejected 5')" - that was the app's automatic
  decision message, not the player.
- The 22:03 "Likes" bullet was already cut mid-word ("the five mono-col..."); kept only the complete part:
  "Wants bounce lands in the cube pile."
- TOLD DIRECTLY notes are untouched (side note: two of them are near-duplicates about MDFC land counting;
  the player can merge them in Settings).

## How to apply
Apply AFTER the learner fix is deployed (the live code still slices at 6000 chars on the next relearn).
Easiest: sign in as the player (or have them) -> Settings > What Brew Bot remembers -> replace the learned
text with the block below -> Save (PUT /me/profile; this also drops the per-chat snapshots). Or edit the
JSON's "text" field directly, keeping "notes" and "learned" as they are.

## Proposed text (4830 chars)

```
## Play style & power
- Likes value engines and spellslinger play that overwhelms with value and goes wide naturally (Codie brief, partly deck-specific).
- Usually builds for bracket 3 (Codie, Squall after starting at 2, Lulu, The Borg Queen, Dina). Squall has no game changers.
- Has built artifact-sacrifice and spellslinger decks before (said directly).
- Likes blink/ETB value (cube pile, citing Displacer Kitten and Flickering Hound; asked for a blink package on Borg Queen too).
- Value engines and combo recur across commanders (Squall: Tokens, Voltron, Aristocrats; Lulu: Control, Combo, Big mana; Borg Queen: Tokens, Tribal, Value engine; Dina: Combo, Value engine, Aristocrats).
- Realistic about a deck's ceiling (said Squall lacks the legs at bracket 3, then pushed it there anyway).
- Builds cube piles (Stone Soup 45s) with a distinct theme each; the second is five-color vehicles, as value engine, not go-wide (said so).
- Fine with combo finishes (infinite mana, proliferate, storm) and builds toward them. Willing to drop one (Thassa's Oracle line on Lulu) for a clearer identity. Keeps combo pieces the advisor calls slow or narrow (Dina: kept Hatred as a "redundant wall of blood option for a wincon").
- Wants decks to win reasonably fast; worries when a plan is slow or telegraphed (Lulu). Judges speed by goldfishing (asked on Dina how fast it reaches 40 damage).
- Likes two win routes, primary and backup, each consistent rather than hanging on one card.
- Self-polices bracket 3: avoids game-changer-level cards "out of principle" even when unlisted (Mana Drain).

## Deckbuilding habits
- Runs 36-38 lands: 38 in Codie, Squall (later 37) and Dina, about 36 in Lulu. Fine with a lean basic count when colorless utility helps (Borg Queen).
- Pushes for more ramp when a deck feels thin; loads up on early rocks (Sol Ring, Arcane Signet, Everflowing Chalice, Wayfarer's Bauble). On Dina asked for "a bunch of 1 mana ramp" to land her on turn 2 and kept Wild Growth since 1-mana ramp is "at a density premium".
- Cardflow matters a lot (Lulu); over-indexes on draw because curves run low, though trimmed draw on Lulu for interaction. Kept Terrasymbiosis on Dina as "some of the best draw" with draw over target: goes over category targets for cards they rate.
- Multi-person builds: one theme that works in every color, even color split, no power outliers.
- Settles the game plan first, then isolates cuts, and leaves replacements for later.
- Diagnoses problems themselves ("pulled in too many directions", "feels a little slow") and asks for focus or fixes.
- Wants consistency and resilience: tutors for key pieces and a fallback when a key permanent dies early.
- Comfortable with low curves (many 2-drops are scaling X spells); likes cheap 1-drops and artifacts (kept Command Subadjunct, Lotus Petal, Gleaming Splendor, Aether Spellbomb on Borg Queen).
- Values cheap protection and removal in non-green colors and free or cheap interaction. Prefers cheaper, more applicable counterspells over clunky interaction (Lulu). Adds graveyard hate (Scavenger Grounds, Bojuka Bog) when they see a gap.
- Prefers untapped duals and likes utility lands (added Otawara, Soaring City and Maze of Ith to Lulu).
- Early ramp should make colors; colors online early beat a commander on curve.
- Trims engine cards before the support suite, though on Lulu toned back interaction if the win pieces stayed safe.
- Watches mana and speed: rejected Aggravated Assault ("pretty mana intensive") and Assemble the Legion ("too slow, 5 mana do nothing"); cut Thopter Spy Network as a payoff a turn late. Expensive cards must impact the board right away.
- Judges by mana-to-power ratio (Dina: "1 mana to 4 power is a good ratio"); keeps expensive cards that win alone or are the best engine of their kind, and passive value opponents must respect (Forgotten Ancient).
- Defends double-duty cards as cuts, especially combo pieces that also grow fast.
- Makes their own edits between replies, often many cards at once, and brings cards they found (Long River's Pull; Padeem, Enlightened Tutor on Borg Queen). On Dina seeded a shell, then added batches of 7-19 (a surplus on purpose, then cutting down), often passing over the advisor's picks. Often moves on without deciding proposals.
- Fills nonland slots fast, then asks how to make it run well in the space left (Dina).
- Playtests (goldfishes) and reports back on card performance.
- Keeps researching after calling a deck done; asks for a holistic review at 100 cards.
- Arrives with a concrete archetype and named key cards; adds theme ideas mid-build.
- Cube piles: wants removal spread across all colors; asked for the Aetherdrift speed lands (vehicles pile).

## Likes
- Cheap creature-based interaction, especially on the stack.
- Wants bounce lands in the cube pile.
```
