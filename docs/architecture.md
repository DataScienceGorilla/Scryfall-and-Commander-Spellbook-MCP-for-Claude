# Architecture

## Overview

The web app, MCP server and Discord bot share the Scryfall, Spellbook and rules code. The web app adds the
advisor: a Claude tool-use loop in `brewbot/web/app.py`, streamed to a single-page front end in
`brewbot/web/pages/index.html`.

The browser holds the current chat and deck and sends both with every request. The server can restart
mid-conversation without losing anything, and the model always sees what the player sees. Signed-in
accounts also sync their chats to the server.

## One advisor turn

1. **Pick a model.** Conversations that involve a deck go to Sonnet. Small follow-ups and deck-free
   questions go to Haiku.
2. **Build the context.** The system prompt is followed by the player's profile, a condensed memory of
   older messages, and the current deck with its card text, combos and computed analysis.
3. **Run the tool loop.** Claude calls tools for up to 12 turns, then has to answer with what it has.
4. **Check the answer.** Cards outside the commander's color identity are caught in code. A second model
   call compares the reply with the deck evidence and returns small edits.
5. **Show proposals.** Suggested adds, cuts and swaps are validated on the server (real, legal, in
   identity, not a must-keep card), then shown as cards the player accepts or rejects.

## Deck analysis

`brewbot/analysis/deck_insight.py` works out what a deck is trying to do. One model call writes a plan:
how the deck wins and the jobs that takes. The rest is counting.

| Module | Job |
|---|---|
| `card_facts.py` | Structured facts read once from each card's text, then cached |
| `role_index.py` | Card roles from Scryfall's community tags |
| `card_power.py` | A grade for each card on its own, plus combo-completion and color-source checks |
| `deck_targets.py` | How many of each effect a deck wants |
| `deck_checks.py` | Checks that turn into facts for the model |

## Rules knowledge

- `brackets.py` holds the bracket rules and Game Changers list. It also corrects Scryfall's flags when
  they lag an announcement, so update it when the format changes.
- `rules_hooks.py` attaches the exact Comprehensive Rules text when a deck contains interactions that
  are easy to misread.
- `companions.py` and `rulebreakers.py` cover commanders and companions with their own deckbuilding rules.

## Search indexes

Two ChromaDB collections, both using the built-in MiniLM embedder:

- **Rules**, built from the official Comprehensive Rules by `rules_ingestion.py`.
- **Theory**, built from deckbuilding videos by `theory_ingestion.py`. `distill_theory.py` condenses it
  into the playbooks; the advisor's prompt includes `unified.md`.

ChromaDB is pinned because another version may not be able to read the files on disk.

## Prompt and cost

The prompt is assembled from sections by `brewbot/advisor/prompt_v2.py`, with the rewritten parts in
`advisor/prompts/v2/`. Stable blocks come first and are cached. Later deck edits are sent as a diff
against a cached snapshot. `ADVISOR_COST_MODE` (`off`, `cache` or `full`) switches these savings for
comparison runs.
