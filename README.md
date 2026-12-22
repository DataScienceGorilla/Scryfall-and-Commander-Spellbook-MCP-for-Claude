# Brew Bot - Agentic Magic: The Gathering Tools and Web Advisor

An AI deckbuilding advisor for Magic: The Gathering's Commander format. It reads your
deck, looks up real card text, checks combos and rules, and proposes changes you accept or reject.

![tests](https://github.com/DataScienceGorilla/agentic-mtg-tools-and-web-advisor/actions/workflows/tests.yml/badge.svg)

![The deck editor, with a goblin deck loaded and its land, ramp, draw and interaction counts against targets](docs/images/deck-editor.png)

Language models are confident about Magic cards and often wrong: they misremember text, suggest
illegal cards and miss interactions. Brew Bot gives Claude tools for the facts, computes what can be
computed in code, and checks each answer before trusting it.

There are three ways to use it, all built on the same tool layer:

- **Web app**: a chat advisor beside a full deck editor, with accounts and saved chats.
- **MCP server**: card, combo and rules tools for Claude Desktop or any MCP client.
- **Discord bot**: a rules judge and card lookup for a server.

## How it works

```mermaid
flowchart LR
    Browser["Web app"] --> Agent["Advisor agent loop"]
    Agent <--> Claude["Claude API"]
    Agent --> Checks["Color, combo and<br/>reply checks"]
    Agent --> Analysis["Computed<br/>deck analysis"]
    Agent --> Tools["Shared tool layer"]
    MCP["MCP server"] --> Tools
    Discord["Discord bot"] --> Tools
    Tools --> APIs["Scryfall, Commander Spellbook,<br/>Recommander"]
    Tools --> Search["Rules and theory<br/>search (ChromaDB)"]
```

- **Tool-using agent.** Claude searches cards, combos, the Comprehensive Rules and a deckbuilding
  theory corpus, and the answer streams to the browser.
- **Facts in code.** Role counts, draw odds, bracket limits and combo completion are computed and
  handed to the model, so it argues from them instead of guessing.
- **Guardrails.** Recommendations are checked against the commander's color identity, and
  a separate review pass checks replies for mistakes.
- **The player decides.** The advisor can only propose. Nothing in the deck changes without a click.
- **Cost control.** Prompt caching, sending deck edits as diffs, and routing small follow-ups to a
  cheaper model.
- **Evals.** Prompt changes are measured against rules-reasoning cases with a held-out split, and
  against real mistakes the advisor made. See [evals/](evals/README.md).

More detail is in [docs/architecture.md](docs/architecture.md).

## Run the web app

You need Python 3.12 and an [Anthropic API key](https://console.anthropic.com/).

```bash
pip install -r requirements.txt
cp .env.example .env                           # then add your ANTHROPIC_API_KEY
python -m brewbot.ingest.rules_ingestion       # build the rules search index
python -m uvicorn brewbot.web.app:app --port 8000
```

Open http://localhost:8000. Theory search is optional and needs its own index; hosting, accounts and
deploys are covered in [docs/deployment.md](docs/deployment.md).

## Use the MCP server

Add this to `claude_desktop_config.json`, with the full path to your checkout:

```json
{
  "mcpServers": {
    "mtg": {
      "command": "python",
      "args": ["/path/to/repo/mtg_mcp.py"]
    }
  }
}
```

| Tools | What they do |
|---|---|
| `scryfall_search_cards`, `scryfall_get_card`, `scryfall_random_card`, `scryfall_get_rulings` | Card search, text and official rulings |
| `spellbook_search_combos`, `spellbook_get_combo`, `spellbook_find_combos_for_cards` | Combo lookup |
| `spellbook_find_combos_in_decklist`, `spellbook_estimate_bracket` | Combos in a deck and its power bracket |
| `mtg_rules_search` | Comprehensive Rules search |

## Layout

```
brewbot/
  web/          FastAPI app, accounts, pages
  advisor/      prompts, playbooks, reply review
  analysis/     card facts, roles, power grades, deck analysis
  rules/        brackets, companions, rules lookups
  ingest/       jobs that build the search indexes and playbooks
  mtg_tools.py  shared tool layer
  mcp_server.py, discord_bot.py
evals/          prompt and cost evaluations
ops/            Windows scripts: supervisor, deploy with rollback, weekly tests
tests/          unit tests and the pre-deploy smoke test
```

## Tests

```bash
python -m unittest discover -s tests   # no API calls
python tests/smoke_test.py             # every main route, using live Scryfall
```

## Credits and license

Card data comes from [Scryfall](https://scryfall.com/docs/api), combos from
[Commander Spellbook](https://commanderspellbook.com/) and card-fit rankings from
[Recommander](https://recommander.cards/). Unofficial fan project, not affiliated with Wizards of the
Coast.

Copyright © 2025-2026 Brian J. Berkeley. All rights reserved; see [LICENSE](LICENSE).
